use crate::recorder::WavRecorder;
use crate::rvc::{resample_linear, RvcPipeline};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use nnnoiseless::DenoiseState;
use rtrb::RingBuffer;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDevicesList {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioParams {
    pub input_gain: f32,
    pub output_gain: f32,
    pub monitor_gain: f32,
    pub monitor_enabled: bool,
    pub noise_gate_db: f32,
    #[serde(default = "default_true")]
    pub denoise_enabled: bool,
    #[serde(default = "default_denoise_strength")]
    pub denoise_strength: f32,
    #[serde(default = "default_true")]
    pub highpass_enabled: bool,
    #[serde(default = "default_true")]
    pub limiter_enabled: bool,
    #[serde(default = "default_xfade")]
    pub sola_crossfade_ms: u32,
    pub passthrough: bool,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub pitch: i32,
    #[serde(default = "default_index_rate")]
    pub index_rate: f32,
}

fn default_true() -> bool {
    true
}
fn default_denoise_strength() -> f32 {
    0.85
}
fn default_xfade() -> u32 {
    16
}
fn default_index_rate() -> f32 {
    0.3
}

/// Transparent soft-knee limiter above 0.88 so peaks never harsh-clip at high Output Gain.
#[inline]
fn soft_limit(x: f32) -> f32 {
    const KNEE: f32 = 0.88;
    let ax = x.abs();
    if ax <= KNEE {
        x
    } else {
        let excess = (ax - KNEE) / (1.0 - KNEE);
        let compressed = KNEE + (1.0 - KNEE) * excess.tanh();
        compressed.copysign(x)
    }
}

/// Streaming wrapper around `nnnoiseless::DenoiseState` (pure-Rust RNNoise @ 48 kHz, 480-sample frames).
struct RnnoiseProcessor {
    state: Box<DenoiseState<'static>>,
    in_fifo: Vec<f32>,
    in_buf: [f32; DenoiseState::FRAME_SIZE],
    out_buf: [f32; DenoiseState::FRAME_SIZE],
}

impl RnnoiseProcessor {
    fn new() -> Self {
        Self {
            state: DenoiseState::new(),
            in_fifo: Vec::with_capacity(DenoiseState::FRAME_SIZE * 4),
            in_buf: [0.0; DenoiseState::FRAME_SIZE],
            out_buf: [0.0; DenoiseState::FRAME_SIZE],
        }
    }

    fn reset(&mut self) {
        self.in_fifo.clear();
    }

    /// Processes mono samples at `sr` Hz with wet/dry `strength` (`0.0..=1.0`).
    fn process(&mut self, samples: &[f32], sr: u32, strength: f32) -> Vec<f32> {
        let wet = strength.clamp(0.0, 1.0);
        if samples.is_empty() || wet <= 0.001 {
            return samples.to_vec();
        }

        let work_48k = if sr == 48000 {
            samples.to_vec()
        } else {
            resample_linear(samples, sr, 48000)
        };

        self.in_fifo.extend_from_slice(&work_48k);
        let mut out_48k = Vec::with_capacity(self.in_fifo.len());

        while self.in_fifo.len() >= DenoiseState::FRAME_SIZE {
            for i in 0..DenoiseState::FRAME_SIZE {
                // RNNoise expects 16-bit PCM float amplitude range [-32768, 32767]
                self.in_buf[i] = self.in_fifo[i] * 32768.0;
            }
            let _vad = self.state.process_frame(&mut self.out_buf, &self.in_buf);
            let dry_keep = 1.0 - wet;
            for i in 0..DenoiseState::FRAME_SIZE {
                let denoised = (self.out_buf[i] / 32768.0).clamp(-1.0, 1.0);
                let dry = self.in_fifo[i];
                out_48k.push(wet * denoised + dry_keep * dry);
            }
            self.in_fifo.drain(..DenoiseState::FRAME_SIZE);
        }

        if sr == 48000 || out_48k.is_empty() {
            out_48k
        } else {
            resample_linear(&out_48k, 48000, sr)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioMetricsEvent {
    pub running: bool,
    pub muted: bool,
    pub ai_active: bool,
    pub denoise_active: bool,
    pub active_backend: String,
    pub f0_active: String,
    pub index_active: bool,
    pub input_db: f32,
    pub output_db: f32,
    pub gate_open: bool,
    pub buf_ms: f32,
    pub res_ms: f32,
    pub rtf: f32,
    pub e2e_ms: f32,
    pub gpu_overload: bool,
    pub latency_ms: f32,
    pub inference_ms: f32,
    pub sample_rate: u32,
    pub recording: bool,
    pub recording_secs: f32,
    pub last_error: Option<String>,
}

pub struct StartEngineConfig {
    pub input_name: Option<String>,
    pub output_name: Option<String>,
    pub monitor_name: Option<String>,
    pub model_onnx_path: Option<PathBuf>,
    pub model_index_path: Option<PathBuf>,
    pub model_sr: u32,
    pub preferred_backend: String,
    pub gpu_device_id: Option<i32>,
    pub f0_method: String,
    pub chunk_ms: u32,
    pub extra_ms: u32,
}

struct HighPassBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl HighPassBiquad {
    fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * cutoff_hz / sample_rate.max(8000.0);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / std::f32::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = ((1.0 + cos_w0) * 0.5) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

pub struct SharedAudioParams {
    pub input_gain: AtomicU32,
    pub output_gain: AtomicU32,
    pub monitor_gain: AtomicU32,
    pub monitor_enabled: AtomicBool,
    pub noise_gate_db: AtomicU32,
    pub denoise_enabled: AtomicBool,
    pub denoise_strength: AtomicU32,
    pub highpass_enabled: AtomicBool,
    pub limiter_enabled: AtomicBool,
    pub sola_crossfade_ms: AtomicU32,
    pub passthrough: AtomicBool,
    pub muted: AtomicBool,
    pub pitch: AtomicI32,
    pub index_rate: AtomicU32,
    pub input_rms: AtomicU32,
    pub output_rms: AtomicU32,
    pub gate_open: AtomicBool,
    pub buf_ms: AtomicU32,
    pub latency_ms: AtomicU32,
    pub inference_ms: AtomicU32,
    pub sample_rate: AtomicU32,
    pub ai_active: AtomicBool,
    pub has_loaded_index: AtomicBool,
    pub active_backend: Mutex<String>,
    pub f0_active: Mutex<String>,
    pub last_error: Mutex<Option<String>>,
    pub recorder: Mutex<Option<WavRecorder>>,
}

impl SharedAudioParams {
    pub fn new(params: &AudioParams) -> Self {
        Self {
            input_gain: AtomicU32::new(params.input_gain.to_bits()),
            output_gain: AtomicU32::new(params.output_gain.to_bits()),
            monitor_gain: AtomicU32::new(params.monitor_gain.to_bits()),
            monitor_enabled: AtomicBool::new(params.monitor_enabled),
            noise_gate_db: AtomicU32::new(params.noise_gate_db.to_bits()),
            denoise_enabled: AtomicBool::new(params.denoise_enabled),
            denoise_strength: AtomicU32::new(params.denoise_strength.to_bits()),
            highpass_enabled: AtomicBool::new(params.highpass_enabled),
            limiter_enabled: AtomicBool::new(params.limiter_enabled),
            sola_crossfade_ms: AtomicU32::new(params.sola_crossfade_ms),
            passthrough: AtomicBool::new(params.passthrough),
            muted: AtomicBool::new(params.muted),
            pitch: AtomicI32::new(params.pitch),
            index_rate: AtomicU32::new(params.index_rate.to_bits()),
            input_rms: AtomicU32::new(0.0_f32.to_bits()),
            output_rms: AtomicU32::new(0.0_f32.to_bits()),
            gate_open: AtomicBool::new(false),
            buf_ms: AtomicU32::new(192.0_f32.to_bits()),
            latency_ms: AtomicU32::new(0.0_f32.to_bits()),
            inference_ms: AtomicU32::new(0.0_f32.to_bits()),
            sample_rate: AtomicU32::new(48000),
            ai_active: AtomicBool::new(false),
            has_loaded_index: AtomicBool::new(false),
            active_backend: Mutex::new("passthrough".to_string()),
            f0_active: Mutex::new("yin".to_string()),
            last_error: Mutex::new(None),
            recorder: Mutex::new(None),
        }
    }

    pub fn update(&self, params: &AudioParams) {
        self.input_gain
            .store(params.input_gain.to_bits(), Ordering::Relaxed);
        self.output_gain
            .store(params.output_gain.to_bits(), Ordering::Relaxed);
        self.monitor_gain
            .store(params.monitor_gain.to_bits(), Ordering::Relaxed);
        self.monitor_enabled
            .store(params.monitor_enabled, Ordering::Relaxed);
        self.noise_gate_db
            .store(params.noise_gate_db.to_bits(), Ordering::Relaxed);
        self.denoise_enabled
            .store(params.denoise_enabled, Ordering::Relaxed);
        self.denoise_strength
            .store(params.denoise_strength.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.highpass_enabled
            .store(params.highpass_enabled, Ordering::Relaxed);
        self.limiter_enabled
            .store(params.limiter_enabled, Ordering::Relaxed);
        self.sola_crossfade_ms
            .store(params.sola_crossfade_ms.clamp(8, 40), Ordering::Relaxed);
        self.passthrough
            .store(params.passthrough, Ordering::Relaxed);
        self.muted.store(params.muted, Ordering::Relaxed);
        self.pitch.store(params.pitch, Ordering::Relaxed);
        self.index_rate
            .store(params.index_rate.to_bits(), Ordering::Relaxed);
    }

    pub fn set_pitch(&self, pitch: i32) {
        self.pitch.store(pitch.clamp(-24, 24), Ordering::Relaxed);
    }

    pub fn set_index_rate(&self, rate: f32) {
        self.index_rate
            .store(rate.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
}

fn rms_to_db(rms: f32) -> f32 {
    if rms <= 1e-6 {
        -80.0
    } else {
        (20.0 * rms.log10()).clamp(-80.0, 0.0)
    }
}

pub fn list_audio_devices() -> Result<AudioDevicesList, String> {
    let host = cpal::default_host();

    let default_in = host.default_input_device().and_then(|d| d.name().ok());
    let default_out = host.default_output_device().and_then(|d| d.name().ok());

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let is_default = default_in.as_deref() == Some(name.as_str());
                inputs.push(AudioDeviceInfo { name, is_default });
            }
        }
    }

    let mut outputs = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let is_default = default_out.as_deref() == Some(name.as_str());
                outputs.push(AudioDeviceInfo { name, is_default });
            }
        }
    }

    Ok(AudioDevicesList { inputs, outputs })
}

pub struct AudioEngine {
    running: Arc<AtomicBool>,
    pub shared: Arc<SharedAudioParams>,
    worker: Option<thread::JoinHandle<()>>,
}

impl AudioEngine {
    pub fn new(initial_params: &AudioParams) -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            shared: Arc::new(SharedAudioParams::new(initial_params)),
            worker: None,
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn update_params(&self, params: &AudioParams) {
        self.shared.update(params);
    }

    pub fn set_pitch(&self, pitch: i32) {
        self.shared.set_pitch(pitch);
    }

    pub fn set_index_rate(&self, rate: f32) {
        self.shared.set_index_rate(rate);
    }

    pub fn start_recording(&self) -> Result<String, String> {
        let sr = self.shared.sample_rate.load(Ordering::Relaxed).max(16000);
        let rec = WavRecorder::create(sr)?;
        let path_str = rec.path.to_string_lossy().to_string();
        let mut slot = self.shared.recorder.lock().map_err(|e| e.to_string())?;
        if let Some(old) = slot.take() {
            let _ = old.finalize();
        }
        *slot = Some(rec);
        Ok(path_str)
    }

    pub fn stop_recording(&self) -> Result<Option<String>, String> {
        let mut slot = self.shared.recorder.lock().map_err(|e| e.to_string())?;
        if let Some(rec) = slot.take() {
            Ok(Some(rec.finalize()?))
        } else {
            Ok(None)
        }
    }

    pub fn stop(&mut self) {
        let _ = self.stop_recording();
        self.running.store(false, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }

    pub fn start(&mut self, app: AppHandle, cfg: StartEngineConfig) -> Result<(), String> {
        self.stop();

        let running = self.running.clone();
        let shared = self.shared.clone();
        running.store(true, Ordering::SeqCst);

        let (tx_ready, rx_ready) = std::sync::mpsc::channel::<Result<(), String>>();

        let handle = thread::spawn(move || {
            let host = cpal::default_host();

            let input_device = match cfg.input_name {
                Some(ref name) => host
                    .input_devices()
                    .ok()
                    .and_then(|mut ds| ds.find(|d| d.name().ok().as_deref() == Some(name.as_str())))
                    .or_else(|| host.default_input_device()),
                None => host.default_input_device(),
            };

            let output_device = match cfg.output_name {
                Some(ref name) => host
                    .output_devices()
                    .ok()
                    .and_then(|mut ds| ds.find(|d| d.name().ok().as_deref() == Some(name.as_str())))
                    .or_else(|| host.default_output_device()),
                None => host.default_output_device(),
            };

            let monitor_device = cfg.monitor_name.and_then(|name| {
                host.output_devices()
                    .ok()
                    .and_then(|mut ds| ds.find(|d| d.name().ok().as_deref() == Some(name.as_str())))
            });

            let (Some(in_dev), Some(out_dev)) = (input_device, output_device) else {
                let _ =
                    tx_ready.send(Err("Could not find audio input or output device".to_string()));
                running.store(false, Ordering::SeqCst);
                return;
            };

            let in_config = match in_dev.default_input_config() {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx_ready.send(Err(format!("Input config error: {e}")));
                    running.store(false, Ordering::SeqCst);
                    return;
                }
            };

            let out_config = match out_dev.default_output_config() {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx_ready.send(Err(format!("Output config error: {e}")));
                    running.store(false, Ordering::SeqCst);
                    return;
                }
            };

            let in_channels = in_config.channels() as usize;
            let out_channels = out_config.channels() as usize;
            let in_sr = in_config.sample_rate().0;
            let out_sr = out_config.sample_rate().0;
            shared.sample_rate.store(out_sr, Ordering::Relaxed);

            let chunk_ms = cfg.chunk_ms.clamp(64, 512);
            let extra_ms = cfg.extra_ms.clamp(85, 2800);
            shared
                .buf_ms
                .store((chunk_ms as f32).to_bits(), Ordering::Relaxed);

            let chunk_samples = ((in_sr as u64 * chunk_ms as u64) / 1000) as usize;
            let left_ctx_samples = ((in_sr as u64 * extra_ms as u64) / 1000) as usize;
            let right_ctx_samples = ((in_sr as u64 * 52) / 1000) as usize;
            let total_window = left_ctx_samples + chunk_samples + right_ctx_samples;
            let win_16k = ((total_window as f64) * 16000.0 / (in_sr as f64)).round() as usize;

            if let Ok(mut err_slot) = shared.last_error.lock() {
                *err_slot = None;
            }
            let mut rvc_pipeline: Option<RvcPipeline> = None;
            if let Some(ref model_path) = cfg.model_onnx_path {
                match RvcPipeline::load(
                    model_path,
                    cfg.model_index_path.as_deref(),
                    cfg.model_sr,
                    &cfg.preferred_backend,
                    cfg.gpu_device_id,
                    &cfg.f0_method,
                    win_16k,
                ) {
                    Ok(pipe) => {
                        if let Ok(mut b) = shared.active_backend.lock() {
                            *b = pipe.active_backend.clone();
                        }
                        if let Ok(mut f) = shared.f0_active.lock() {
                            *f = pipe.active_f0.clone();
                        }
                        shared
                            .has_loaded_index
                            .store(pipe.has_index, Ordering::Relaxed);
                        shared.ai_active.store(true, Ordering::Relaxed);
                        rvc_pipeline = Some(pipe);
                    }
                    Err(e) => {
                        eprintln!("RVC pipeline not loaded ({e}); running in passthrough fallback.");
                        if let Ok(mut err_slot) = shared.last_error.lock() {
                            *err_slot = Some(e);
                        }
                        if let Ok(mut b) = shared.active_backend.lock() {
                            *b = "passthrough".to_string();
                        }
                        shared.has_loaded_index.store(false, Ordering::Relaxed);
                        shared.ai_active.store(false, Ordering::Relaxed);
                    }
                }
            } else {
                if let Ok(mut b) = shared.active_backend.lock() {
                    *b = "passthrough".to_string();
                }
                shared.has_loaded_index.store(false, Ordering::Relaxed);
                shared.ai_active.store(false, Ordering::Relaxed);
            }

            let mon_cfg_opt = monitor_device
                .as_ref()
                .and_then(|d| d.default_output_config().ok());
            let mon_sr = mon_cfg_opt
                .as_ref()
                .map(|c| c.sample_rate().0)
                .unwrap_or(out_sr);

            let ring_in_cap = (in_sr as usize * 3).max(96000);
            let ring_out_cap = (out_sr as usize * 3).max(96000);
            let ring_mon_cap = (mon_sr as usize * 3).max(96000);
            let (mut prod_in, mut cons_in) = RingBuffer::<f32>::new(ring_in_cap);
            let (mut prod_main, mut cons_main) = RingBuffer::<f32>::new(ring_out_cap);
            let (mut prod_mon, mut cons_mon) = RingBuffer::<f32>::new(ring_mon_cap);

            let has_monitor = monitor_device.is_some() && mon_cfg_opt.is_some();
            let max_drift_ms = (chunk_ms + 380).max(800) as usize;
            let max_main_queue = (out_sr as usize * max_drift_ms) / 1000;
            let target_main_queue = (out_sr as usize * (chunk_ms as usize + 60)) / 1000;
            let max_mon_queue = (mon_sr as usize * max_drift_ms) / 1000;
            let target_mon_queue = (mon_sr as usize * (chunk_ms as usize + 60)) / 1000;

            // Input callback: Mic Mute + optional 80 Hz High-Pass Biquad + Input Gain
            // (RNNoise & smooth Noise Gate run right after in the DSP thread so the audio driver callback stays ultra-fast!)
            let shared_in = shared.clone();
            let mut hpf = HighPassBiquad::new(80.0, in_sr as f32);

            let in_stream = in_dev.build_input_stream(
                &in_config.into(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if shared_in.muted.load(Ordering::Relaxed) {
                        shared_in
                            .input_rms
                            .store(0.0_f32.to_bits(), Ordering::Relaxed);
                        shared_in.gate_open.store(false, Ordering::Relaxed);
                        let frames = data.len() / in_channels.max(1);
                        for _ in 0..frames {
                            let _ = prod_in.push(0.0);
                        }
                        return;
                    }

                    let input_gain = f32::from_bits(shared_in.input_gain.load(Ordering::Relaxed));
                    let use_hpf = shared_in.highpass_enabled.load(Ordering::Relaxed);

                    let frames = data.len() / in_channels.max(1);
                    if frames == 0 {
                        return;
                    }

                    for frame in data.chunks_exact(in_channels.max(1)) {
                        let raw_mono = frame.iter().copied().sum::<f32>() / (in_channels as f32);
                        let filtered = if use_hpf {
                            hpf.process(raw_mono)
                        } else {
                            raw_mono
                        };
                        let gained = (filtered * input_gain).clamp(-1.5, 1.5);
                        let _ = prod_in.push(gained);
                    }
                },
                |err| eprintln!("Audio input stream error: {err}"),
                None,
            );

            let shared_out = shared.clone();
            let out_stream = out_dev.build_output_stream(
                &out_config.into(),
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let out_gain = f32::from_bits(shared_out.output_gain.load(Ordering::Relaxed));
                    let use_limiter = shared_out.limiter_enabled.load(Ordering::Relaxed);
                    // Self-heal clock drift or temporary OS audio stall so latency never stays stuck high
                    if cons_main.slots() > max_main_queue {
                        let drop_n = cons_main.slots().saturating_sub(target_main_queue);
                        for _ in 0..drop_n {
                            let _ = cons_main.pop();
                        }
                    }
                    let queued = cons_main.slots() as f32;
                    let latency = (queued / out_sr.max(1) as f32) * 1000.0;
                    shared_out.latency_ms.store(latency.to_bits(), Ordering::Relaxed);

                    let mut sum_sq = 0.0_f32;
                    let mut count = 0usize;

                    for frame in data.chunks_exact_mut(out_channels.max(1)) {
                        let s = cons_main.pop().unwrap_or(0.0) * out_gain;
                        let processed = if use_limiter {
                            soft_limit(s)
                        } else {
                            s.clamp(-1.0, 1.0)
                        };
                        sum_sq += processed * processed;
                        count += 1;
                        for ch in frame.iter_mut() {
                            *ch = processed;
                        }
                    }

                    if count > 0 {
                        let rms = (sum_sq / count as f32).sqrt();
                        shared_out.output_rms.store(rms.to_bits(), Ordering::Relaxed);
                    }
                },
                |err| eprintln!("Audio output stream error: {err}"),
                None,
            );

            let mon_stream = if let (Some(mon_dev), Some(mon_cfg)) = (monitor_device, mon_cfg_opt) {
                let mon_ch = mon_cfg.channels() as usize;
                let shared_mon = shared.clone();
                mon_dev
                    .build_output_stream(
                        &mon_cfg.into(),
                        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                            if cons_mon.slots() > max_mon_queue {
                                let drop_n = cons_mon.slots().saturating_sub(target_mon_queue);
                                for _ in 0..drop_n {
                                    let _ = cons_mon.pop();
                                }
                            }
                            let enabled = shared_mon.monitor_enabled.load(Ordering::Relaxed);
                            let mon_gain =
                                f32::from_bits(shared_mon.monitor_gain.load(Ordering::Relaxed));
                            let use_limiter = shared_mon.limiter_enabled.load(Ordering::Relaxed);
                            for frame in data.chunks_exact_mut(mon_ch.max(1)) {
                                let raw = cons_mon.pop().unwrap_or(0.0);
                                let sample = if enabled {
                                    let g = raw * mon_gain;
                                    if use_limiter {
                                        soft_limit(g)
                                    } else {
                                        g.clamp(-1.0, 1.0)
                                    }
                                } else {
                                    0.0
                                };
                                for ch in frame.iter_mut() {
                                    *ch = sample;
                                }
                            }
                        },
                        |err| eprintln!("Audio monitor stream error: {err}"),
                        None,
                    )
                    .ok()
            } else {
                None
            };

            let (Ok(in_s), Ok(out_s)) = (in_stream, out_stream) else {
                let _ = tx_ready.send(Err("Failed to open audio streams".to_string()));
                running.store(false, Ordering::SeqCst);
                return;
            };

            if let Err(e) = in_s.play().and_then(|_| out_s.play()) {
                let _ = tx_ready.send(Err(format!("Failed to start audio playback: {e}")));
                running.store(false, Ordering::SeqCst);
                return;
            }
            if let Some(ref m) = mon_stream {
                let _ = m.play();
            }

            let _ = tx_ready.send(Ok(()));

            let running_ai = running.clone();
            let shared_ai = shared.clone();

            let ai_thread = thread::spawn(move || {
                let mut rolling = vec![0.0_f32; total_window];
                let mut pending: Vec<f32> = Vec::with_capacity(chunk_samples * 2);
                let mut rnnoise = RnnoiseProcessor::new();
                let mut was_passthrough = false;
                let mut gate_env: f32 = 0.0;
                let attack_coeff = (-1.0 / ((in_sr as f32) * 0.003).max(1.0)).exp();
                let release_coeff = (-1.0 / ((in_sr as f32) * 0.140).max(1.0)).exp();

                let push_output_block = |samples: &[f32],
                                         prod_main: &mut rtrb::Producer<f32>,
                                         prod_mon: &mut rtrb::Producer<f32>,
                                         shared_ai: &SharedAudioParams| {
                    let out_gain = f32::from_bits(shared_ai.output_gain.load(Ordering::Relaxed));
                    let use_limiter = shared_ai.limiter_enabled.load(Ordering::Relaxed);
                    if let Ok(mut rec_guard) = shared_ai.recorder.try_lock() {
                        if let Some(ref mut rec) = *rec_guard {
                            let gained: Vec<f32> = samples
                                .iter()
                                .map(|&s| {
                                    let g = s * out_gain;
                                    if use_limiter {
                                        soft_limit(g)
                                    } else {
                                        g.clamp(-1.0, 1.0)
                                    }
                                })
                                .collect();
                            rec.push_samples(&gained);
                        }
                    }
                    for &s in samples {
                        let _ = prod_main.push(s);
                    }
                    if has_monitor {
                        if mon_sr == out_sr {
                            for &s in samples {
                                let _ = prod_mon.push(s);
                            }
                        } else if !samples.is_empty() {
                            let mon_samples = resample_linear(samples, out_sr, mon_sr);
                            for s in mon_samples {
                                let _ = prod_mon.push(s);
                            }
                        }
                    }
                };

                while running_ai.load(Ordering::Relaxed) {
                    let avail = cons_in.slots();
                    if avail == 0 {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }

                    // 1. Pop raw input samples
                    let mut raw_in = Vec::with_capacity(avail);
                    for _ in 0..avail {
                        if let Ok(s) = cons_in.pop() {
                            raw_in.push(s);
                        }
                    }

                    // 2. Apply Neural Mic Denoiser (RNNoise) if enabled!
                    let denoise_on = shared_ai.denoise_enabled.load(Ordering::Relaxed);
                    let denoise_str =
                        f32::from_bits(shared_ai.denoise_strength.load(Ordering::Relaxed));
                    let denoised = if denoise_on && denoise_str > 0.001 {
                        rnnoise.process(&raw_in, in_sr, denoise_str)
                    } else {
                        rnnoise.reset();
                        raw_in
                    };

                    if denoised.is_empty() {
                        continue;
                    }

                    // 3. Measure post-denoise input RMS & apply smooth Attack/Release Noise Gate!
                    // Measuring RMS AFTER RNNoise means fan/keyboard noise won't falsely open the Noise Gate!
                    let sum_sq: f32 = denoised.iter().map(|s| s * s).sum();
                    let rms = (sum_sq / denoised.len() as f32).sqrt();
                    shared_ai.input_rms.store(rms.to_bits(), Ordering::Relaxed);

                    let gate_db = f32::from_bits(shared_ai.noise_gate_db.load(Ordering::Relaxed));
                    let gate_lin = 10.0_f32.powf(gate_db / 20.0);
                    let gate_open = rms >= gate_lin;
                    shared_ai.gate_open.store(gate_open, Ordering::Relaxed);
                    let target_env = if gate_open { 1.0_f32 } else { 0.0_f32 };

                    let mut clean_in = Vec::with_capacity(denoised.len());
                    for s in denoised {
                        let coeff = if target_env > gate_env {
                            attack_coeff
                        } else {
                            release_coeff
                        };
                        gate_env = coeff * gate_env + (1.0 - coeff) * target_env;
                        let gated = if gate_env < 1e-4 {
                            0.0
                        } else {
                            (s * gate_env).clamp(-1.0, 1.0)
                        };
                        clean_in.push(gated);
                    }

                    let passthrough = shared_ai.passthrough.load(Ordering::Relaxed);

                    if passthrough || rvc_pipeline.is_none() {
                        was_passthrough = true;
                        shared_ai.inference_ms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                        let dry = if in_sr != out_sr {
                            resample_linear(&clean_in, in_sr, out_sr)
                        } else {
                            clean_in
                        };
                        push_output_block(&dry, &mut prod_main, &mut prod_mon, &shared_ai);
                        pending.clear();
                        continue;
                    }

                    if was_passthrough {
                        was_passthrough = false;
                        rolling.fill(0.0);
                        if let Some(ref mut pipe) = rvc_pipeline {
                            pipe.reset_sola();
                        }
                    }

                    pending.extend_from_slice(&clean_in);

                    while pending.len() >= chunk_samples {
                        let chunk: Vec<f32> = pending.drain(..chunk_samples).collect();

                        rolling.copy_within(chunk_samples.., 0);
                        let start_idx = total_window - chunk_samples;
                        rolling[start_idx..].copy_from_slice(&chunk);

                        let peak = rolling[left_ctx_samples..]
                            .iter()
                            .fold(0.0_f32, |m, &x| m.max(x.abs()));
                        if peak < 1e-5 {
                            if let Some(ref mut pipe) = rvc_pipeline {
                                pipe.reset_sola();
                            }
                            shared_ai.inference_ms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                            let out_len = ((chunk_samples as f64) * (out_sr as f64)
                                / (in_sr as f64))
                                .round() as usize;
                            let silence = vec![0.0_f32; out_len];
                            push_output_block(&silence, &mut prod_main, &mut prod_mon, &shared_ai);
                            continue;
                        }

                        if let Some(ref mut pipe) = rvc_pipeline {
                            let pitch = shared_ai.pitch.load(Ordering::Relaxed);
                            let index_rate =
                                f32::from_bits(shared_ai.index_rate.load(Ordering::Relaxed));
                            let xfade_ms = shared_ai.sola_crossfade_ms.load(Ordering::Relaxed);

                            let t0 = Instant::now();
                            match pipe.process_window(
                                &rolling,
                                in_sr,
                                out_sr,
                                chunk_samples,
                                right_ctx_samples,
                                pitch,
                                index_rate,
                                xfade_ms,
                            ) {
                                Ok(converted) => {
                                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                                    shared_ai.inference_ms.store(ms.to_bits(), Ordering::Relaxed);
                                    push_output_block(
                                        &converted,
                                        &mut prod_main,
                                        &mut prod_mon,
                                        &shared_ai,
                                    );
                                }
                                Err(err) => {
                                    eprintln!("RVC chunk error: {err}");
                                    if let Ok(mut err_slot) = shared_ai.last_error.lock() {
                                        *err_slot = Some(err);
                                    }
                                    let fallback_out = if in_sr != out_sr {
                                        resample_linear(&chunk, in_sr, out_sr)
                                    } else {
                                        chunk
                                    };
                                    push_output_block(
                                        &fallback_out,
                                        &mut prod_main,
                                        &mut prod_mon,
                                        &shared_ai,
                                    );
                                }
                            }
                        }
                    }
                }
            });

            while running.load(Ordering::Relaxed) {
                let in_rms = f32::from_bits(shared.input_rms.load(Ordering::Relaxed));
                let out_rms = f32::from_bits(shared.output_rms.load(Ordering::Relaxed));
                let queue_ms = f32::from_bits(shared.latency_ms.load(Ordering::Relaxed));
                let res_ms = f32::from_bits(shared.inference_ms.load(Ordering::Relaxed));
                let buf_ms = f32::from_bits(shared.buf_ms.load(Ordering::Relaxed)).max(1.0);
                let gate_open = shared.gate_open.load(Ordering::Relaxed);
                let muted = shared.muted.load(Ordering::Relaxed);
                let denoise_active = shared.denoise_enabled.load(Ordering::Relaxed)
                    && f32::from_bits(shared.denoise_strength.load(Ordering::Relaxed)) > 0.001;
                let sr = shared.sample_rate.load(Ordering::Relaxed);
                let ai_active = shared.ai_active.load(Ordering::Relaxed)
                    && !shared.passthrough.load(Ordering::Relaxed);
                let index_rate = f32::from_bits(shared.index_rate.load(Ordering::Relaxed));
                let index_active = ai_active
                    && shared.has_loaded_index.load(Ordering::Relaxed)
                    && index_rate > 0.001;

                let active_backend = shared
                    .active_backend
                    .lock()
                    .map(|s| s.clone())
                    .unwrap_or_else(|_| "passthrough".to_string());
                let f0_active = shared
                    .f0_active
                    .lock()
                    .map(|s| s.clone())
                    .unwrap_or_else(|_| "yin".to_string());
                let last_error = shared.last_error.lock().ok().and_then(|e| e.clone());

                let (recording, recording_secs) = shared
                    .recorder
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().map(|r| (true, r.duration_secs())))
                    .unwrap_or((false, 0.0));

                let rtf = if ai_active { res_ms / buf_ms } else { 0.0 };
                let e2e_ms = if ai_active {
                    buf_ms + res_ms + 28.0
                } else {
                    queue_ms + if denoise_active { 10.0 } else { 0.0 }
                };
                let gpu_overload = ai_active && res_ms >= buf_ms * 0.98;

                let _ = app.emit(
                    "audio-metrics",
                    AudioMetricsEvent {
                        running: true,
                        muted,
                        ai_active,
                        denoise_active,
                        active_backend,
                        f0_active,
                        index_active,
                        input_db: rms_to_db(in_rms),
                        output_db: rms_to_db(out_rms),
                        gate_open,
                        buf_ms: (buf_ms * 10.0).round() / 10.0,
                        res_ms: (res_ms * 10.0).round() / 10.0,
                        rtf: (rtf * 100.0).round() / 100.0,
                        e2e_ms: (e2e_ms * 10.0).round() / 10.0,
                        gpu_overload,
                        latency_ms: (queue_ms * 10.0).round() / 10.0,
                        inference_ms: (res_ms * 10.0).round() / 10.0,
                        sample_rate: sr,
                        recording,
                        recording_secs: (recording_secs * 10.0).round() / 10.0,
                        last_error,
                    },
                );

                thread::sleep(Duration::from_millis(33));
            }

            let _ = ai_thread.join();
            drop(mon_stream);
            drop(out_s);
            drop(in_s);

            let _ = app.emit(
                "audio-metrics",
                AudioMetricsEvent {
                    running: false,
                    muted: false,
                    ai_active: false,
                    denoise_active: false,
                    active_backend: "stopped".to_string(),
                    f0_active: "yin".to_string(),
                    index_active: false,
                    input_db: -80.0,
                    output_db: -80.0,
                    gate_open: false,
                    buf_ms: 0.0,
                    res_ms: 0.0,
                    rtf: 0.0,
                    e2e_ms: 0.0,
                    gpu_overload: false,
                    latency_ms: 0.0,
                    inference_ms: 0.0,
                    sample_rate: shared.sample_rate.load(Ordering::Relaxed),
                    recording: false,
                    recording_secs: 0.0,
                    last_error: None,
                },
            );
        });

        self.worker = Some(handle);

        rx_ready
            .recv_timeout(Duration::from_secs(30))
            .map_err(|_| "Timed out starting audio/AI engine".to_string())?
    }
}
