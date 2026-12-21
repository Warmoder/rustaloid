//! FCPE (Fast Context-based Pitch Estimator) ONNX GPU Pitch Extractor (~41 MB).
//! Lightweight Conformer-based vocal pitch model — ~9x smaller and 2-3x faster than RMVPE.
//! Supports both all-in-one waveform `fcpe.onnx` (`audio: [1, N, 1] -> f0_hz: [1, T, 1]`)
//! and mel-input `fcpe.onnx` (`mel: [1, T, 128] -> latent: [1, T, 360]`).

use crate::rvc::{build_cpu_session, build_session_with_fallback, models_dir, ModelDownloadProgress};
use ndarray::Array3;
use ort::session::Session;
use ort::value::Tensor;
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use tauri::{AppHandle, Emitter};

const FCPE_URLS: &[&str] = &[
    "https://huggingface.co/gzivdo/fcpe-onnx/resolve/main/fcpe.onnx",
    "https://huggingface.co/SVCFusion/things/resolve/main/fcpe.onnx",
];

const N_FFT: usize = 1024;
const HOP_LEN: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
const N_MELS: usize = 128;

pub fn fcpe_path() -> PathBuf {
    models_dir().join("fcpe.onnx")
}

pub fn is_fcpe_ready() -> (bool, f32) {
    let path = fcpe_path();
    let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let ready = size > 10 * 1024 * 1024;
    let mb = (size as f32 / (1024.0 * 1024.0) * 10.0).round() / 10.0;
    (ready, mb)
}

pub fn download_fcpe(app: &AppHandle) -> Result<(), String> {
    let target = fcpe_path();
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp_path = target.with_extension("onnx.part");

    let mut last_err = String::new();
    for url in FCPE_URLS {
        match ureq::get(url).call() {
            Ok(resp) => {
                let total_bytes: u64 = resp
                    .header("Content-Length")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(43_612_026);

                let mut reader = resp.into_reader();
                let mut file = File::create(&tmp_path).map_err(|e| e.to_string())?;
                let mut buf = vec![0u8; 256 * 1024];
                let mut downloaded: u64 = 0;
                let mut last_pct: i32 = -1;

                loop {
                    let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                    downloaded += n as u64;

                    let pct = if total_bytes > 0 {
                        ((downloaded as f64 / total_bytes as f64) * 100.0).min(100.0) as f32
                    } else {
                        0.0
                    };
                    let pct_int = pct as i32;
                    if pct_int != last_pct {
                        last_pct = pct_int;
                        let _ = app.emit(
                            "model-download-progress",
                            ModelDownloadProgress {
                                model_name: "FCPE F0".to_string(),
                                downloaded_bytes: downloaded,
                                total_bytes,
                                percent: (pct * 10.0).round() / 10.0,
                            },
                        );
                    }
                }
                file.flush().map_err(|e| e.to_string())?;
                drop(file);

                if target.exists() {
                    let _ = fs::remove_file(&target);
                }
                fs::rename(&tmp_path, &target).map_err(|e| e.to_string())?;
                return Ok(());
            }
            Err(e) => {
                last_err = format!("{url}: {e}");
            }
        }
    }

    Err(format!("Failed to download FCPE model: {last_err}"))
}

/// Slaney mel scale (`htk=False`, `fmin=0, fmax=8000`) used by TorchFCPE mel-input models.
fn hz_to_mel_slaney(hz: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    const LOGSTEP: f32 = 0.068751777; // ln(6.4) / 27.0
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOGSTEP
    } else {
        hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    const LOGSTEP: f32 = 0.068751777;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (LOGSTEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_SP * mel
    }
}

fn build_fcpe_mel_basis() -> Vec<f32> {
    let sr = 16000.0_f32;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(8000.0);

    let mut mel_pts = Vec::with_capacity(N_MELS + 2);
    for i in 0..(N_MELS + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f32) / ((N_MELS + 1) as f32);
        mel_pts.push(mel_to_hz_slaney(m));
    }

    let fft_freqs: Vec<f32> = (0..N_BINS)
        .map(|k| (k as f32) * sr / (N_FFT as f32))
        .collect();

    let mut weights = vec![0.0_f32; N_MELS * N_BINS];
    for m in 0..N_MELS {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-8);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left).max(1e-8);
            let upper = (f_right - freq) / (f_right - f_center).max(1e-8);
            weights[m * N_BINS + k] = lower.min(upper).max(0.0) * enorm;
        }
    }
    weights
}

pub struct FcpeExtractor {
    session: Session,
    input_name: String,
    expects_mel_input: bool,
    fft: Arc<dyn Fft<f32>>,
    hann_window: Vec<f32>,
    mel_basis: Vec<f32>,
    cents_table: [f32; 360],
}

impl FcpeExtractor {
    pub fn load(
        preferred_backend: &str,
        gpu_device_id: Option<i32>,
        window_16k_samples: usize,
    ) -> Result<Self, String> {
        let path = fcpe_path();
        if !path.exists() {
            return Err("FCPE_MISSING".to_string());
        }

        let n_frames = window_16k_samples / HOP_LEN + 1;
        let dim_overrides = [
            ("batch", 1),
            ("n_samples", window_16k_samples as i64),
            ("n_frames", n_frames as i64),
            ("time", n_frames as i64),
        ];

        let (session, backend) =
            build_session_with_fallback(&path, preferred_backend, gpu_device_id, &dim_overrides)?;

        let first_in = session
            .inputs()
            .first()
            .ok_or_else(|| "FCPE ONNX has no inputs".to_string())?;
        let input_name = first_in.name().to_string();
        let last_dim = first_in
            .dtype()
            .tensor_shape()
            .and_then(|s| s.last().copied())
            .unwrap_or(1);
        let expects_mel_input = input_name.contains("mel") || last_dim == 128;

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let hann_window: Vec<f32> = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (n as f32) / (N_FFT as f32)).cos())
            .collect();
        let mel_basis = build_fcpe_mel_basis();

        // TorchFCPE 360-bin cents table from 32.70 Hz (1200*log2(32.7032/10)) to 1975.5 Hz
        let c_min = 1200.0 * (32.7032_f32 / 10.0).log2();
        let c_max = 1200.0 * (1975.5332_f32 / 10.0).log2();
        let mut cents_table = [0.0_f32; 360];
        for (i, slot) in cents_table.iter_mut().enumerate() {
            *slot = c_min + (c_max - c_min) * (i as f32) / 359.0;
        }

        let mut ext = Self {
            session,
            input_name,
            expects_mel_input,
            fft,
            hann_window,
            mel_basis,
            cents_table,
        };

        let dummy = vec![0.0_f32; window_16k_samples];
        if let Err(e) = ext.extract_f0(&dummy, n_frames, 0) {
            if !backend.starts_with("cpu") {
                eprintln!("FCPE GPU warmup failed ({e}), falling back to CPU...");
                ext.session = build_cpu_session(&path)?;
                let _ = ext.extract_f0(&dummy, n_frames, 0)?;
            } else {
                return Err(e);
            }
        }

        Ok(ext)
    }

    fn compute_mel_frames_first(&self, audio_16k: &[f32]) -> (Vec<f32>, usize) {
        let pad = (N_FFT - HOP_LEN) / 2; // 432
        let len = audio_16k.len();
        let mut padded = vec![0.0_f32; len + pad * 2];
        if len > pad {
            for i in 0..pad {
                padded[i] = audio_16k[pad - i];
                padded[pad + len + i] = audio_16k[len - 2 - i];
            }
        }
        padded[pad..pad + len].copy_from_slice(audio_16k);

        let n_frames = (padded.len().saturating_sub(N_FFT)) / HOP_LEN + 1;
        // Layout `[1, n_frames, 128]`
        let mut mel = vec![0.0_f32; n_frames * N_MELS];
        let mut fft_buf = vec![Complex { re: 0.0_f32, im: 0.0_f32 }; N_FFT];
        let mut mag = vec![0.0_f32; N_BINS];

        for frame in 0..n_frames {
            let start = frame * HOP_LEN;
            for n in 0..N_FFT {
                fft_buf[n] = Complex {
                    re: padded[start + n] * self.hann_window[n],
                    im: 0.0,
                };
            }
            self.fft.process(&mut fft_buf);
            for k in 0..N_BINS {
                let c = fft_buf[k];
                mag[k] = (c.re * c.re + c.im * c.im + 1e-9).sqrt();
            }
            let out_row = &mut mel[frame * N_MELS..(frame + 1) * N_MELS];
            for m in 0..N_MELS {
                let row = &self.mel_basis[m * N_BINS..(m + 1) * N_BINS];
                let mut sum = 0.0_f32;
                for k in 0..N_BINS {
                    sum += row[k] * mag[k];
                }
                out_row[m] = sum.max(1e-5).ln();
            }
        }
        (mel, n_frames)
    }

    pub fn extract_f0(
        &mut self,
        audio_16k: &[f32],
        target_frames: usize,
        pitch_shift: i32,
    ) -> Result<(Vec<i64>, Vec<f32>), String> {
        let shift_mult = 2.0_f32.powf(pitch_shift as f32 / 12.0);
        let mut f0_hz = vec![0.0_f32; target_frames];

        if self.expects_mel_input {
            let (mel_data, n_frames) = self.compute_mel_frames_first(audio_16k);
            let arr = Array3::from_shape_vec((1, n_frames, N_MELS), mel_data)
                .map_err(|e| e.to_string())?;
            let tensor = Tensor::from_array(arr).map_err(|e| e.to_string())?;
            let outputs = self
                .session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(|e| format!("FCPE mel inference failed: {e}"))?;
            let (shape, latent) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            let out_frames = shape.get(1).copied().unwrap_or(n_frames as i64) as usize;

            for t in 0..target_frames {
                let st = t.min(out_frames.saturating_sub(1));
                let row = &latent[st * 360..(st + 1) * 360];
                let mut best_b = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (b, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_b = b;
                    }
                }
                if best_v > 0.006 {
                    let lo = best_b.saturating_sub(4);
                    let hi = (best_b + 4).min(359);
                    let mut wc = 0.0_f32;
                    let mut ws = 0.0_f32;
                    for b in lo..=hi {
                        wc += row[b] * self.cents_table[b];
                        ws += row[b];
                    }
                    if ws > 1e-8 {
                        let hz = 10.0 * 2.0_f32.powf((wc / ws) / 1200.0) * shift_mult;
                        if (40.0..=1400.0).contains(&hz) {
                            f0_hz[t] = hz;
                        }
                    }
                }
            }
        } else {
            // Waveform-input FCPE (`audio: [1, N, 1] -> f0_hz: [1, T, 1]`)
            let arr = Array3::from_shape_vec((1, audio_16k.len(), 1), audio_16k.to_vec())
                .map_err(|e| e.to_string())?;
            let tensor = Tensor::from_array(arr).map_err(|e| e.to_string())?;
            let outputs = self
                .session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(|e| format!("FCPE waveform inference failed: {e}"))?;
            let (_, raw_f0) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;

            let out_len = raw_f0.len().max(1);
            for t in 0..target_frames {
                let st = t.min(out_len - 1);
                let hz = raw_f0[st] * shift_mult;
                if hz.is_finite() && (40.0..=1400.0).contains(&hz) {
                    f0_hz[t] = hz;
                }
            }
        }

        let f0_mel_min = 1127.0 * (1.0 + 50.0 / 700.0_f32).ln();
        let f0_mel_max = 1127.0 * (1.0 + 1100.0 / 700.0_f32).ln();
        let pitch_coarse: Vec<i64> = f0_hz
            .iter()
            .map(|&f| {
                if f <= 0.0 {
                    1
                } else {
                    let mel = 1127.0 * (1.0 + f / 700.0).ln();
                    let norm = (mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
                    (norm.round() as i64).clamp(1, 255)
                }
            })
            .collect();

        Ok((pitch_coarse, f0_hz))
    }
}
