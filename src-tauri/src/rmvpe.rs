//! RMVPE (Robust Model for Vocal Pitch Estimation) ONNX GPU Pitch Extractor.
//! Computes exact 128-band HTK+Slaney log-mel spectrograms (`n_fft=1024, hop=160` @ 16 kHz)
//! via `rustfft`, runs `rmvpe.onnx` on DirectML / CPU, and decodes 360-bin pitch salience.

use crate::rvc::{build_cpu_session, build_session_with_fallback, models_dir, ModelDownloadProgress};
use ndarray::{Array2, Array3};
use ort::session::Session;
use ort::value::Tensor;
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use tauri::{AppHandle, Emitter};

const RMVPE_URLS: &[&str] = &[
    "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx",
];

const N_FFT: usize = 1024;
const HOP_LEN: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1; // 513
const N_MELS: usize = 128;

pub fn rmvpe_path() -> PathBuf {
    models_dir().join("rmvpe.onnx")
}

pub fn is_rmvpe_ready() -> (bool, f32) {
    let path = rmvpe_path();
    let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let ready = size > 30 * 1024 * 1024;
    let mb = (size as f32 / (1024.0 * 1024.0) * 10.0).round() / 10.0;
    (ready, mb)
}

pub fn download_rmvpe(app: &AppHandle) -> Result<(), String> {
    let target = rmvpe_path();
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp_path = target.with_extension("onnx.part");

    let mut last_err = String::new();
    for url in RMVPE_URLS {
        match ureq::get(url).call() {
            Ok(resp) => {
                let total_bytes: u64 = resp
                    .header("Content-Length")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(362_000_000);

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
                                model_name: "RMVPE F0".to_string(),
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

    Err(format!("Failed to download RMVPE model: {last_err}"))
}

fn hz_to_mel_htk(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz_htk(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// Builds a `[N_MELS * N_BINS]` HTK mel filterbank with Slaney area normalization
/// matching `librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)`.
fn build_rmvpe_mel_basis() -> Vec<f32> {
    let sr = 16000.0_f32;
    let fmin = 30.0_f32;
    let fmax = 8000.0_f32;

    let mel_min = hz_to_mel_htk(fmin);
    let mel_max = hz_to_mel_htk(fmax);

    let mut mel_pts = Vec::with_capacity(N_MELS + 2);
    for i in 0..(N_MELS + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f32) / ((N_MELS + 1) as f32);
        mel_pts.push(mel_to_hz_htk(m));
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
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * N_BINS + k] = w;
        }
    }
    weights
}

pub struct RmvpeExtractor {
    session: Session,
    input_name: String,
    expects_mel_3d: bool,
    fft: Arc<dyn Fft<f32>>,
    hann_window: Vec<f32>,
    mel_basis: Vec<f32>,
    cents_mapping: [f32; 360],
}

impl RmvpeExtractor {
    pub fn load(
        preferred_backend: &str,
        gpu_device_id: Option<i32>,
        window_16k_samples: usize,
    ) -> Result<Self, String> {
        let path = rmvpe_path();
        if !path.exists() {
            return Err("RMVPE_MISSING".to_string());
        }

        let n_frames = window_16k_samples / HOP_LEN + 1;
        let t_padded = ((n_frames + 31) / 32) * 32;

        let dim_overrides = [
            ("time", t_padded as i64),
            ("sample_length", window_16k_samples as i64),
        ];

        let (session, backend) =
            build_session_with_fallback(&path, preferred_backend, gpu_device_id, &dim_overrides)?;

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input".to_string());

        let expects_mel_3d = session
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_shape())
            .map(|s| s.len() == 3)
            .unwrap_or(true);

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);

        // Periodic Hann window matching `torch.hann_window(1024)`
        let hann_window: Vec<f32> = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (n as f32) / (N_FFT as f32)).cos())
            .collect();

        let mel_basis = build_rmvpe_mel_basis();

        let mut cents_mapping = [0.0_f32; 360];
        for (i, slot) in cents_mapping.iter_mut().enumerate() {
            *slot = 20.0 * (i as f32) + 1997.3794;
        }

        let mut extractor = Self {
            session,
            input_name,
            expects_mel_3d,
            fft,
            hann_window,
            mel_basis,
            cents_mapping,
        };

        // Warmup & runtime GPU fallback check across all non-CPU EPs
        let dummy = vec![0.0_f32; window_16k_samples];
        if let Err(e) = extractor.extract_f0(&dummy, n_frames, 0) {
            if !backend.starts_with("cpu") {
                eprintln!("RMVPE GPU warmup failed ({e}), falling back to CPU...");
                extractor.session = build_cpu_session(&path)?;
                let _ = extractor.extract_f0(&dummy, n_frames, 0)?;
            } else {
                return Err(e);
            }
        }

        Ok(extractor)
    }

    fn compute_log_mel(&self, audio_16k: &[f32]) -> (Vec<f32>, usize, usize) {
        let pad = N_FFT / 2;
        let len = audio_16k.len();
        let mut padded = vec![0.0_f32; len + N_FFT];

        // Reflect pad if audio is long enough, else zero pad
        if len > pad {
            for i in 0..pad {
                padded[i] = audio_16k[pad - i];
                padded[pad + len + i] = audio_16k[len - 2 - i];
            }
        }
        padded[pad..pad + len].copy_from_slice(audio_16k);

        let n_frames = (padded.len() - N_FFT) / HOP_LEN + 1;
        let t_padded = ((n_frames + 31) / 32) * 32;

        // Mel tensor in `[N_MELS, t_padded]` row-major layout (`[1, 128, t_padded]`)
        let mut mel = vec![0.0_f32; N_MELS * t_padded];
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

            for m in 0..N_MELS {
                let row = &self.mel_basis[m * N_BINS..(m + 1) * N_BINS];
                let mut sum = 0.0_f32;
                for k in 0..N_BINS {
                    sum += row[k] * mag[k];
                }
                mel[m * t_padded + frame] = sum.max(1e-5).ln();
            }
        }

        // Replicate last valid frame into U-Net padding columns
        if n_frames > 0 && t_padded > n_frames {
            for m in 0..N_MELS {
                let last_val = mel[m * t_padded + (n_frames - 1)];
                for f in n_frames..t_padded {
                    mel[m * t_padded + f] = last_val;
                }
            }
        }

        (mel, n_frames, t_padded)
    }

    pub fn extract_f0(
        &mut self,
        audio_16k: &[f32],
        target_frames: usize,
        pitch_shift: i32,
    ) -> Result<(Vec<i64>, Vec<f32>), String> {
        let outputs = if self.expects_mel_3d {
            let (mel_data, _, t_padded) = self.compute_log_mel(audio_16k);
            let arr = Array3::from_shape_vec((1, N_MELS, t_padded), mel_data)
                .map_err(|e| e.to_string())?;
            let tensor = Tensor::from_array(arr).map_err(|e| e.to_string())?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(|e| format!("RMVPE inference failed: {e}"))?
        } else {
            let arr = Array2::from_shape_vec((1, audio_16k.len()), audio_16k.to_vec())
                .map_err(|e| e.to_string())?;
            let tensor = Tensor::from_array(arr).map_err(|e| e.to_string())?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(|e| format!("RMVPE inference failed: {e}"))?
        };

        let (shape, salience) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("RMVPE extract failed: {e}"))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        // Output can be [1, 360, T] or [1, T, 360] or [T, 360]
        let (bins_first, n_out_frames) = if dims.len() == 3 && dims[1] == 360 {
            (true, dims[2])
        } else if dims.len() == 3 && dims[2] == 360 {
            (false, dims[1])
        } else if dims.len() == 2 && dims[1] == 360 {
            (false, dims[0])
        } else {
            return Err(format!("Unexpected RMVPE output shape: {dims:?}"));
        };

        let shift_mult = 2.0_f32.powf(pitch_shift as f32 / 12.0);
        let mut f0_hz = vec![0.0_f32; target_frames];
        const THR: f32 = 0.03;

        let get_sal = |frame: usize, bin: usize| -> f32 {
            if bins_first {
                salience[bin * n_out_frames + frame]
            } else {
                salience[frame * 360 + bin]
            }
        };

        for t in 0..target_frames {
            let src_t = t.min(n_out_frames.saturating_sub(1));
            let mut best_bin = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for b in 0..360 {
                let v = get_sal(src_t, b);
                if v > best_val {
                    best_val = v;
                    best_bin = b;
                }
            }

            if best_val > THR {
                let lo = best_bin.saturating_sub(4);
                let hi = (best_bin + 4).min(359);
                let mut weighted_cents = 0.0_f32;
                let mut sal_sum = 0.0_f32;
                for b in lo..=hi {
                    let s = get_sal(src_t, b);
                    weighted_cents += s * self.cents_mapping[b];
                    sal_sum += s;
                }
                if sal_sum > 1e-8 {
                    let cents = weighted_cents / sal_sum;
                    let hz = 10.0 * 2.0_f32.powf(cents / 1200.0) * shift_mult;
                    if (40.0..=1400.0).contains(&hz) {
                        f0_hz[t] = hz;
                    }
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
