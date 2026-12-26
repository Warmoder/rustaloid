use crate::config::app_data_root;
use crate::faiss_index::FaissIndex;
use crate::fcpe::{fcpe_path, is_fcpe_ready, FcpeExtractor};
use crate::rmvpe::{is_rmvpe_ready, rmvpe_path, RmvpeExtractor};
use half::f16;
use ndarray::{Array1, Array2, Array3};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tauri::{AppHandle, Emitter};

const CONTENTVEC_URLS: &[&str] = &[
    "https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/resolve/main/vec-768-layer-12.onnx",
    "https://huggingface.co/ozada/onnx_rvc/resolve/main/vec-768-layer-12.onnx",
];

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn get_ort_env() -> Result<&'static Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("rustaloid")
        .build()
        .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = ORT_ENV.set(env);
    ORT_ENV
        .get()
        .ok_or_else(|| "Failed to retrieve ONNX Runtime environment".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BaseModelsStatus {
    pub contentvec_ready: bool,
    pub contentvec_path: String,
    pub contentvec_size_mb: f32,
    pub rmvpe_ready: bool,
    pub rmvpe_path: String,
    pub rmvpe_size_mb: f32,
    pub fcpe_ready: bool,
    pub fcpe_path: String,
    pub fcpe_size_mb: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadProgress {
    pub model_name: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: f32,
}

pub fn models_dir() -> PathBuf {
    let dir = app_data_root().join("models");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn contentvec_path() -> PathBuf {
    models_dir().join("vec-768-layer-12.onnx")
}

pub fn check_base_models() -> BaseModelsStatus {
    let path = contentvec_path();
    let meta = fs::metadata(&path).ok();
    let size_bytes = meta.map(|m| m.len()).unwrap_or(0);
    let ready = size_bytes > 50 * 1024 * 1024;
    let (rmvpe_ok, rmvpe_mb) = is_rmvpe_ready();
    let (fcpe_ok, fcpe_mb) = is_fcpe_ready();

    BaseModelsStatus {
        contentvec_ready: ready,
        contentvec_path: path.to_string_lossy().to_string(),
        contentvec_size_mb: (size_bytes as f32 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
        rmvpe_ready: rmvpe_ok,
        rmvpe_path: rmvpe_path().to_string_lossy().to_string(),
        rmvpe_size_mb: rmvpe_mb,
        fcpe_ready: fcpe_ok,
        fcpe_path: fcpe_path().to_string_lossy().to_string(),
        fcpe_size_mb: fcpe_mb,
    }
}

pub fn download_contentvec(app: &AppHandle) -> Result<BaseModelsStatus, String> {
    let target = contentvec_path();
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp_path = target.with_extension("onnx.part");

    let mut last_err = String::new();
    for url in CONTENTVEC_URLS {
        match ureq::get(url).call() {
            Ok(resp) => {
                let total_bytes: u64 = resp
                    .header("Content-Length")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(378_000_000);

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
                                model_name: "ContentVec 768".to_string(),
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
                return Ok(check_base_models());
            }
            Err(e) => {
                last_err = format!("{url}: {e}");
            }
        }
    }

    Err(format!("Failed to download ContentVec model: {last_err}"))
}

pub fn build_cpu_session(model_path: &Path) -> Result<Session, String> {
    let env = get_ort_env()?;
    (|| -> ort::Result<Session> {
        let mut builder = Session::builder(env)?;
        builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
        builder = builder.with_intra_threads(4)?;
        builder.commit_from_file(model_path)
    })()
    .map_err(|e| format!("Failed to load ONNX model {}: {e}", model_path.display()))
}

fn try_build_gpu_ep(
    model_path: &Path,
    ep_id: &str,
    gpu_device_id: Option<i32>,
    dim_overrides: &[(&str, i64)],
) -> Result<Option<(Session, String)>, String> {
    let env = get_ort_env()?;
    let tag_suffix = gpu_device_id.map(|id| format!(":#{id}")).unwrap_or_default();

    match ep_id {
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let res = (|| -> ort::Result<Session> {
                    let mut builder = Session::builder(env)?;
                    for &(dim_name, dim_val) in dim_overrides {
                        builder = builder.with_dimension_override(dim_name, dim_val)?;
                    }
                    builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                    let mut cuda = ort::ep::CUDA::default();
                    if let Some(id) = gpu_device_id {
                        cuda = cuda.with_device_id(id);
                    }
                    builder =
                        builder.with_execution_providers([cuda.build().error_on_failure()])?;
                    builder.commit_from_file(model_path)
                })();
                match res {
                    Ok(s) => return Ok(Some((s, format!("cuda{tag_suffix}")))),
                    Err(e) => eprintln!("CUDA EP init failed for {}: {e}", model_path.display()),
                }
            }
            Ok(None)
        }
        "rocm" | "migraphx" => {
            #[cfg(feature = "migraphx")]
            {
                let res = (|| -> ort::Result<Session> {
                    let mut builder = Session::builder(env)?;
                    for &(dim_name, dim_val) in dim_overrides {
                        builder = builder.with_dimension_override(dim_name, dim_val)?;
                    }
                    builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                    let mut mgx = ort::ep::MIGraphX::default();
                    if let Some(id) = gpu_device_id {
                        mgx = mgx.with_device_id(id);
                    }
                    builder =
                        builder.with_execution_providers([mgx.build().error_on_failure()])?;
                    builder.commit_from_file(model_path)
                })();
                match res {
                    Ok(s) => return Ok(Some((s, format!("rocm-migraphx{tag_suffix}")))),
                    Err(e) => {
                        eprintln!("MIGraphX EP init failed for {}: {e}", model_path.display())
                    }
                }
            }
            #[cfg(feature = "rocm")]
            {
                let res = (|| -> ort::Result<Session> {
                    let mut builder = Session::builder(env)?;
                    for &(dim_name, dim_val) in dim_overrides {
                        builder = builder.with_dimension_override(dim_name, dim_val)?;
                    }
                    builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                    let mut rocm = ort::ep::ROCm::default();
                    if let Some(id) = gpu_device_id {
                        rocm = rocm.with_device_id(id);
                    }
                    builder =
                        builder.with_execution_providers([rocm.build().error_on_failure()])?;
                    builder.commit_from_file(model_path)
                })();
                match res {
                    Ok(s) => return Ok(Some((s, format!("rocm{tag_suffix}")))),
                    Err(e) => eprintln!("ROCm EP init failed for {}: {e}", model_path.display()),
                }
            }
            Ok(None)
        }
        "directml" => {
            #[cfg(target_os = "windows")]
            {
                let res = (|| -> ort::Result<Session> {
                    let mut builder = Session::builder(env)?;
                    for &(dim_name, dim_val) in dim_overrides {
                        builder = builder.with_dimension_override(dim_name, dim_val)?;
                    }
                    builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                    builder = builder.with_memory_pattern(false)?;
                    builder = builder.with_parallel_execution(false)?;

                    let dml_ep = if let Some(dev_id) = gpu_device_id {
                        ort::ep::DirectML::default()
                            .with_device_id(dev_id)
                            .build()
                            .error_on_failure()
                    } else {
                        ort::ep::DirectML::default()
                            .with_performance_preference(
                                ort::ep::directml::PerformancePreference::HighPerformance,
                            )
                            .build()
                            .error_on_failure()
                    };

                    builder = builder.with_execution_providers([dml_ep])?;
                    builder.commit_from_file(model_path)
                })();
                match res {
                    Ok(s) => return Ok(Some((s, format!("directml{tag_suffix}")))),
                    Err(e) => {
                        eprintln!("DirectML EP init failed for {}: {e}", model_path.display())
                    }
                }
            }
            Ok(None)
        }
        "openvino" => {
            #[cfg(feature = "openvino")]
            {
                let res = (|| -> ort::Result<Session> {
                    let mut builder = Session::builder(env)?;
                    for &(dim_name, dim_val) in dim_overrides {
                        builder = builder.with_dimension_override(dim_name, dim_val)?;
                    }
                    builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                    let dev_type = match gpu_device_id {
                        Some(id) => format!("GPU.{id}"),
                        None => "GPU".to_string(),
                    };
                    let ov = ort::ep::OpenVINO::default()
                        .with_device_type(dev_type)
                        .build()
                        .error_on_failure();
                    builder = builder.with_execution_providers([ov])?;
                    builder.commit_from_file(model_path)
                })();
                match res {
                    Ok(s) => return Ok(Some((s, format!("openvino{tag_suffix}")))),
                    Err(e) => {
                        eprintln!("OpenVINO EP init failed for {}: {e}", model_path.display())
                    }
                }
            }
            Ok(None)
        }
        "webgpu" => {
            #[cfg(feature = "webgpu")]
            {
                let res = (|| -> ort::Result<Session> {
                    let mut builder = Session::builder(env)?;
                    for &(dim_name, dim_val) in dim_overrides {
                        builder = builder.with_dimension_override(dim_name, dim_val)?;
                    }
                    builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                    let wgpu = ort::ep::WebGPU::default().build().error_on_failure();
                    builder = builder.with_execution_providers([wgpu])?;
                    builder.commit_from_file(model_path)
                })();
                match res {
                    Ok(s) => return Ok(Some((s, format!("webgpu{tag_suffix}")))),
                    Err(e) => eprintln!("WebGPU EP init failed for {}: {e}", model_path.display()),
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

pub fn build_session_with_fallback(
    model_path: &Path,
    preferred_backend: &str,
    gpu_device_id: Option<i32>,
    dim_overrides: &[(&str, i64)],
) -> Result<(Session, String), String> {
    if preferred_backend == "cpu" {
        let s = build_cpu_session(model_path)?;
        return Ok((s, "cpu".to_string()));
    }

    // Build ordered candidate chain: requested backend first, then all other available GPU EPs
    let default_order = ["cuda", "migraphx", "rocm", "directml", "openvino", "webgpu"];
    let mut chain: Vec<&str> = Vec::with_capacity(4);
    if preferred_backend != "auto" {
        chain.push(preferred_backend);
    }
    for &cand in &default_order {
        if !chain.contains(&cand) {
            chain.push(cand);
        }
    }

    for ep_id in chain {
        let _ = (gpu_device_id, dim_overrides);
        if let Some(hit) = try_build_gpu_ep(model_path, ep_id, gpu_device_id, dim_overrides)? {
            return Ok(hit);
        }
    }

    let cpu_session = build_cpu_session(model_path)?;
    Ok((cpu_session, "cpu (fallback)".to_string()))
}

/// Anti-aliased 4-point Catmull-Rom cubic Hermite resampler for crisp real-time voice chunks.
/// Applies a 2nd-order Butterworth low-pass anti-aliasing filter prior to downsampling
/// so high-frequency sibilants never alias into ContentVec / F0.
pub fn resample_linear(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr {
        return input.to_vec();
    }

    let filtered_storage: Vec<f32>;
    let src: &[f32] = if dst_sr < src_sr && input.len() > 4 {
        // Butterworth 2nd-order low-pass at 0.45 * dst_sr (e.g. 7200 Hz when downsampling to 16 kHz)
        let cutoff = (dst_sr as f32) * 0.45;
        let w0 = 2.0 * std::f32::consts::PI * cutoff / (src_sr as f32);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / std::f32::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w0) * 0.5) / a0;
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        let mut tmp = Vec::with_capacity(input.len());
        let (mut z1, mut z2) = (0.0_f32, 0.0_f32);
        for &x in input {
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            tmp.push(y);
        }
        filtered_storage = tmp;
        &filtered_storage
    } else {
        input
    };

    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((src.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = (src.len() - 1) as isize;

    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as isize;
        let t = (pos - idx as f64) as f32;

        let p0 = src[(idx - 1).clamp(0, last) as usize];
        let p1 = src[idx.clamp(0, last) as usize];
        let p2 = src[(idx + 1).clamp(0, last) as usize];
        let p3 = src[(idx + 2).clamp(0, last) as usize];

        // Catmull-Rom cubic Hermite spline
        let c0 = p1;
        let c1 = 0.5 * (p2 - p0);
        let c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
        let sample = ((c3 * t + c2) * t + c1) * t + c0;
        out.push(sample);
    }
    out
}

/// Fast YIN F0 pitch estimator at 16 kHz, hop = 160 samples (100 Hz frame rate).
pub fn extract_f0_yin_16k(
    audio_16k: &[f32],
    target_frames: usize,
    pitch_shift: i32,
) -> (Vec<i64>, Vec<f32>) {
    const SR: f32 = 16000.0;
    const HOP: usize = 160;
    const WIN: usize = 640; // 40 ms window
    const TAU_MIN: usize = 15; // ~1066 Hz
    const TAU_MAX: usize = 320; // ~50 Hz
    const THRESHOLD: f32 = 0.16;

    let pad = WIN / 2;
    let mut padded = Vec::with_capacity(audio_16k.len() + WIN);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(audio_16k);
    padded.resize(padded.len() + pad, 0.0);

    let mut f0_hz = vec![0.0_f32; target_frames];
    let mut diff = vec![0.0_f32; TAU_MAX + 1];
    let mut cmnd = vec![0.0_f32; TAU_MAX + 1];
    let shift_mult = 2.0_f32.powf(pitch_shift as f32 / 12.0);

    for frame in 0..target_frames {
        let start = frame * HOP;
        if start + WIN > padded.len() {
            if frame > 0 {
                f0_hz[frame] = f0_hz[frame - 1];
            }
            continue;
        }
        let slice = &padded[start..start + WIN];

        let energy: f32 = slice.iter().map(|s| s * s).sum::<f32>() / (WIN as f32);
        if energy < 1e-6 {
            continue;
        }

        let half = WIN - TAU_MAX;
        for tau in 1..=TAU_MAX {
            let mut sum = 0.0_f32;
            for j in 0..half {
                let d = slice[j] - slice[j + tau];
                sum += d * d;
            }
            diff[tau] = sum;
        }

        cmnd[0] = 1.0;
        let mut running_sum = 0.0_f32;
        for tau in 1..=TAU_MAX {
            running_sum += diff[tau];
            cmnd[tau] = if running_sum > 1e-9 {
                diff[tau] * (tau as f32) / running_sum
            } else {
                1.0
            };
        }

        let mut tau_est = 0usize;
        let mut tau = TAU_MIN;
        while tau < TAU_MAX {
            if cmnd[tau] < THRESHOLD {
                while tau + 1 < TAU_MAX && cmnd[tau + 1] < cmnd[tau] {
                    tau += 1;
                }
                tau_est = tau;
                break;
            }
            tau += 1;
        }

        if tau_est > 0 {
            let better_tau = if tau_est > 1 && tau_est + 1 < TAU_MAX {
                let s0 = cmnd[tau_est - 1];
                let s1 = cmnd[tau_est];
                let s2 = cmnd[tau_est + 1];
                let denom = 2.0 * (2.0 * s1 - s2 - s0);
                if denom.abs() > 1e-6 {
                    tau_est as f32 + (s2 - s0) / denom
                } else {
                    tau_est as f32
                }
            } else {
                tau_est as f32
            };
            let freq = (SR / better_tau) * shift_mult;
            if (50.0..=1100.0).contains(&freq) {
                f0_hz[frame] = freq;
            }
        }
    }

    let raw_f0 = f0_hz.clone();
    for i in 1..target_frames.saturating_sub(1) {
        let (a, b, c) = (raw_f0[i - 1], raw_f0[i], raw_f0[i + 1]);
        if a > 0.0 && b > 0.0 && c > 0.0 {
            let mut triple = [a, b, c];
            triple.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            f0_hz[i] = triple[1];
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

    (pitch_coarse, f0_hz)
}

#[derive(Debug, Clone)]
struct SynthSignature {
    feats_name: String,
    feats_fp16: bool,
    feat_dim: usize,
    plen_name: String,
    sid_name: String,
    pitch_name: Option<String>,
    pitchf_name: Option<String>,
    pitchf_fp16: bool,
    rnd_name: Option<String>,
    rnd_fp16: bool,
}

impl SynthSignature {
    fn inspect(session: &Session) -> Result<Self, String> {
        let inputs = session.inputs();

        let find_in =
            |candidates: &[&str]| -> Option<(String, Option<TensorElementType>, Vec<i64>)> {
                for &cand in candidates {
                    if let Some(inp) = inputs.iter().find(|i| i.name() == cand) {
                        let elem = inp.dtype().tensor_type();
                        let shape = inp
                            .dtype()
                            .tensor_shape()
                            .map(|s| s.iter().copied().collect())
                            .unwrap_or_default();
                        return Some((inp.name().to_string(), elem, shape));
                    }
                }
                None
            };

        let (feats_name, feats_ty, feats_shape) = find_in(&["feats", "phone"])
            .or_else(|| {
                inputs.first().map(|inp| {
                    (
                        inp.name().to_string(),
                        inp.dtype().tensor_type(),
                        inp.dtype()
                            .tensor_shape()
                            .map(|s| s.iter().copied().collect())
                            .unwrap_or_default(),
                    )
                })
            })
            .ok_or_else(|| "RVC ONNX model has no inputs".to_string())?;

        let feat_dim = feats_shape
            .last()
            .copied()
            .filter(|&d| d == 256 || d == 768)
            .unwrap_or(768) as usize;

        let (plen_name, _, _) = find_in(&["p_len", "phone_lengths"])
            .ok_or_else(|| "RVC ONNX missing p_len / phone_lengths input".to_string())?;

        let (sid_name, _, _) = find_in(&["sid", "ds"])
            .ok_or_else(|| "RVC ONNX missing sid / ds speaker input".to_string())?;

        let pitch_name = find_in(&["pitch"]).map(|x| x.0);
        let pitchf_info = find_in(&["pitchf", "nsf"]);
        let rnd_info = find_in(&["rnd"]);

        Ok(Self {
            feats_name,
            feats_fp16: feats_ty == Some(TensorElementType::Float16),
            feat_dim,
            plen_name,
            sid_name,
            pitch_name,
            pitchf_name: pitchf_info.as_ref().map(|x| x.0.clone()),
            pitchf_fp16: pitchf_info.and_then(|x| x.1) == Some(TensorElementType::Float16),
            rnd_name: rnd_info.as_ref().map(|x| x.0.clone()),
            rnd_fp16: rnd_info.and_then(|x| x.1) == Some(TensorElementType::Float16),
        })
    }
}

fn make_f32_or_f16_3d(
    shape: (usize, usize, usize),
    data: Vec<f32>,
    as_fp16: bool,
) -> Result<DynValue, String> {
    if as_fp16 {
        let half_vec: Vec<f16> = data.into_iter().map(f16::from_f32).collect();
        let arr = Array3::from_shape_vec(shape, half_vec).map_err(|e| e.to_string())?;
        Ok(Tensor::from_array(arr).map_err(|e| e.to_string())?.into_dyn())
    } else {
        let arr = Array3::from_shape_vec(shape, data).map_err(|e| e.to_string())?;
        Ok(Tensor::from_array(arr).map_err(|e| e.to_string())?.into_dyn())
    }
}

fn make_f32_or_f16_2d(
    shape: (usize, usize),
    data: Vec<f32>,
    as_fp16: bool,
) -> Result<DynValue, String> {
    if as_fp16 {
        let half_vec: Vec<f16> = data.into_iter().map(f16::from_f32).collect();
        let arr = Array2::from_shape_vec(shape, half_vec).map_err(|e| e.to_string())?;
        Ok(Tensor::from_array(arr).map_err(|e| e.to_string())?.into_dyn())
    } else {
        let arr = Array2::from_shape_vec(shape, data).map_err(|e| e.to_string())?;
        Ok(Tensor::from_array(arr).map_err(|e| e.to_string())?.into_dyn())
    }
}

enum PitchPredictor {
    Rmvpe(RmvpeExtractor),
    Fcpe(FcpeExtractor),
    Yin,
}

pub struct RvcPipeline {
    contentvec: Session,
    synthesizer: Session,
    pitch_predictor: PitchPredictor,
    faiss_index: Option<FaissIndex>,
    cv_path: PathBuf,
    synth_path: PathBuf,
    contentvec_input_name: String,
    contentvec_expects_3d: bool,
    sig: SynthSignature,
    pub model_sr: u32,
    pub active_backend: String,
    pub active_f0: String,
    pub has_index: bool,
    sola_buffer: Vec<f32>,
    rng_state: u64,
}

impl RvcPipeline {
    pub fn load(
        model_onnx_path: &Path,
        index_path: Option<&Path>,
        fallback_sr: u32,
        preferred_backend: &str,
        gpu_device_id: Option<i32>,
        f0_method: &str,
        window_16k_samples: usize,
    ) -> Result<Self, String> {
        let cv_path = contentvec_path();
        if !cv_path.exists() {
            return Err("CONTENTVEC_MISSING: Download ContentVec 768 first.".to_string());
        }
        if !model_onnx_path.exists() {
            return Err("PROFILE_MODEL_MISSING: Selected profile has no model.onnx.".to_string());
        }

        let padded_16k_len = (window_16k_samples + 80) as i64;
        let t_50hz_est = ((padded_16k_len - 80) / 320).max(1);
        let t_100hz_est = t_50hz_est * 2;

        let cv_overrides = [("sample_length", padded_16k_len)];
        let synth_overrides = [
            ("feats_dynamic_axes_1", t_100hz_est),
            ("pitch_dynamic_axes_1", t_100hz_est),
            ("pitchf_dynamic_axes_1", t_100hz_est),
            ("phone_dynamic_axes_1", t_100hz_est),
            ("rnd_dynamic_axes_2", t_100hz_est),
        ];

        let (contentvec, cv_backend) = build_session_with_fallback(
            &cv_path,
            preferred_backend,
            gpu_device_id,
            &cv_overrides,
        )?;
        let (synthesizer, synth_backend) = build_session_with_fallback(
            model_onnx_path,
            preferred_backend,
            gpu_device_id,
            &synth_overrides,
        )?;

        let contentvec_input_name = contentvec
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "source".to_string());

        let contentvec_expects_3d = contentvec
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_shape())
            .map(|s| s.len() == 3)
            .unwrap_or(true);

        let sig = SynthSignature::inspect(&synthesizer)?;

        // Optional RMVPE or FCPE ONNX pitch extractor (gracefully falls back to fast YIN if not downloaded)
        let (pitch_predictor, active_f0) = if f0_method == "rmvpe" && is_rmvpe_ready().0 {
            match RmvpeExtractor::load(preferred_backend, gpu_device_id, window_16k_samples) {
                Ok(ext) => (PitchPredictor::Rmvpe(ext), "rmvpe".to_string()),
                Err(e) => {
                    eprintln!("RMVPE load failed ({e}), falling back to YIN F0.");
                    (PitchPredictor::Yin, "yin".to_string())
                }
            }
        } else if f0_method == "fcpe" && is_fcpe_ready().0 {
            match FcpeExtractor::load(preferred_backend, gpu_device_id, window_16k_samples) {
                Ok(ext) => (PitchPredictor::Fcpe(ext), "fcpe".to_string()),
                Err(e) => {
                    eprintln!("FCPE load failed ({e}), falling back to YIN F0.");
                    (PitchPredictor::Yin, "yin".to_string())
                }
            }
        } else {
            (PitchPredictor::Yin, "yin".to_string())
        };

        // Optional FAISS .index loader
        let faiss_index = index_path.and_then(|p| {
            if p.exists() {
                match FaissIndex::load(p) {
                    Ok(idx) if idx.dim == sig.feat_dim => Some(idx),
                    Ok(idx) => {
                        eprintln!(
                            "Skipping .index (dim {} != model dim {})",
                            idx.dim, sig.feat_dim
                        );
                        None
                    }
                    Err(e) => {
                        eprintln!("Failed to parse .index ({e}); running without index.");
                        None
                    }
                }
            } else {
                None
            }
        });
        let has_index = faiss_index.is_some();

        let active_backend = if synth_backend == cv_backend {
            synth_backend
        } else {
            format!("{synth_backend}/{cv_backend}")
        };

        let mut pipe = Self {
            contentvec,
            synthesizer,
            pitch_predictor,
            faiss_index,
            cv_path,
            synth_path: model_onnx_path.to_path_buf(),
            contentvec_input_name,
            contentvec_expects_3d,
            sig,
            model_sr: fallback_sr,
            active_backend,
            active_f0,
            has_index,
            sola_buffer: Vec::new(),
            rng_state: 0x9E3779B97F4A7C15,
        };

        let warmup_16k: Vec<f32> = (0..window_16k_samples)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / 16000.0).sin() * 0.25)
            .collect();

        match pipe.infer_raw_16k(&warmup_16k, 0, 0.0) {
            Ok((raw_out, t_100hz)) => {
                pipe.apply_detected_sr(raw_out.len(), t_100hz);
            }
            Err(gpu_err) if !pipe.active_backend.starts_with("cpu") => {
                eprintln!(
                    "GPU runtime warmup failed ({gpu_err}), falling back cleanly to CPU..."
                );
                pipe.contentvec = build_cpu_session(&pipe.cv_path)?;
                pipe.synthesizer = build_cpu_session(&pipe.synth_path)?;
                pipe.active_backend = "cpu (fallback)".to_string();
                let (raw_out, t_100hz) = pipe.infer_raw_16k(&warmup_16k, 0, 0.0)?;
                pipe.apply_detected_sr(raw_out.len(), t_100hz);
            }
            Err(e) => return Err(e),
        }

        Ok(pipe)
    }

    fn apply_detected_sr(&mut self, out_samples: usize, t_100hz: usize) {
        if t_100hz > 0 && out_samples > 0 {
            let hop = (out_samples as f64 / t_100hz as f64).round() as u32;
            let detected = hop * 100;
            let candidates = [32000_u32, 40000, 48000];
            if let Some(&best) = candidates
                .iter()
                .min_by_key(|&&sr| (sr as i32 - detected as i32).abs())
            {
                if (best as i32 - detected as i32).abs() <= 2000 {
                    self.model_sr = best;
                }
            }
        }
    }

    fn next_normal(&mut self) -> f32 {
        let mut next_u = || {
            self.rng_state ^= self.rng_state >> 12;
            self.rng_state ^= self.rng_state << 25;
            self.rng_state ^= self.rng_state >> 27;
            let v = self.rng_state.wrapping_mul(0x2545F4914F6CDD1D);
            ((v >> 11) as f32 / (1u64 << 53) as f32).clamp(1e-6, 1.0 - 1e-6)
        };
        let u1 = next_u();
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * 0.6666
    }

    fn infer_raw_16k(
        &mut self,
        audio_16k: &[f32],
        pitch_shift: i32,
        index_rate: f32,
    ) -> Result<(Vec<f32>, usize), String> {
        let mut padded_16k = Vec::with_capacity(audio_16k.len() + 80);
        padded_16k.resize(40, 0.0);
        padded_16k.extend_from_slice(audio_16k);
        padded_16k.resize(padded_16k.len() + 40, 0.0);
        let n_16k = padded_16k.len();

        let cv_input_value: DynValue = if self.contentvec_expects_3d {
            let arr =
                Array3::from_shape_vec((1, 1, n_16k), padded_16k).map_err(|e| e.to_string())?;
            Tensor::from_array(arr).map_err(|e| e.to_string())?.into_dyn()
        } else {
            let arr = Array2::from_shape_vec((1, n_16k), padded_16k).map_err(|e| e.to_string())?;
            Tensor::from_array(arr).map_err(|e| e.to_string())?.into_dyn()
        };

        let cv_outputs = self
            .contentvec
            .run(ort::inputs![self.contentvec_input_name.as_str() => cv_input_value])
            .map_err(|e| format!("ContentVec failed: {e}"))?;

        let (feat_shape, feat_data) = cv_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ContentVec output extract failed: {e}"))?;

        let dims: Vec<usize> = feat_shape.iter().map(|&d| d as usize).collect();
        if dims.len() != 3 {
            return Err(format!("Unexpected ContentVec output shape: {dims:?}"));
        }
        let t_50hz = dims[0].max(dims[1]);
        let cv_dim = dims[2];
        let use_dim = self.sig.feat_dim.min(cv_dim);
        let t_100hz = t_50hz * 2;

        // Copy 50 Hz features [t_50hz * use_dim]
        let mut feats_50hz = Vec::with_capacity(t_50hz * use_dim);
        for t in 0..t_50hz {
            feats_50hz.extend_from_slice(&feat_data[t * cv_dim..t * cv_dim + use_dim]);
        }
        drop(cv_outputs);

        // Optional FAISS .index retrieval blending on 50 Hz frames (2x faster & matches official RVC!)
        if index_rate > 0.001 {
            if let Some(ref index) = self.faiss_index {
                index.blend_features(&mut feats_50hz, index_rate);
            }
        }

        // Upsample features 2x along time axis: 50 Hz -> 100 Hz
        let mut phone_vec = Vec::with_capacity(t_100hz * use_dim);
        for frame_slice in feats_50hz.chunks_exact(use_dim) {
            phone_vec.extend_from_slice(frame_slice);
            phone_vec.extend_from_slice(frame_slice);
        }

        // Extract F0 via RMVPE ONNX, FCPE ONNX, or fast CPU YIN
        let (pitch_coarse, pitch_f0) = match self.pitch_predictor {
            PitchPredictor::Rmvpe(ref mut rmvpe) => rmvpe
                .extract_f0(audio_16k, t_100hz, pitch_shift)
                .unwrap_or_else(|_| extract_f0_yin_16k(audio_16k, t_100hz, pitch_shift)),
            PitchPredictor::Fcpe(ref mut fcpe) => fcpe
                .extract_f0(audio_16k, t_100hz, pitch_shift)
                .unwrap_or_else(|_| extract_f0_yin_16k(audio_16k, t_100hz, pitch_shift)),
            PitchPredictor::Yin => extract_f0_yin_16k(audio_16k, t_100hz, pitch_shift),
        };

        let rnd_val_opt = if self.sig.rnd_name.is_some() {
            let mut rnd_vec = Vec::with_capacity(192 * t_100hz);
            for _ in 0..(192 * t_100hz) {
                rnd_vec.push(self.next_normal());
            }
            Some(make_f32_or_f16_3d(
                (1, 192, t_100hz),
                rnd_vec,
                self.sig.rnd_fp16,
            )?)
        } else {
            None
        };

        let mut run_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(6);

        let feats_val = make_f32_or_f16_3d((1, t_100hz, use_dim), phone_vec, self.sig.feats_fp16)?;
        run_inputs.push((
            Cow::Borrowed(self.sig.feats_name.as_str()),
            SessionInputValue::from(feats_val),
        ));

        let plen_t = Tensor::from_array(Array1::from_vec(vec![t_100hz as i64]))
            .map_err(|e| e.to_string())?
            .into_dyn();
        run_inputs.push((
            Cow::Borrowed(self.sig.plen_name.as_str()),
            SessionInputValue::from(plen_t),
        ));

        if let Some(ref p_name) = self.sig.pitch_name {
            let pitch_t = Tensor::from_array(
                Array2::from_shape_vec((1, t_100hz), pitch_coarse).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?
            .into_dyn();
            run_inputs.push((Cow::Borrowed(p_name.as_str()), SessionInputValue::from(pitch_t)));
        }

        if let Some(ref pf_name) = self.sig.pitchf_name {
            let pitchf_val = make_f32_or_f16_2d((1, t_100hz), pitch_f0, self.sig.pitchf_fp16)?;
            run_inputs.push((
                Cow::Borrowed(pf_name.as_str()),
                SessionInputValue::from(pitchf_val),
            ));
        }

        let sid_t = Tensor::from_array(Array1::from_vec(vec![0_i64]))
            .map_err(|e| e.to_string())?
            .into_dyn();
        run_inputs.push((
            Cow::Borrowed(self.sig.sid_name.as_str()),
            SessionInputValue::from(sid_t),
        ));

        if let (Some(ref rnd_name), Some(rnd_val)) = (&self.sig.rnd_name, rnd_val_opt) {
            run_inputs.push((
                Cow::Borrowed(rnd_name.as_str()),
                SessionInputValue::from(rnd_val),
            ));
        }

        let synth_outputs = self
            .synthesizer
            .run(run_inputs)
            .map_err(|e| format!("RVC Synthesizer failed: {e}"))?;

        let mut audio_vec: Vec<f32> =
            if let Ok((_, slice_f32)) = synth_outputs[0].try_extract_tensor::<f32>() {
                slice_f32.to_vec()
            } else if let Ok((_, slice_f16)) = synth_outputs[0].try_extract_tensor::<f16>() {
                slice_f16.iter().map(|h| h.to_f32()).collect()
            } else {
                return Err("Unsupported RVC ONNX output tensor element type".to_string());
            };

        let peak = audio_vec.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        if peak > 10.0 {
            for s in &mut audio_vec {
                *s /= 32768.0;
            }
        }

        Ok((audio_vec, t_100hz))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_window(
        &mut self,
        rolling_in: &[f32],
        in_sr: u32,
        out_sr: u32,
        chunk_samples_in: usize,
        right_ctx_in: usize,
        pitch_shift: i32,
        index_rate: f32,
        sola_crossfade_ms: u32,
    ) -> Result<Vec<f32>, String> {
        let audio_16k = resample_linear(rolling_in, in_sr, 16000);
        let (audio_model_sr, _) = self.infer_raw_16k(&audio_16k, pitch_shift, index_rate)?;
        let audio_out = resample_linear(&audio_model_sr, self.model_sr, out_sr);

        let scale = out_sr as f64 / in_sr as f64;
        let chunk_out = (chunk_samples_in as f64 * scale).round().max(1.0) as usize;
        let right_out = (right_ctx_in as f64 * scale).round() as usize;

        let xfade_ms = sola_crossfade_ms.clamp(8, 40) as usize;
        let crossfade_len = ((out_sr as usize * xfade_ms) / 1000)
            .min(chunk_out / 2)
            .min(right_out.saturating_sub(32).max(32))
            .max(32);
        let search_len = ((out_sr as usize * 10) / 1000)
            .min(right_out.saturating_sub(crossfade_len))
            .max(1);
        let half_search = search_len / 2;

        // Anchor extraction right after `left_ctx` (`audio_out.len() - (chunk_out + right_out)`),
        // centered by `half_search` so SOLA phase search is symmetric (+/- 5 ms) and independent
        // of live `sola_crossfade_ms` changes, while preserving Conv1d right-context margin.
        let nominal_start = audio_out.len().saturating_sub(chunk_out + right_out);
        let region_start = nominal_start.saturating_sub(half_search);
        let region = &audio_out[region_start..];

        if region.len() < chunk_out {
            let mut padded = region.to_vec();
            padded.resize(chunk_out, 0.0);
            self.sola_buffer.clear();
            return Ok(padded);
        }

        let max_search = search_len
            .min(region.len().saturating_sub(chunk_out + crossfade_len) + 1)
            .max(1);
        let mut best_offset = half_search.min(max_search - 1);
        let match_len = self.sola_buffer.len().min(crossfade_len);

        if match_len >= 16 && region.len() >= max_search + match_len {
            let mut best_corr = f32::NEG_INFINITY;
            let mut ref_energy = 0.0_f32;
            for &s in &self.sola_buffer[..match_len] {
                ref_energy += s * s;
            }
            if ref_energy > 1e-8 {
                for off in 0..max_search {
                    let cand = &region[off..off + match_len];
                    let mut dot = 0.0_f32;
                    let mut cand_energy = 0.0_f32;
                    for i in 0..match_len {
                        dot += self.sola_buffer[i] * cand[i];
                        cand_energy += cand[i] * cand[i];
                    }
                    let denom = (ref_energy * cand_energy).sqrt().max(1e-8);
                    let corr = dot / denom;
                    if corr > best_corr {
                        best_corr = corr;
                        best_offset = off;
                    }
                }
            }
        }

        let aligned = &region[best_offset..];
        let mut output = vec![0.0_f32; chunk_out];
        let copy_n = chunk_out.min(aligned.len());
        output[..copy_n].copy_from_slice(&aligned[..copy_n]);

        let fade_n = self.sola_buffer.len().min(crossfade_len).min(output.len());
        if fade_n > 0 {
            for i in 0..fade_n {
                // Smooth raised-cosine crossfade eliminates boundary volume dips
                let phase = std::f32::consts::PI * (i as f32) / (fade_n as f32);
                let w = 0.5 * (1.0 - phase.cos());
                output[i] = self.sola_buffer[i] * (1.0 - w) + output[i] * w;
            }
        }

        if aligned.len() >= chunk_out + crossfade_len {
            self.sola_buffer = aligned[chunk_out..chunk_out + crossfade_len].to_vec();
        } else {
            self.sola_buffer.clear();
        }

        Ok(output)
    }

    pub fn reset_sola(&mut self) {
        self.sola_buffer.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn smoke_test_real_profile_with_index_if_present() {
        let cv = contentvec_path();
        if !cv.exists() {
            return;
        }
        let profiles_dir = app_data_root().join("profiles");
        let Ok(entries) = fs::read_dir(&profiles_dir) else {
            return;
        };
        for entry in entries.flatten() {
            let model_onnx = entry.path().join("model.onnx");
            let model_index = entry.path().join("model.index");
            if model_onnx.exists() {
                let in_sr: u32 = 48000;
                let out_sr: u32 = 48000;
                let chunk_in: usize = ((in_sr * 192) / 1000) as usize;
                let right_in: usize = ((in_sr * 48) / 1000) as usize;
                let total_in: usize = ((in_sr * 341) / 1000) as usize + chunk_in + right_in;
                let win_16k: usize =
                    ((total_in as f64) * 16000.0 / (in_sr as f64)).round() as usize;

                let idx_opt = if model_index.exists() {
                    Some(model_index.as_path())
                } else {
                    None
                };

                let t_load = Instant::now();
                let mut pipe =
                    RvcPipeline::load(&model_onnx, idx_opt, 48000, "auto", None, "rmvpe", win_16k)
                        .expect("RvcPipeline::load failed!");
                println!(
                    "Loaded OK in {:.1} ms | backend={} | f0={} | has_index={} | sr={} Hz",
                    t_load.elapsed().as_secs_f32() * 1000.0,
                    pipe.active_backend,
                    pipe.active_f0,
                    pipe.has_index,
                    pipe.model_sr
                );

                let rolling: Vec<f32> = (0..total_in)
                    .map(|i| {
                        let t = i as f32 / in_sr as f32;
                        (2.0 * std::f32::consts::PI * 180.0 * t).sin() * 0.3
                            + (2.0 * std::f32::consts::PI * 360.0 * t).sin() * 0.15
                    })
                    .collect();

                for iter in 1..=3 {
                    let t_inf = Instant::now();
                    let out = pipe
                        .process_window(&rolling, in_sr, out_sr, chunk_in, right_in, 12, 0.35, 16)
                        .expect("process_window with .index failed!");
                    let inf_ms = t_inf.elapsed().as_secs_f32() * 1000.0;
                    let rms = (out.iter().map(|s| s * s).sum::<f32>() / out.len() as f32).sqrt();
                    println!(
                        "Iter #{iter} (with .index=0.35): {:.1} ms for 192 ms chunk | rms={:.4}",
                        inf_ms, rms
                    );
                    assert_eq!(out.len(), chunk_in);
                    assert!(rms > 0.001);
                }
            }
        }
    }
}
