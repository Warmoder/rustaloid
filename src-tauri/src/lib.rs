mod audio;
mod backends;
mod config;
mod converter;
mod faiss_index;
mod fcpe;
mod profiles;
mod recorder;
mod rmvpe;
mod rvc;

use audio::{AudioDevicesList, AudioEngine, AudioParams, StartEngineConfig};
use backends::{BackendBenchmarkResult, SystemBackendReport};
use config::AppConfig;
use profiles::VoiceProfile;
use rvc::BaseModelsStatus;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use tauri::{AppHandle, State};

pub struct AppState {
    pub config: Mutex<AppConfig>,
    pub audio: Mutex<AudioEngine>,
}

#[tauri::command]
fn get_config(state: State<AppState>) -> Result<AppConfig, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    Ok(cfg.clone())
}

#[tauri::command]
fn save_app_config(state: State<AppState>, new_config: AppConfig) -> Result<AppConfig, String> {
    config::save_config(&new_config)?;
    {
        let engine = state.audio.lock().map_err(|e| e.to_string())?;
        let current_pitch = engine.shared.pitch.load(std::sync::atomic::Ordering::Relaxed);
        let current_ir = f32::from_bits(
            engine
                .shared
                .index_rate
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        let current_muted = engine.shared.muted.load(std::sync::atomic::Ordering::Relaxed);
        engine.update_params(&AudioParams {
            input_gain: new_config.input_gain,
            output_gain: new_config.output_gain,
            monitor_gain: new_config.monitor_gain,
            monitor_enabled: new_config.monitor_enabled,
            noise_gate_db: new_config.noise_gate_db,
            denoise_enabled: new_config.denoise_enabled,
            denoise_strength: new_config.denoise_strength,
            highpass_enabled: new_config.highpass_enabled,
            limiter_enabled: new_config.limiter_enabled,
            sola_crossfade_ms: new_config.sola_crossfade_ms,
            passthrough: new_config.passthrough,
            muted: current_muted,
            pitch: current_pitch,
            index_rate: current_ir,
        });
    }
    let mut cfg = state.config.lock().map_err(|e| e.to_string())?;
    *cfg = new_config.clone();
    Ok(new_config)
}

#[tauri::command]
fn list_audio_devices() -> Result<AudioDevicesList, String> {
    audio::list_audio_devices()
}

#[tauri::command]
fn start_audio_engine(app: AppHandle, state: State<AppState>) -> Result<(), String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?.clone();
    let root = config::profiles_root(&cfg);

    let mut model_onnx_path: Option<PathBuf> = None;
    let mut model_index_path: Option<PathBuf> = None;
    let mut model_sr: u32 = 48000;
    let mut profile_pitch: i32 = 0;
    let mut profile_index_rate: f32 = 0.3;

    if let Some(ref pid) = cfg.active_profile_id {
        if let Ok(list) = profiles::list_profiles(&root) {
            if let Some(prof) = list.into_iter().find(|p| p.id == *pid) {
                profile_pitch = prof.pitch;
                profile_index_rate = prof.index_rate;
                model_sr = prof.sample_rate;
                let dir = PathBuf::from(&prof.folder_path);
                let cand_onnx = dir.join("model.onnx");
                if cand_onnx.exists() {
                    model_onnx_path = Some(cand_onnx);
                }
                let cand_idx = dir.join("model.index");
                if cand_idx.exists() {
                    model_index_path = Some(cand_idx);
                }
            }
        }
    }

    let mut engine = state.audio.lock().map_err(|e| e.to_string())?;
    let current_muted = engine.shared.muted.load(std::sync::atomic::Ordering::Relaxed);
    engine.update_params(&AudioParams {
        input_gain: cfg.input_gain,
        output_gain: cfg.output_gain,
        monitor_gain: cfg.monitor_gain,
        monitor_enabled: cfg.monitor_enabled,
        noise_gate_db: cfg.noise_gate_db,
        denoise_enabled: cfg.denoise_enabled,
        denoise_strength: cfg.denoise_strength,
        highpass_enabled: cfg.highpass_enabled,
        limiter_enabled: cfg.limiter_enabled,
        sola_crossfade_ms: cfg.sola_crossfade_ms,
        passthrough: cfg.passthrough,
        muted: current_muted,
        pitch: profile_pitch,
        index_rate: profile_index_rate,
    });

    engine.start(
        app,
        StartEngineConfig {
            input_name: cfg.input_device,
            output_name: cfg.output_device,
            monitor_name: cfg.monitor_device,
            model_onnx_path,
            model_index_path,
            model_sr,
            preferred_backend: cfg.backend,
            gpu_device_id: cfg.gpu_device_id,
            f0_method: cfg.f0_method,
            chunk_ms: if cfg.chunk_ms < 64 {
                192
            } else {
                cfg.chunk_ms.min(512)
            },
            extra_ms: if cfg.extra_ms < 85 {
                341
            } else {
                cfg.extra_ms.min(2800)
            },
        },
    )
}

#[tauri::command]
fn stop_audio_engine(state: State<AppState>) -> Result<(), String> {
    let mut engine = state.audio.lock().map_err(|e| e.to_string())?;
    engine.stop();
    Ok(())
}

#[tauri::command]
fn is_audio_running(state: State<AppState>) -> Result<bool, String> {
    let engine = state.audio.lock().map_err(|e| e.to_string())?;
    Ok(engine.is_running())
}

#[tauri::command]
fn update_live_audio_params(state: State<AppState>, params: AudioParams) -> Result<(), String> {
    let engine = state.audio.lock().map_err(|e| e.to_string())?;
    engine.update_params(&params);
    Ok(())
}

#[tauri::command]
fn start_recording(state: State<AppState>) -> Result<String, String> {
    let engine = state.audio.lock().map_err(|e| e.to_string())?;
    engine.start_recording()
}

#[tauri::command]
fn stop_recording(state: State<AppState>) -> Result<Option<String>, String> {
    let engine = state.audio.lock().map_err(|e| e.to_string())?;
    engine.stop_recording()
}

#[tauri::command]
fn get_recordings_dir() -> String {
    recorder::recordings_dir().to_string_lossy().to_string()
}

#[tauri::command]
fn open_folder_in_explorer(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    let dir = if target.is_file() {
        target.parent().map(|p| p.to_path_buf()).unwrap_or(target)
    } else {
        target
    };
    if !dir.exists() {
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    }

    #[cfg(target_os = "windows")]
    {
        Command::new("explorer")
            .arg(&dir)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&dir)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "linux")]
    {
        Command::new("xdg-open")
            .arg(&dir)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn export_profile_onnx(
    state: State<AppState>,
    id: String,
    dest_path: String,
) -> Result<(), String> {
    let root = {
        let cfg = state.config.lock().map_err(|e| e.to_string())?;
        config::profiles_root(&cfg)
    };
    let src = root.join(&id).join("model.onnx");
    if !src.exists() {
        return Err("Profile does not contain a model.onnx file.".to_string());
    }
    fs::copy(&src, &dest_path).map_err(|e| format!("Failed to export ONNX model: {e}"))?;
    Ok(())
}

#[tauri::command]
fn list_profiles(state: State<AppState>) -> Result<Vec<VoiceProfile>, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    let root = config::profiles_root(&cfg);
    profiles::list_profiles(&root)
}

#[tauri::command]
fn create_profile(state: State<AppState>, name: String) -> Result<VoiceProfile, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    let root = config::profiles_root(&cfg);
    profiles::create_profile(&root, name)
}

#[tauri::command]
fn update_profile(
    state: State<AppState>,
    id: String,
    name: Option<String>,
    pitch: Option<i32>,
    index_rate: Option<f32>,
) -> Result<VoiceProfile, String> {
    let (root, is_active) = {
        let cfg = state.config.lock().map_err(|e| e.to_string())?;
        (
            config::profiles_root(&cfg),
            cfg.active_profile_id.as_deref() == Some(id.as_str()),
        )
    };
    let updated = profiles::update_profile(&root, &id, name, pitch, index_rate)?;
    if is_active {
        if let Ok(engine) = state.audio.lock() {
            if let Some(p) = pitch {
                engine.set_pitch(p);
            }
            if let Some(ir) = index_rate {
                engine.set_index_rate(ir);
            }
        }
    }
    Ok(updated)
}

#[tauri::command]
fn set_profile_avatar(
    state: State<AppState>,
    id: String,
    source_path: String,
) -> Result<VoiceProfile, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    let root = config::profiles_root(&cfg);
    profiles::set_profile_avatar(&root, &id, &source_path)
}

#[tauri::command]
fn set_profile_model(
    state: State<AppState>,
    id: String,
    source_path: String,
) -> Result<VoiceProfile, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    let root = config::profiles_root(&cfg);
    profiles::set_profile_model(&root, &id, &source_path)
}

#[tauri::command]
fn set_profile_index(
    state: State<AppState>,
    id: String,
    source_path: String,
) -> Result<VoiceProfile, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    let root = config::profiles_root(&cfg);
    profiles::set_profile_index(&root, &id, &source_path)
}

#[tauri::command]
fn delete_profile(state: State<AppState>, id: String) -> Result<(), String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    let root = config::profiles_root(&cfg);
    profiles::delete_profile(&root, &id)
}

#[tauri::command]
async fn convert_pth_for_profile(
    app: AppHandle,
    state: State<'_, AppState>,
    id: String,
    source_path: String,
    fp16: bool,
) -> Result<VoiceProfile, String> {
    let root = {
        let cfg = state.config.lock().map_err(|e| e.to_string())?;
        config::profiles_root(&cfg)
    };
    let profile_dir = root.join(&id);
    if !profile_dir.exists() {
        return Err("Profile not found".to_string());
    }

    let input_pth = PathBuf::from(&source_path);
    if !input_pth.exists() {
        return Err("Source .pth file not found".to_string());
    }
    let output_onnx = profile_dir.join("model.onnx");
    let orig_name = input_pth
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_else(|| "model.pth".to_string());

    let id_clone = id.clone();
    let meta = tauri::async_runtime::spawn_blocking(move || {
        converter::run_pth_conversion(&app, &id_clone, &input_pth, &output_onnx, fp16)
    })
    .await
    .map_err(|e| format!("Converter task panicked: {e}"))??;

    profiles::finalize_converted_model(
        &root,
        &id,
        &orig_name,
        meta.sample_rate,
        meta.version,
        meta.fp16,
    )
}

#[tauri::command]
fn check_base_models() -> BaseModelsStatus {
    rvc::check_base_models()
}

#[tauri::command]
async fn download_contentvec_model(app: AppHandle) -> Result<BaseModelsStatus, String> {
    tauri::async_runtime::spawn_blocking(move || rvc::download_contentvec(&app))
        .await
        .map_err(|e| format!("Download task panicked: {e}"))?
}

#[tauri::command]
async fn download_rmvpe_model(app: AppHandle) -> Result<BaseModelsStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        rmvpe::download_rmvpe(&app)?;
        Ok(rvc::check_base_models())
    })
    .await
    .map_err(|e| format!("Download task panicked: {e}"))?
}

#[tauri::command]
async fn download_fcpe_model(app: AppHandle) -> Result<BaseModelsStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        fcpe::download_fcpe(&app)?;
        Ok(rvc::check_base_models())
    })
    .await
    .map_err(|e| format!("Download task panicked: {e}"))?
}

#[tauri::command]
fn get_default_profiles_dir(state: State<AppState>) -> Result<String, String> {
    let cfg = state.config.lock().map_err(|e| e.to_string())?;
    Ok(config::profiles_root(&cfg).to_string_lossy().to_string())
}

#[tauri::command]
fn get_backend_report() -> SystemBackendReport {
    backends::inspect_backends()
}

#[tauri::command]
fn run_backend_benchmark() -> Vec<BackendBenchmarkResult> {
    backends::run_backend_benchmark()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let initial_cfg = config::load_config();
    let initial_params = AudioParams {
        input_gain: initial_cfg.input_gain,
        output_gain: initial_cfg.output_gain,
        monitor_gain: initial_cfg.monitor_gain,
        monitor_enabled: initial_cfg.monitor_enabled,
        noise_gate_db: initial_cfg.noise_gate_db,
        denoise_enabled: initial_cfg.denoise_enabled,
        denoise_strength: initial_cfg.denoise_strength,
        highpass_enabled: initial_cfg.highpass_enabled,
        limiter_enabled: initial_cfg.limiter_enabled,
        sola_crossfade_ms: initial_cfg.sola_crossfade_ms,
        passthrough: initial_cfg.passthrough,
        muted: false,
        pitch: 0,
        index_rate: 0.3,
    };

    let state = AppState {
        config: Mutex::new(initial_cfg),
        audio: Mutex::new(AudioEngine::new(&initial_params)),
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            get_config,
            save_app_config,
            list_audio_devices,
            start_audio_engine,
            stop_audio_engine,
            is_audio_running,
            update_live_audio_params,
            start_recording,
            stop_recording,
            get_recordings_dir,
            open_folder_in_explorer,
            export_profile_onnx,
            list_profiles,
            create_profile,
            update_profile,
            set_profile_avatar,
            set_profile_model,
            set_profile_index,
            delete_profile,
            convert_pth_for_profile,
            check_base_models,
            download_contentvec_model,
            download_rmvpe_model,
            download_fcpe_model,
            get_default_profiles_dir,
            get_backend_report,
            run_backend_benchmark,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Rustaloid");
}
