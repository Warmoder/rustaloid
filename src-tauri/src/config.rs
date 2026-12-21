use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

fn default_extra_ms() -> u32 {
    341
}

fn default_f0_method() -> String {
    "rmvpe".to_string()
}

fn default_true() -> bool {
    true
}

fn default_crossfade_ms() -> u32 {
    16
}

fn default_denoise_strength() -> f32 {
    0.85
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppConfig {
    pub language: String,
    pub theme: String,
    pub backend: String,
    #[serde(default)]
    pub gpu_device_id: Option<i32>,
    #[serde(default = "default_f0_method")]
    pub f0_method: String,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub monitor_device: Option<String>,
    pub monitor_enabled: bool,
    pub input_gain: f32,
    pub output_gain: f32,
    pub monitor_gain: f32,
    pub noise_gate_db: f32,
    #[serde(default = "default_true")]
    pub denoise_enabled: bool,
    #[serde(default = "default_denoise_strength")]
    pub denoise_strength: f32,
    #[serde(default = "default_true")]
    pub highpass_enabled: bool,
    #[serde(default = "default_true")]
    pub limiter_enabled: bool,
    #[serde(default = "default_crossfade_ms")]
    pub sola_crossfade_ms: u32,
    pub passthrough: bool,
    pub chunk_ms: u32,
    #[serde(default = "default_extra_ms")]
    pub extra_ms: u32,
    pub active_profile_id: Option<String>,
    pub profiles_dir: Option<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            language: "en".to_string(),
            theme: "dark".to_string(),
            backend: "auto".to_string(),
            gpu_device_id: None,
            f0_method: "rmvpe".to_string(),
            input_device: None,
            output_device: None,
            monitor_device: None,
            monitor_enabled: false,
            input_gain: 1.0,
            output_gain: 1.0,
            monitor_gain: 0.8,
            noise_gate_db: -50.0,
            denoise_enabled: true,
            denoise_strength: 0.85,
            highpass_enabled: true,
            limiter_enabled: true,
            sola_crossfade_ms: 16,
            passthrough: true,
            chunk_ms: 192,
            extra_ms: 341,
            active_profile_id: None,
            profiles_dir: None,
        }
    }
}

pub fn app_data_root() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("Rustaloid");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn config_file_path() -> PathBuf {
    app_data_root().join("config.json")
}

pub fn profiles_root(config: &AppConfig) -> PathBuf {
    let dir = match &config.profiles_dir {
        Some(custom) if !custom.trim().is_empty() => PathBuf::from(custom),
        _ => app_data_root().join("profiles"),
    };
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn load_config() -> AppConfig {
    let path = config_file_path();
    if let Ok(content) = fs::read_to_string(&path) {
        if let Ok(cfg) = serde_json::from_str::<AppConfig>(&content) {
            return cfg;
        }
    }
    let default = AppConfig::default();
    let _ = save_config(&default);
    default
}

pub fn save_config(cfg: &AppConfig) -> Result<(), String> {
    let path = config_file_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    fs::write(path, json).map_err(|e| e.to_string())
}
