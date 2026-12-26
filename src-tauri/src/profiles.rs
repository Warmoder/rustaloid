use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfileMetadata {
    pub id: String,
    pub name: String,
    pub pitch: i32,
    pub index_rate: f32,
    pub sample_rate: u32,
    pub model_filename: Option<String>,
    pub index_filename: Option<String>,
    #[serde(default)]
    pub model_version: Option<String>,
    #[serde(default)]
    pub is_fp16: bool,
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub pitch: i32,
    pub index_rate: f32,
    pub sample_rate: u32,
    pub has_model: bool,
    pub model_filename: Option<String>,
    pub model_version: Option<String>,
    pub is_fp16: bool,
    pub has_index: bool,
    pub index_filename: Option<String>,
    pub avatar_data_url: Option<String>,
    pub folder_path: String,
    pub created_at: u64,
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn detect_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else {
        "image/png"
    }
}

fn read_avatar_data_url(profile_dir: &Path) -> Option<String> {
    let img_path = profile_dir.join("image.png");
    let bytes = fs::read(img_path).ok()?;
    let mime = detect_image_mime(&bytes);
    Some(format!("data:{mime};base64,{}", BASE64.encode(bytes)))
}

fn load_profile_from_dir(dir: &Path) -> Option<VoiceProfile> {
    let meta_path = dir.join("profile.json");
    let content = fs::read_to_string(meta_path).ok()?;
    let meta: ProfileMetadata = serde_json::from_str(&content).ok()?;

    let model_path = dir.join("model.onnx");
    let index_path = dir.join("model.index");

    Some(VoiceProfile {
        id: meta.id,
        name: meta.name,
        pitch: meta.pitch,
        index_rate: meta.index_rate,
        sample_rate: meta.sample_rate,
        has_model: model_path.exists(),
        model_filename: if model_path.exists() {
            meta.model_filename.or_else(|| Some("model.onnx".to_string()))
        } else {
            None
        },
        model_version: meta.model_version,
        is_fp16: meta.is_fp16,
        has_index: index_path.exists(),
        index_filename: if index_path.exists() {
            meta.index_filename.or_else(|| Some("model.index".to_string()))
        } else {
            None
        },
        avatar_data_url: read_avatar_data_url(dir),
        folder_path: dir.to_string_lossy().to_string(),
        created_at: meta.created_at,
    })
}

fn save_metadata(dir: &Path, meta: &ProfileMetadata) -> Result<(), String> {
    let json = serde_json::to_string_pretty(meta).map_err(|e| e.to_string())?;
    fs::write(dir.join("profile.json"), json).map_err(|e| e.to_string())
}

fn load_metadata(dir: &Path) -> Result<ProfileMetadata, String> {
    let content = fs::read_to_string(dir.join("profile.json")).map_err(|e| e.to_string())?;
    serde_json::from_str(&content).map_err(|e| e.to_string())
}

pub fn list_profiles(root: &Path) -> Result<Vec<VoiceProfile>, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let mut profiles = Vec::new();
    let entries = fs::read_dir(root).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(profile) = load_profile_from_dir(&path) {
                profiles.push(profile);
            }
        }
    }
    profiles.sort_by_key(|p| p.created_at);
    Ok(profiles)
}

pub fn create_profile(root: &Path, name: String) -> Result<VoiceProfile, String> {
    let id = Uuid::new_v4().to_string();
    let dir = root.join(&id);
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    let meta = ProfileMetadata {
        id: id.clone(),
        name: if name.trim().is_empty() {
            "New Voice".to_string()
        } else {
            name.trim().to_string()
        },
        pitch: 0,
        index_rate: 0.5,
        sample_rate: 48000,
        model_filename: None,
        index_filename: None,
        model_version: None,
        is_fp16: false,
        created_at: now_unix_secs(),
    };
    save_metadata(&dir, &meta)?;
    load_profile_from_dir(&dir).ok_or_else(|| "Failed to load newly created profile".to_string())
}

pub fn update_profile(
    root: &Path,
    id: &str,
    name: Option<String>,
    pitch: Option<i32>,
    index_rate: Option<f32>,
) -> Result<VoiceProfile, String> {
    let dir = root.join(id);
    let mut meta = load_metadata(&dir)?;
    if let Some(n) = name {
        if !n.trim().is_empty() {
            meta.name = n.trim().to_string();
        }
    }
    if let Some(p) = pitch {
        meta.pitch = p.clamp(-24, 24);
    }
    if let Some(ir) = index_rate {
        meta.index_rate = ir.clamp(0.0, 1.0);
    }
    save_metadata(&dir, &meta)?;
    load_profile_from_dir(&dir).ok_or_else(|| "Failed to reload profile".to_string())
}

pub fn set_profile_avatar(root: &Path, id: &str, source_path: &str) -> Result<VoiceProfile, String> {
    let dir = root.join(id);
    if !dir.exists() {
        return Err("Profile not found".to_string());
    }
    let src = PathBuf::from(source_path);
    if !src.exists() {
        return Err("Image file not found".to_string());
    }
    let dest = dir.join("image.png");
    fs::copy(&src, &dest).map_err(|e| format!("Failed to copy avatar image: {e}"))?;
    load_profile_from_dir(&dir).ok_or_else(|| "Failed to reload profile".to_string())
}

pub fn set_profile_model(root: &Path, id: &str, source_path: &str) -> Result<VoiceProfile, String> {
    let dir = root.join(id);
    let mut meta = load_metadata(&dir)?;
    let src = PathBuf::from(source_path);
    if !src.exists() {
        return Err("Model file not found".to_string());
    }

    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    if ext == "pth" {
        return Err("PTH_NEEDS_CONVERSION".to_string());
    }
    if ext != "onnx" {
        return Err("Unsupported model format. Expected .onnx (or .pth for conversion).".to_string());
    }

    let dest = dir.join("model.onnx");
    fs::copy(&src, &dest).map_err(|e| format!("Failed to copy model file: {e}"))?;
    meta.model_filename = src.file_name().map(|f| f.to_string_lossy().to_string());
    save_metadata(&dir, &meta)?;
    load_profile_from_dir(&dir).ok_or_else(|| "Failed to reload profile".to_string())
}

pub fn set_profile_index(root: &Path, id: &str, source_path: &str) -> Result<VoiceProfile, String> {
    let dir = root.join(id);
    let mut meta = load_metadata(&dir)?;
    let src = PathBuf::from(source_path);
    if !src.exists() {
        return Err("Index file not found".to_string());
    }
    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    if ext != "index" {
        return Err("Unsupported index format. Expected .index file.".to_string());
    }
    let dest = dir.join("model.index");
    fs::copy(&src, &dest).map_err(|e| format!("Failed to copy index file: {e}"))?;
    meta.index_filename = src.file_name().map(|f| f.to_string_lossy().to_string());
    save_metadata(&dir, &meta)?;
    load_profile_from_dir(&dir).ok_or_else(|| "Failed to reload profile".to_string())
}

pub fn finalize_converted_model(
    root: &Path,
    id: &str,
    original_pth_name: &str,
    sample_rate: u32,
    version: String,
    is_fp16: bool,
) -> Result<VoiceProfile, String> {
    let dir = root.join(id);
    let mut meta = load_metadata(&dir)?;
    let onnx_display = if let Some(stem) = Path::new(original_pth_name).file_stem() {
        format!("{}.onnx", stem.to_string_lossy())
    } else {
        "model.onnx".to_string()
    };
    meta.model_filename = Some(onnx_display);
    meta.sample_rate = sample_rate;
    meta.model_version = Some(version);
    meta.is_fp16 = is_fp16;
    save_metadata(&dir, &meta)?;
    load_profile_from_dir(&dir).ok_or_else(|| "Failed to reload profile".to_string())
}

pub fn delete_profile(root: &Path, id: &str) -> Result<(), String> {
    let dir = root.join(id);
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| e.to_string())?;
    }
    Ok(())
}
