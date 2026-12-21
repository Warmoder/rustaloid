use crate::config::app_data_root;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tauri::{AppHandle, Emitter, Manager};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConversionProgressEvent {
    pub profile_id: String,
    pub stage: String,
    pub progress: u32,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct ConversionResultMeta {
    pub sample_rate: u32,
    pub version: String,
    pub f0: bool,
    pub fp16: bool,
}

fn find_bundled_converter_dir(app: &AppHandle) -> Result<PathBuf, String> {
    // 1. Tauri bundled resources dir (installed .msi / .AppImage)
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("converter");
        if bundled.join("export_rvc.py").exists() {
            return Ok(bundled);
        }
    }

    // 2. Current working dir (dev mode: src-tauri or project root)
    if let Ok(cwd) = std::env::current_dir() {
        let candidates = [cwd.join("converter"), cwd.join("..").join("converter")];
        for c in candidates {
            if c.join("export_rvc.py").exists() {
                return Ok(c);
            }
        }
    }

    // 3. Next to executable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidates = [
                dir.join("converter"),
                dir.join("..").join("converter"),
                dir.join("..").join("..").join("converter"),
                dir.join("..").join("..").join("..").join("converter"),
            ];
            for c in candidates {
                if c.join("export_rvc.py").exists() {
                    return Ok(c);
                }
            }
        }
    }

    // 4. Compile-time manifest dir fallback (dev convenience)
    let manifest_converter = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("converter");
    if manifest_converter.join("export_rvc.py").exists() {
        return Ok(manifest_converter);
    }

    Err("Could not locate Rustaloid converter/export_rvc.py directory.".to_string())
}

/// Ensures converter scripts live in a writable directory (in installed `.msi` / `.AppImage`,
/// `Program Files` or AppImage mount is read-only, so we mirror the scripts into `%APPDATA%/Rustaloid/converter`).
fn prepare_writable_converter_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let src_dir = find_bundled_converter_dir(app)?;

    // If `.venv` already exists in dev workspace, use it directly
    if src_dir.join(".venv").exists() {
        return Ok(src_dir);
    }

    let writable = app_data_root().join("converter");
    fs::create_dir_all(&writable).map_err(|e| format!("Failed to create converter dir: {e}"))?;

    for fname in ["export_rvc.py", "pyproject.toml", "uv.lock"] {
        let s = src_dir.join(fname);
        if s.exists() {
            let d = writable.join(fname);
            let _ = fs::copy(&s, &d);
        }
    }
    Ok(writable)
}

pub fn run_pth_conversion(
    app: &AppHandle,
    profile_id: &str,
    input_pth: &Path,
    output_onnx: &Path,
    fp16: bool,
) -> Result<ConversionResultMeta, String> {
    let converter_dir = prepare_writable_converter_dir(app)?;
    let script_path = converter_dir.join("export_rvc.py");

    let _ = app.emit(
        "conversion-progress",
        ConversionProgressEvent {
            profile_id: profile_id.to_string(),
            stage: "init".to_string(),
            progress: 5,
            message: "Starting isolated Python 3.12 converter...".to_string(),
        },
    );

    // Prefer already-provisioned .venv python directly for instant startup, fallback to `uv run`
    #[cfg(target_os = "windows")]
    let venv_python = converter_dir.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(target_os = "windows"))]
    let venv_python = converter_dir.join(".venv").join("bin").join("python");

    let mut cmd = if venv_python.exists() {
        let mut c = Command::new(&venv_python);
        c.arg(&script_path);
        c
    } else {
        let mut c = Command::new("uv");
        c.args(["run", "--project"])
            .arg(&converter_dir)
            .args(["--python", "3.12", "python"])
            .arg(&script_path);
        c
    };

    cmd.arg("--input")
        .arg(input_pth)
        .arg("--output")
        .arg(output_onnx);

    if fp16 {
        cmd.arg("--fp16");
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch converter (is `uv` installed?): {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed to capture converter stdout".to_string())?;
    let stderr = child.stderr.take();

    let mut final_meta = ConversionResultMeta {
        sample_rate: 48000,
        version: "v2".to_string(),
        f0: true,
        fp16,
    };
    let mut last_error: Option<String> = None;

    let reader = BufReader::new(stdout);
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let stage = val
                .get("stage")
                .and_then(|v| v.as_str())
                .unwrap_or("working")
                .to_string();
            let progress = val
                .get("progress")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let message = val
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            if let Some(sr) = val.get("sampleRate").and_then(|v| v.as_u64()) {
                final_meta.sample_rate = sr as u32;
            }
            if let Some(ver) = val.get("version").and_then(|v| v.as_str()) {
                final_meta.version = ver.to_string();
            }
            if let Some(f0) = val.get("f0").and_then(|v| v.as_bool()) {
                final_meta.f0 = f0;
            }

            if stage == "error" {
                last_error = Some(message.clone());
            }

            let _ = app.emit(
                "conversion-progress",
                ConversionProgressEvent {
                    profile_id: profile_id.to_string(),
                    stage,
                    progress,
                    message,
                },
            );
        }
    }

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for converter process: {e}"))?;

    if !status.success() {
        let stderr_text = stderr
            .map(|s| {
                BufReader::new(s)
                    .lines()
                    .map_while(Result::ok)
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        return Err(last_error.unwrap_or_else(|| {
            if stderr_text.trim().is_empty() {
                format!("Converter exited with status {status}")
            } else {
                stderr_text
            }
        }));
    }

    if !output_onnx.exists() {
        return Err("Converter finished but output model.onnx was not created.".to_string());
    }

    Ok(final_meta)
}
