<p align="center">
  <img src="assets/logo.png" alt="Rustaloid Logo" width="128" height="128" />
</p>

<h1 align="center">Rustaloid</h1>

<p align="center">
  High-performance, low-latency <strong>real-time AI Voice Changer (RVC v1/v2)</strong> built with <strong>Rust</strong>, <strong>ONNX Runtime (<code>ort</code>)</strong>, and <strong>Tauri v2</strong>.
</p>

Designed as a fast, lightweight, cross-platform alternative to Python-based voice changers — with zero Python/PyTorch overhead in the real-time audio loop.

---

## Highlights

- **Pure-Rust Real-Time Engine:** Lock-free audio pipeline (`cpal` + `rtrb`), zero GC pauses, static-dimension ONNX graph fusion (`~20 ms` per `192 ms` chunk on RDNA 4 / RTX GPUs).
- **Universal Multi-GPU Acceleration + Graceful CPU Fallback:**
  - **DirectML** (Windows — AMD Radeon, NVIDIA GeForce/RTX, Intel Arc/Xe out of the box) with DXGI GPU adapter selector & automatic discrete `HighPerformance` GPU selection.
  - **CUDA** (Windows & Linux — native NVIDIA Tensor/cuDNN acceleration via `--features cuda`).
  - **ROCm / MIOpen** (Linux — native AMD Radeon acceleration via `--features rocm`, with `/sys/class/drm` GPU & VRAM auto-detection).
  - **OpenVINO** (Windows & Linux — native Intel Arc / Iris Xe / NPU acceleration via `--features openvino`).
  - **CPU Fallback** — automatic, crash-free fallback chain if any GPU runtime fails to initialize.
- **Universal RVC ONNX Support:** Runs both `w-okada / Applio` (`feats / p_len / sid`) and `RVC WebUI` (`phone / phone_lengths / ds / rnd`) ONNX models in **FP32** and **FP16**, with automatic sample-rate detection (`32k` / `40k` / `48k`).
- **Built-in 1-Click `.pth → .onnx` Converter:** Drop any RVC `.pth` checkpoint directly into a profile to convert it to **FP32** or **FP16** `.onnx` in an isolated background `uv` environment.
- **Pure-Rust FAISS `.index` Retrieval:** Native binary reader and IVF nearest-neighbor search (`IwFl` & `IxF2`) for authentic RVC timbre matching without `libfaiss` C++ build headaches.
- **3 Pitch Detectors (F0):**
  - **RMVPE (ONNX GPU, ~345 MB)** — maximum vocal pitch accuracy & noise immunity (1-click auto-download).
  - **FCPE (ONNX GPU, ~42 MB)** — ultra-lightweight, fast Conformer pitch model (~9× smaller than RMVPE, 1-click auto-download).
  - **YIN (Rust CPU)** — zero-download instant CPU pitch estimator.
- **Studio DSP & Telemetry:**
  - **Built-in Neural Mic Denoiser (`RNNoise` / `nnnoiseless`)** — strips fan hum, keyboard clicks, and room hiss in pure Rust before the AI model hears them, with adjustable wet/dry strength (`0%–100%`).
  - **Anti-aliased Catmull-Rom Cubic Resampler**, phase-aligned raised-cosine **SOLA** crossfading, **80 Hz High-Pass De-Rumble**, smooth **Attack/Release Noise Gate**, and **Soft-Knee Output Limiter**.
  - Real-time **`BUF` / `RES` / `RTF` / `E2E`** metrics with GPU overload alerts & hover `?` tooltips on every parameter.
  - Dual output routing (**Main Output + Headphone Monitor**), `Alt+M` Mic Mute & `Alt+P` Passthrough hotkeys, and **1-click `.wav` recording (`REC`)**.
- **Modern Intuitive UI:** Dark & Light themes, **6 languages** (`English` default, `Українська`, `日本語`, `Español`, `Deutsch`, `Polski`), drag-and-drop `.pth / .onnx / .index / .png` anywhere, 1-click Latency/Quality presets, and unlimited folder-based voice profiles.

---

## Quick Start

### Prerequisites
- **Rust** (`rustup`, stable toolchain; MSVC C++ Build Tools on Windows; `libwebkit2gtk-4.1-dev` & `libasound2-dev` on Ubuntu/Debian)
- **Node.js** (LTS)
- **`uv`** *(optional — only needed when converting `.pth` checkpoints to `.onnx`)*

### Development Mode
```bash
npm install
npm run tauri dev
```

### Build Release Executables by GPU Target

| Platform & Target GPU | Build Command |
| :--- | :--- |
| **Windows — Universal (AMD / NVIDIA / Intel via DirectML + CPU)** | `npm run tauri build` |
| **Windows — NVIDIA CUDA + DirectML + CPU** | `npm run tauri build -- -- --features cuda` |
| **Linux — NVIDIA CUDA + CPU** | `npm run tauri build -- -- --features cuda` |
| **Linux — AMD ROCm + CPU** | `npm run tauri build -- -- --features rocm` |
| **Linux — Intel Arc / Xe OpenVINO + CPU** | `npm run tauri build -- -- --features openvino` |

---

## Data & Profiles Layout

Configuration, base models, recordings, and profiles are stored in `%APPDATA%/Rustaloid` (Windows) or `~/.config/Rustaloid` (Linux):

```text
Rustaloid/
├── config.json
├── models/
│   ├── vec-768-layer-12.onnx   # ContentVec 768 (1-click download in UI)
│   ├── rmvpe.onnx              # Optional RMVPE F0 (1-click download in UI)
│   └── fcpe.onnx               # Optional FCPE F0 (1-click download in UI)
├── recordings/
│   └── rustaloid_*.wav
└── profiles/
    └── <profile-uuid>/
        ├── profile.json
        ├── model.onnx
        ├── model.index
        └── image.png
```

You can relocate `profiles/` to any drive in **Settings → Storage**.

---

## License

MIT — see [LICENSE](LICENSE).
