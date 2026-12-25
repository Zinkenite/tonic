# Tonic

**Tonic** is a lightweight Rust + Tauri desktop control plane for local AI models and inference servers, powered by [`llama-swap`](https://github.com/mostlygeek/llama-swap).

Instead of locking you into a bundled inference runtime, Tonic acts as a clean visual skin over official upstream servers (`llama.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, `onnxruntime-genai`, or any custom executable you bring).

## Features

- **Backends Catalog (`Backends`):** Download, update, and uninstall official Windows releases directly from GitHub (`llama.cpp` CUDA/CPU/ROCm/SYCL with automatic `cudart` DLL bundling, `whisper.cpp`, `stable-diffusion.cpp`, `onnxruntime-genai`, and `llama-swap`), or register custom local server binaries.
- **Models & Hugging Face Hub (`Models`):** 3-pane model manager showing your local `.gguf`, Whisper `.bin`, and ONNX models alongside live Hugging Face search, quantization/file picker, streaming downloads with progress & cancel, live `Running` indicators, and per-model CLI/context/GPU-layer configuration.
- **Router & Hardware Monitor (`Monitor`):** Start/stop `llama-swap` (`--watch-config`), view live CPU / RAM / NVIDIA VRAM & temperature telemetry, inspect active loaded models & local AI processes, and stream real-time router/backend logs.
- **Zero-Duplicate Storage (`Settings`):** Point Tonic at existing model directories (Hugging Face cache, LM Studio, Lemonade, Ollama) without duplicating weights.

## Development

### Prerequisites
- [Rust](https://rustup.rs/) (`rustc` / `cargo`)
- [Node.js](https://nodejs.org/) + `pnpm`
- [`llama-swap`](https://github.com/mostlygeek/llama-swap) (`winget install mostlygeek.llama-swap` or install directly inside Tonic's Backends tab)

### Run in dev mode
```powershell
pnpm install
pnpm tauri dev
```

### Build release installer
```powershell
pnpm tauri build
```
