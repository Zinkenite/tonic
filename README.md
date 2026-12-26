# Tonic

**Tonic** is a lightweight Windows desktop control plane for local AI models and inference servers, powered by [`llama-swap`](https://github.com/mostlygeek/llama-swap).

Tonic writes your model and backend settings to a configuration that llama-swap watches. Once the router is running, you can close Tonic and keep using your models from other apps.

## Download & Install

1. Download the latest Windows installer (`Tonic_*_x64-setup.exe`) from the **Releases** page.
2. Run the installer (installs per-user, no administrator prompt required).
3. Launch **Tonic**.

> **Windows SmartScreen note:** Early releases are not yet code-signed. If Windows Defender SmartScreen displays *"Windows protected your PC"*, click **More info** → **Run anyway**.

### System Requirements
- **OS:** Windows 10 or Windows 11 (64-bit)
- **Runtime:** Microsoft Edge WebView2 (pre-installed on Windows 11 and most Windows 10 systems)
- **GPU (optional):** NVIDIA (CUDA), AMD (ROCm / Vulkan), Intel (SYCL / Vulkan), or CPU-only

### Quick Start
1. **Backends:** Install `llama-swap` and an inference backend (such as `llama.cpp`) directly from the **Backends** tab.
2. **Models:** Download a model from Hugging Face in the **Models** tab, or point **Settings** at an existing local models folder containing supported files such as GGUF weights.
3. **Run & Chat:** Start the router in the **Monitor** tab (or top bar) and start chatting in the **Chat** tab, or connect any OpenAI-compatible client to your local `llama-swap` endpoint.

### Running without the desktop app

Choose **Settings > Router lifecycle** and save. Start the router once from Tonic, then connect your client to the configured endpoint (default `http://127.0.0.1:8080/v1`).

| Mode | What happens when Tonic closes |
| --- | --- |
| Independent (default) | llama-swap keeps serving requests until stopped. |
| Session only | Tonic stops the router it launched during this session. |
| Windows startup | The router stays running. At sign-in, a short-lived launcher starts llama-swap without opening the desktop app. |

After reopening Tonic, a surviving router appears as external. You can still view logs and manage models. To stop the process, use **Monitor > Processes** or its original terminal. Changing lifecycle mode does not take ownership of an existing external router.

### Configuring a model

- In **Backends**, choose a default variant for each runtime. **Check executable** tests whether the program launches. Use **Monitor** to test actual inference.
- Under **Models > Configuration**, select an inference profile for a supported llama.cpp backend, choose **Apply to draft**, review the context, parallel slots, variant, concurrency and idle timeout, then **Save**. VRAM estimates are approximate. Tonic does not evict other models based on them.
- Use **Auto** to follow the backend default. Choosing a specific variant pins that model to it. If the variant disappears, reinstall it or switch back to Auto.
- llama-swap handles loading, swapping and idle unloading. A zero idle timeout disables idle eviction. **Stop waiting** ends Tonic's wait for readiness. The router can still finish loading the model.

Sherpa transcription runs through a standalone `tonic-sherpa.exe` adapter. If an older configuration references `tonic.exe --sherpa-proxy`, open Tonic once to regenerate it.

## Features

- **Backends Catalog (`Backends`):** Download, update, and uninstall official Windows releases directly from GitHub (`llama.cpp` CUDA/CPU/ROCm/SYCL with automatic `cudart` DLL bundling, `ik_llama.cpp`, `whisper.cpp`, `sherpa-onnx`, `stable-diffusion.cpp`, and `llama-swap`), or register custom local server binaries.
- **Models & Hugging Face Hub (`Models`):** 3-pane model manager showing your local `.gguf`, Whisper `.bin`, and ONNX models alongside live Hugging Face search, quantization/file picker, streaming downloads with progress & cancel, live model status, and per-model CLI/context/GPU-layer configuration.
- **Built-in Chat (`Chat`):** Multi-thread local chat with streaming responses, markdown & syntax highlighting, reasoning display, and image/audio support.
- **Router & Hardware Monitor (`Monitor`):** Start/stop `llama-swap` (`--watch-config`), view live CPU / RAM / NVIDIA VRAM & temperature telemetry, inspect active loaded models & local AI processes, and stream real-time router/backend logs.
- **Zero-Duplicate Storage (`Settings`):** Point Tonic at existing model directories without duplicating weights.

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
Or use the interactive Windows build helper:
```powershell
.\build.ps1
```

## License

MIT — see [LICENSE](LICENSE) for details.
