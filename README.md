<div align="center">

<img src="src-tauri/icons/128x128@2x.png" alt="Tonic Icon" width="96" height="96" />

# Tonic

**A lightweight Windows desktop control plane for local AI models and inference servers, powered by [llama-swap](https://github.com/mostlygeek/llama-swap).**

[![Platform](https://img.shields.io/badge/platform-Windows%20x64-0f172a?style=flat-square&logo=windows)](https://github.com/Zinkenite/tonic/releases)
[![Built with Tauri](https://img.shields.io/badge/Tauri%20v2-Rust%20%2B%20React-f59e0b?style=flat-square&logo=tauri&logoColor=white)](https://tauri.app)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-22c55e?style=flat-square)](LICENSE)

<br />

<img src="docs/screenshots/chat.png" alt="Tonic Chat Interface" width="100%" />

</div>

---

## Overview

Tonic separates **configuration** from **inference**. Rather than running a heavy resident daemon, Tonic installs upstream inference runtimes, discovers your local weights without duplicating files, and maintains a clean `llama-swap-config.yaml` behind a single OpenAI- and Anthropic-compatible endpoint (`http://127.0.0.1:8080/v1`).

Model loading, hot-swapping, startup preloading, and idle VRAM eviction all stay inside `llama-swap` — so your saved routes keep serving requests even after you close the Tonic desktop window.

## Highlights

- **Single-Endpoint Hot-Swapping** — Route chat, vision, embeddings, text-to-speech, speech-to-text, and image generation through one local URL with automatic hot-reloads, startup preloading, idle unload TTLs, and flexible concurrency modes (`Single Model`, `1 per Task`, `Multi-Model`, plus per-model `Co-exist` and `Exclusive` overrides).
- **One-Click Backend Manager** — Install and update upstream Windows x64 binaries directly from GitHub Releases with automatic CUDA runtime DLL bundling, hardware-aware variant selection, and support for custom inference servers.
- **Zero-Duplicate Model Library & Hardware Advisor** — Reuse existing Hugging Face Hub, LM Studio, or custom model folders in place. Browse and download GGUF files or multi-file Safetensors/ONNX bundles from Hugging Face with VRAM/RAM fit estimates, automatic `mmproj` vision projector pairing, Quick Setup presets, and built-in TTS/STT audio testing.
- **Built-In Model Benchmarking** — Run opt-in per-model benchmarks directly from the **Benchmark** tab with **Tuning Suite** (sweeping variants, KV cache, Flash Attention, CPU threads, MoE offload, or RustingStrata options), **Quick Check**, and **Context Scaling** modes, saved run history, and one-click applying of winning settings to the model draft.
- **Built-In Local Chat** — Fast streaming interface with Markdown and syntax highlighting, template-aware reasoning/thinking controls, image attachments for vision models, per-chat sampling controls, TTFT and tok/s metrics, and local conversation history.
- **Live Telemetry & Router Diagnostics** — Real-time GPU VRAM, utilization, temperature, and power monitoring (NVML with DXGI/WMI fallback), CPU/RAM/disk usage, active model and process controls, live proxy/upstream log streaming, generated YAML inspection, and one-click inference tests.
- **Independent Background Operation** — Leave `llama-swap` running after closing Tonic (or enable **Session only** to stop it on exit), and optionally start the router headlessly on Windows sign-in.
- **Opt-In Local MCP Server** — Expose a loopback Streamable HTTP [Model Context Protocol](https://modelcontextprotocol.io) endpoint (`http://127.0.0.1:18080/mcp`) while Tonic is open so AI coding agents can inspect and configure local models and routes.

## Screenshots

### Models & Hardware Advisor
Inspect GGUF memory budgets, apply Quick Setup presets, tune context length and KV cache quantization (`Q8_0` / `Q4_0` + Flash Attention), pair vision projectors, run Tuning Suite / Quick Check / Context Scaling benchmarks in the **Benchmark** tab or test TTS/STT models in **Audio Test**, and discover models on Hugging Face.

<img src="docs/screenshots/models.png" alt="Tonic Models and Hardware Advisor" width="100%" />

### Inference Backends
Manage upstream builds for LLMs, text-to-speech, speech-to-text, and image generation with automatic GPU variant recommendations and executable verification.

<img src="docs/screenshots/backends.png" alt="Tonic Backends Catalog" width="100%" />

### Live Monitor & Logs
Track GPU/CPU/RAM/disk usage, inspect active models and inference processes, stream `llama-swap` proxy and upstream logs, or view the generated YAML configuration.

<img src="docs/screenshots/monitor.png" alt="Tonic Monitor and Live Logs" width="100%" />

### Settings & Concurrency Control
Configure model scan directories, router host/port, idle unload TTL, Windows startup behavior, concurrency groups, Hugging Face authentication, and the optional MCP server.

<img src="docs/screenshots/settings.png" alt="Tonic Settings" width="100%" />

## Supported Backends

| Backend | Category | Tasks | Windows x64 Variants |
| --- | --- | --- | --- |
| [**llama-swap**](https://github.com/mostlygeek/llama-swap) | Router | Unified OpenAI & Anthropic proxy | Native x64 |
| [**llama.cpp**](https://github.com/ggml-org/llama.cpp) | LLM | Chat, completion, vision (`mmproj`), embeddings | CUDA 12.4, CUDA 13.5, ROCm, SYCL, CPU |
| [**ik_llama.cpp**](https://github.com/Thireus/ik_llama.cpp) | LLM | IQ quantizations & fast CPU+GPU MoE offloading | CUDA 12, CUDA 13, CPU (AVX2) |
| [**RustingStrata**](https://github.com/RustingStudio/RustingStrata) | LLM | Large MoE GGUF models exceeding VRAM (chat, vision) | Windows x64 (CUDA / Vulkan / HIP) |
| [**whisper.cpp**](https://github.com/ggml-org/whisper.cpp) | STT | Speech-to-text transcription | CUDA 12.4, CUDA 11.8, CPU |
| [**Sherpa-ONNX**](https://github.com/k2-fsa/sherpa-onnx) | STT | Parakeet, Moonshine, and SenseVoice speech-to-text | CUDA 12, CUDA 13, CPU |
| [**audio.cpp**](https://github.com/0xShug0/audio.cpp) | TTS | Qwen3-TTS, Kokoro, PocketTTS, ASR, and audio models (GGUF & Safetensors) | CUDA 13, CUDA 12, Vulkan, CPU |
| [**stable-diffusion.cpp**](https://github.com/leejet/stable-diffusion.cpp) | Image | Flux, SDXL, SD3.5 image generation | CUDA 12, Vulkan, CPU |

You can also register any **Custom Server** with a custom executable path, argument template (`{model}`, `{port}`), and health check endpoint.

## Installation

1. Download the latest Windows installer (`Tonic_*_x64-setup.exe`) from [**GitHub Releases**](https://github.com/Zinkenite/tonic/releases).
2. Run the installer (per-user install, no administrator prompt required).
3. Open Tonic, install `llama-swap` and an inference backend (such as `llama.cpp`) from the **Backends** tab, then point **Settings** at your existing model folders or download models in **Models -> Discover**.

> [!NOTE]
> Early releases are not yet Authenticode-signed. If Windows Defender SmartScreen displays a prompt, click **More info** -> **Run anyway**. Signed in-app updates are supported automatically via Tauri's updater.

### Router Lifecycle Modes

Configure how `llama-swap` behaves when Tonic closes in **Settings**:

| Mode | Behavior when Tonic closes |
| --- | --- |
| **Independent** *(default)* | `llama-swap` keeps serving requests in the background until stopped. |
| **Session only** | Tonic stops the router it launched during the current session on exit. |
| **Windows startup** | A headless launcher starts `llama-swap` at Windows sign-in without opening the UI. |

## Connecting External Clients

Once the router is running, point any OpenAI-compatible SDK, editor extension, or CLI tool at `http://127.0.0.1:8080/v1` using any model ID shown in Tonic:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-14B-Q4_K_M",
    "messages": [{ "role": "user", "content": "Hello from Tonic!" }]
  }'
```

## Development

### Prerequisites

- **Windows 10/11 (x64)** with WebView2 Runtime
- **Node.js 22+** and **pnpm 10**
- **Rust (stable)** with the MSVC toolchain

### Run Locally

```powershell
pnpm install
pnpm tauri dev
```

### Verification

```powershell
# Frontend typecheck and production bundle
pnpm exec tsc --noEmit
pnpm build

# Rust tests, formatting, and lints
cargo test --manifest-path src-tauri/Cargo.toml
cargo fmt --manifest-path src-tauri/Cargo.toml --check
cargo clippy --manifest-path src-tauri/Cargo.toml --all-targets -- -D warnings
```

### Build Executable or Installer

Use the interactive build helper from the repository root:

```powershell
# Executable only (no installer bundle)
.\build.ps1 -Choice 1

# Executable + NSIS installer
.\build.ps1 -Choice 2
```

Or invoke Tauri directly with `pnpm tauri build`.

## Data & Storage Layout

| Path | Purpose |
| --- | --- |
| `%APPDATA%\Tonic\` | Settings, model overrides, installed backend registry, chat history, and generated `llama-swap-config.yaml` |
| `%LOCALAPPDATA%\Tonic\backends\` | Extracted upstream backend binaries and bundled runtime DLLs |
| `%LOCALAPPDATA%\Tonic\adapters\` | Standalone `tonic-sherpa.exe` adapter provisioned on demand |
| `%USERPROFILE%\.tonic\models\` | Default download folder for Hugging Face models (configurable) |

## License

Tonic is released under the [GNU General Public License v3.0](LICENSE).

### Third-Party Notices

- Uses RustingStrata by Vasyl Trefilov.
