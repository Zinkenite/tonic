# Backends & Model Scanning

Tonic separates **inference runtimes** (`src-tauri/src/backends.rs`) from **model weights** (`src-tauri/src/models.rs`) so users can update servers independently and reuse existing model folders without duplicating files.

## Backend Catalog (`BACKEND_CATALOG`)

`BACKEND_CATALOG` in `src-tauri/src/backends.rs` is a static list of Windows x64 upstream GitHub release specs. Each `BackendSpec` defines:

- `id`, `category` (`router` | `llm` | `tts` | `stt` | `image`), `repo` (`owner/repo`), `primary_binary`, `routable`, optional `runtime_note`, and `variants`.
- Each `VariantSpec` supplies a regex `asset_pattern` and an optional `companion_asset_pattern` (used to auto-download `cudart` DLL archives alongside CUDA builds for `llama.cpp`, `audio.cpp`, and `stable-diffusion.cpp`).
- **Release selection:** `fetch_repo_release` fetches the 10 most recent GitHub releases and picks the newest release containing at least one asset matching any configured variant regex (falling back to the first release with `"win"` in an asset name).
- **Archive formats & direct executables:** `extract_archive_with_progress` in `archives.rs` supports `.zip`, `.tar.bz2`/`.tbz2`, and `.tar.gz`/`.tgz`. `stage_downloaded_asset` in `backends.rs` also stages direct `.exe` release assets (such as `rustingstrata-windows-x86_64.exe`) as `spec.primary_binary`.
- **Routable vs. non-routable backends:**
  - `routable: true` (`llama.cpp`, `rustingstrata`, `basalt-ampere`, `whisper.cpp`, `sherpa-onnx`, `audio.cpp`, `stable-diffusion.cpp`) means `llama_swap.rs` knows how to generate a `llama-swap` `cmd` for it.
  - `routable: false` (`llama-swap` itself, or any future library/CLI runtime) means models assigned to that backend are **not** emitted into `llama-swap-config.yaml` unless the user sets a per-model `customCmd` or switches the model to a `CustomBackend`.

### Variant selection

A model-specific variant must exist or its route is omitted. Auto first tries the installed preference in `settings.preferredVariants`. The [resolver](../../src-tauri/src/backends.rs) then ranks the highest driver-compatible CUDA build, Vulkan, CPU, other builds and finally unconfirmed CUDA builds. Variant ID breaks ties. This ranking does not verify Vulkan, ROCm or SYCL support. The UI reports missing preferences and can run a bounded help/version probe. The local inventory is available before remote release metadata. A successful launch probe does not establish inference compatibility.

### Configuration drafts

[ModelsView](../../src/components/ModelsView.tsx) applies a Quick Setup profile to a draft without pinning the installed variant (leaving `Auto` intact). Saving records the context, GPU offload/fit mode, KV cache preset (`q8_0`/`q4_0`), optional vision projector (`--mmproj`), parallel slots, TTL, and concurrency in the model override. [Memory accounting](../../src/lib/advisor/memory.ts) uses GGUF attention geometry, file and projector bytes, an estimated buffer and recurrent allowance, and a fallback of 128 KiB per token. Auto context is illustrated at up to 8192 tokens. [Quick setup](../../src/lib/advisor/plan.ts) compares context and cache candidates against free RAM and one GPU with headroom. It suggests Exclusive above 80% of that budget. Current load can include the selected model. Combined device placement, sliding windows and runtime allocations remain approximate.

The [GGUF directory reader](../../src-tauri/src/capabilities/tensors.rs) records physical storage separately from theoretical active parameters. Partial metadata falls back to architecture estimates. [Hardware tests](../../src-tauri/src/advisor.rs) run only on request, resolve the installed llama.cpp utility beside the registered server and accept bounded, typed inputs. Benchmark runs short isolated llama-bench workloads for threads, attention, cache and eligible expert placement or loading options. Only baseline runs calibrate predictions. [Placement and calibration](../../src/lib/advisor/placement.ts) separate hardware, runtime and workload classes and shrink sparse samples toward the uncalibrated estimate. The first prompt and generation samples can include warm-up effects and are not a cold disk measurement. Results are cached in the webview by file path, size, CPU, GPU, build, cache and thread count. Running a benchmark never starts a router or changes saved settings; applying a row updates the draft.

## Local Model Scanning & Model ID Stability

`scan_local_models` (`src-tauri/src/inventory.rs`) walks `settings.models_dir` followed by `settings.extra_model_dirs` (`max_depth(6)`, `follow_links(false)`), skipping partial downloads and private `.tonic-` staging directories. File metadata, GGUF memory headers, and sibling `mmproj*.gguf` projector pairings (matched by filename prefix or single-family directory) are cached for up to 60 seconds. Overrides and backend availability are resolved on each read. Explicit refresh, library path changes, download completion and deletion refresh discovery. Duplicate IDs are logged.


| Detected format | Matching rule | Default backend | Default task |
| --- | --- | --- | --- |
| GGUF | `*.gguf` (skips filenames containing `mmproj`) | `audio.cpp` when `audiocpp.model_spec.*` metadata or audio.cpp family name is present; `stable-diffusion.cpp` for `flux`/`sdxl`/`sd3`/`stable-diffusion`; otherwise `llama.cpp` | `tts`, `stt`, `audio`, `image`, `embed`, `vision`, or `chat` |
| Basalt | `*.basalt` (single-file packs or `-01.basalt` entry point for multi-part packs; secondary `-02.basalt`+ parts are grouped under part 1) | `basalt-ampere` | `chat` |
| Whisper GGML | `*.bin` containing `ggml` or `whisper`, size >= 10 MB | `whisper.cpp` | `stt` |
| Sherpa-ONNX directory | Folder containing `*.onnx` and `tokens.txt` (deduplicated per folder) | `sherpa-onnx` | `stt` |
| Safetensors (`audio.cpp`) directory | Folder containing `config.json` with a supported `audio.cpp` `model_type` (e.g. `qwen3_tts`, `qwen3_asr`) and `*.safetensors` (ancestors deduplicated so nested `speech_tokenizer/` is not split) | `audio.cpp` | `tts` or `stt` |

### Cross-Boundary Contract: Derived Model IDs

Each scanned model's `id` is derived from `sanitize_model_id(stem_or_folder_name)` (keeping `[A-Za-z0-9._-]`, replacing other characters with `-`, trimming leading/trailing `-`) and deduplicated first-seen across scan directories.

- `models.json` (`AppState::model_overrides`) is keyed by this `id`.
- `llama-swap-config.yaml` exposes each model to OpenAI clients and `ChatView` under this `id`.
- Saved chats (`chats/<id>.json`) store `modelId` referencing this `id`.

Changing `sanitize_model_id` or how stems/folders map to IDs will orphan existing per-model overrides and saved chat model selections unless a migration is added.

## Model browser recommendations

[Browser ranking](../../src/lib/advisor/browser.ts) compares complete GGUF variants for llama.cpp. It uses the shared memory estimator with F16 KV, a selected context and an optional largest projector. Mixed filename families intentionally fall back to generic geometry. Incomplete splits cannot win or start downloads. The inventory exposes only the first part after all parts arrive. The delete confirmation covers the full set.

The browser models an idle machine with one dedicated GPU and reserve, and shows live pressure separately. [Hardware profiles](../../src/lib/hardware.ts) approximate bandwidth. Windows uses NVIDIA telemetry first, then DXGI dedicated memory and finally WMI. Unknown active expert counts lower confidence. Speed intervals are heuristics. The latest successful optional benchmark supplies a bounded local correction for matching hardware, offload and architecture classes. These scores compare hardware suitability and quantization fidelity, and do not assess task quality across model families.

Run `pnpm test:browser` on Node 22.13+ for synthetic hardware and ranking tests.

## Hugging Face Integration & Zero-Duplicate Dirs

- `detect_existing_model_dirs` probes common local caches (`~/.cache/huggingface/hub`, `~/.lmstudio/models`, `%LOCALAPPDATA%\lemonade_server`) so users can add them to `extra_model_dirs` without copying weights.
- Optional `settings.hf_token` is sent as Bearer auth for Hugging Face search, model detail, and gated file downloads, and validated via `/api/whoami-v2`.

## Download and activation rules

1. Check both repository inference and `is_downloadable_hf_file` in [models.rs](../../src-tauri/src/models.rs). Catalog support alone does not make a file eligible. Preserve nested repository paths beneath the author__repo folder.
2. Reserve the operation ID and destination with [downloads.rs](../../src-tauri/src/downloads.rs). Hold the reservation through activation. Duplicate IDs or case-folded destination paths conflict. Cancellation interrupts network waits. Each wait has a 60-second deadline. Reject empty downloads and mismatches against known byte counts.
3. Extract into a unique staging directory. [archives.rs](../../src-tauri/src/archives.rs) checks cancellation between tar entries and during ZIP file reads. Validate the executable or required model files before activating. Keep staging directories out of discovery.
4. [Activation](../../src-tauri/src/persistence.rs) moves the previous directory aside until replacement and the commit callback succeed. Backend installation commits the registry here. On failure it attempts restoration. Preserve any reported recovery path. Router synchronization happens afterward, outside the rollback boundary.
5. Invalidate discovery after model changes and clear affected capability entries after runtime changes. A successful transfer alone does not mean activation succeeded.

## Safe removal and replacement

[Deletion](../../src-tauri/src/models.rs) rescans and matches both model ID and path. Reject configured roots, their ancestors, linked targets and paths outside the source root. Use the Recycle Bin. Show the path and folder scope in the confirmation.

Sherpa and `audio.cpp` Safetensors bundles record relative file names and lengths in `.tonic-managed` when downloaded by Tonic. Verify that manifest before replacement or removal. It cannot detect same-size edits. Unmanaged folders cannot be replaced automatically. Their deletion check allows only expected model/config/tokenizer files. Refer mixed folders to Explorer.
