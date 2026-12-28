# llama-swap Routing & Lifecycle

Tonic delegates model loading, hot-swapping, and OpenAI-compatible HTTP routing to `llama-swap` (`src-tauri/src/llama_swap.rs`). Tonic's job is to keep `llama-swap-config.yaml` accurate and manage the router process cleanly.

## Binary Discovery Order

`detect_llama_swap_binary` resolves the `llama-swap` executable in this exact order:

1. Explicit `settings.llama_swap_path` (if non-empty and exists on disk).
2. The shared [binary resolver](../../src-tauri/src/backends.rs) tries an existing installed executable for the llama-swap backend, then a matching custom backend.
3. `llama-swap` on system `PATH` (`which::which`).
4. Windows WinGet installation paths (`%LOCALAPPDATA%\Microsoft\WinGet\Packages\mostlygeek.llama-swap*\llama-swap.exe` and `WinGet\Links\llama-swap.exe`).

## Process Lifecycle: Managed vs. External

- **Starting:** Start and stop are serialized by the lifecycle mutex. The start IPC defaults to `ensure_router_running`, which reuses a running instance. Explicit restart passes `restart: true`. Startup synchronizes the configuration even when automatic launch is off. `autoStartRouter` calls `ensure_router_running` when the UI opens (reusing an already-running Windows-startup or external instance). A fresh start regenerates `llama-swap-config.yaml`, stops any existing Tonic-managed child, and spawns:
  `llama-swap --config <config_yaml_path> --watch-config --listen <host>:<port>`
  with `CREATE_NO_WINDOW` on Windows and null standard streams. Tonic attaches to the HTTP log streams for all routers and polls API readiness with a 15-second deadline.
- **Auto-start and shutdown.** Independent operation (`sessionOnly: false`) is the default: the router survives window close and UI updates. `sessionOnly: true` stops only a child launched by Tonic in the current session on normal exit; routers already running before Tonic opened (including Windows-startup instances) stay external and are never stopped on exit. `autoStartRouter` and `startRouterOnWindowsStartup` are independent auto-start toggles. Tonic reuses reachable routers on startup, chat and manual load. An existing independent process is external after reopening Tonic.
- **Windows Startup apps:** When `settings.start_router_on_windows_startup` is enabled, `save_settings` registers `TonicLlamaSwap` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` pointing to `"<tonic.exe>" --start-router` (and removes it when disabled). At Windows sign-in, `tonic.exe --start-router` (`run_start_router_detached` in `src-tauri/src/llama_swap.rs`) regenerates `llama-swap-config.yaml` and spawns `llama-swap` with `CREATE_NO_WINDOW` (never `DETACHED_PROCESS`, which overrides `CREATE_NO_WINDOW` on Windows and causes child console tools such as `llama-swap`'s `nvidia-smi` monitor to open visible terminal windows) without opening Tonic's UI; opening Tonic later detects it as an external router (`managedByTonic: false`).
- **External router detection & log streaming:** `get_router_status` probes `http://<host>:<port>/running` (900 ms timeout). If `llama-swap` responds there but Tonic holds no live `router_child`, `running` is `true` and `managedByTonic` is `false`. Tonic then automatically attaches HTTP log streams ([sync_external_log_stream](../../src-tauri/src/llama_swap/logs.rs)) to `/logs/stream/proxy` (falling back to `/logs/stream`) and `/logs/stream/upstream` so Monitor -> Live Logs displays buffered and live logs even for externally started or Windows-startup `llama-swap` instances.
- **Stopping:** `stop_router` only kills a Tonic-managed child process. If an external `llama-swap` is running on the configured port, `stop_router` returns an error directing the user to Monitor -> Processes (or the external terminal) instead of killing an unmanaged process automatically.

## Config Generation & Hot Reloading

`llama-swap-config.yaml` (in `%APPDATA%\Tonic\`) is regenerated on startup and whenever settings, custom backends, installed/uninstalled backends, model overrides, deleted models, or downloaded models change.

- **Avoid spurious reloads:** `write_config_yaml_if_changed` serializes writers, compares the newly built YAML against the existing file, atomically replaces changed content and skips writing when identical. Because `llama-swap` runs with `--watch-config`, rewriting identical content would unnecessarily trigger a group reload.
- **Command resolution per model (`build_models_and_groups`):**
  1. If `model.custom_cmd` is non-empty, it is emitted verbatim (`checkEndpoint: None`).
  2. Otherwise, if `model.backend_id` matches a `CustomBackend`, `args_template` is expanded (`{model}` -> quoted file path, `{port}` -> `${PORT}`), plus `extra_args`.
  3. Otherwise, the installed catalog binary is resolved and formatted per backend (`llama.cpp` / `ik_llama.cpp`, `rustingstrata`, `betelgeuse`, `whisper.cpp`, `sherpa-onnx`, `audio.cpp`, `stable-diffusion.cpp`). `llama.cpp` / `ik_llama.cpp` probe the installed binary's `--help` once (cached by path, size, and mtime) to safely emit `--fit on` (when GPU offload is on Auto and supported), Flash Attention + KV cache quantization (`-fa on -ctk <preset> -ctv <preset>`), and auto-paired or overridden `--mmproj "<path>"` without duplicating flags already present in `extra_args`; `--embedding` is appended when `task == "embed"`. `rustingstrata` runs headless via `serve --addr 127.0.0.1:${PORT} --model "<path>"` with `--no-webui` (unless `enableWebui` is toggled on, exposing `/upstream/<id>/`), `--gpu` (or `--fast-cpu` when GPU layers is `0`), optional `--backend` (`cuda`/`vulkan`/`hip`), `--parallel`, `--ctx`, `--kv` (`q8`/`q4`/`q2`), `--kv-host all`, `--vram-margin`, `--mtp`, `--ple-rows`, `--arena`, and `--mmproj` (`none` when disabled), checking `/health`. `betelgeuse` runs `bel-server.exe --host 127.0.0.1 --port ${PORT} -m "<path>"` with `--no-webui` (unless `enableDashboard` is toggled on, exposing `/upstream/<id>/betelgeuse`), ports Betelgeuse's native VRAM/core auto-allocator (computing `--moe-cache-mib`, `-t`, `--ple`, and auto-paired DFlash-2/SoloSpec drafts), emits `--fit off` on Qwen4 Fast/BasinKV profiles so `--fit on` never conflicts with manual MoE placement, supports `-ctk nvfp4 -ctv nvfp4 --kv-host-mib` and `--glimmer-mode`, and checks `/health`. `audio.cpp` runs `audiocpp_server.exe --host 127.0.0.1 --port ${PORT} --backend <compute> --model "<path>" --family <family> --model-id "<id>" --task <audio_task>` plus optional voice/instruct/language/reference/thread defaults and checks `/health` (models without a detected or overridden family are omitted). Sherpa uses the proxy described below.
  4. Models whose backend is not installed or not routable (without `custom_cmd`) are omitted from `models:` in YAML.
- **Startup preloading (`hooks.on_startup.preload`):** Routable models with `ModelOverride.preload_on_start: true` are emitted under `hooks.on_startup.preload` so `llama-swap` warms them automatically on startup (including headless Windows sign-in via `--start-router`). Setting `ttlSecs: 0` disables idle eviction. Explicit unloads and group swaps can still remove a model.
- **On-demand loading & reload races (`load_model`):**
  - Manual loads use the configured health path and verify ready state in /running. Routes without a specific check may use 404 or 426 only when independently confirmed ready. Polls use bounded backoff within 195 seconds. Cancelling stops the client wait and leaves llama-swap in control.
  - LLM parallelSlots generates --parallel. Profiles only modify the draft until saved. The UI provides estimates without automatically evicting or rescheduling models.

## Isolated router smoke test

Run this from the repository root in PowerShell with llama-swap on PATH. If installed elsewhere, set `TONIC_TEST_ROUTER` to the full executable path instead.

```powershell
$env:TONIC_TEST_ROUTER = (Get-Command llama-swap.exe -ErrorAction Stop).Source
cargo test --manifest-path src-tauri/Cargo.toml --lib isolated_router_lifetime -- --ignored --nocapture
```

The [test](../../src-tauri/src/regression_tests.rs) starts a separate router on a temporary loopback port with a disposable configuration. It checks that independent cleanup leaves the API reachable, then uses session-only cleanup to stop the child. It does not load weights or exercise Windows sign-in.

## Sherpa proxy

The [desktop entry point](../../src-tauri/src/main.rs) rejects the obsolete `--sherpa-proxy` invocation. Open Tonic once to regenerate older configurations. Keep the adapter executable independent of the UI process.

- **Launch and ownership.** The [router command builder](../../src-tauri/src/llama_swap.rs) emits an absolute path to the standalone `tonic-sherpa.exe`. The [build script](../../src-tauri/build.rs) embeds the independently compiled adapter for installed and portable builds. [Adapter provisioning](../../src-tauri/src/adapters.rs) installs it under `%LOCALAPPDATA%\Tonic\adapters` when generating a Sherpa route. The [adapter](../../src-tauri/adapters/tonic-sherpa/src/main.rs) launches the offline WebSocket server, prepends extra DLL directories to PATH and uses a Windows Job Object to manage the child.
- **Runtime selection.** Respect explicit thread and provider flags. Defaults include `--num-work-threads=1`. Automatic CUDA selection requires a CUDA variant and resolvable cuBLAS Lt and cuDNN 9 DLLs. Otherwise the default is CPU.
- **Readiness.** The listening message on stderr latches readiness. A TCP check can establish readiness before that message arrives. Health requests return 503 while loading and 200 once ready.
- **Requests.** The proxy accepts WAV uploads at `/v1/audio/transcriptions` and forwards WebSocket upgrades. Four connections may run concurrently. Excess connections are dropped. The 180-second deadline covers the entire connection, including upgraded streams.

## Concurrency Groups

`build_groups_map` partitions routable models into `llama-swap` `groups` using global `settings.concurrency_mode` (`single` | `byTask` | `concurrent`) and per-model `ModelOverride.concurrency` (`auto` | `coexist` | `exclusive`). Every model belongs to at most one group:

| Per-model override | Global mode | Group emitted | `swap` | `exclusive` | `persistent` |
| --- | --- | --- | --- | --- | --- |
| `coexist` | any | `pinned` | `false` | `false` | `true` |
| `exclusive` | any | `exclusive` | `true` | `true` | `false` |
| `auto` | `single` | *(ungrouped — llama-swap default)* | — | — | — |
| `auto` | `concurrent` | `concurrent` | `false` | `false` | `false` |
| `auto` | `byTask` | `chat` (includes `vision`), `tts`, `stt`, `audio`, `image`, `other` | `true` | `false` | `false` |
| `auto` | `byTask` | `embed` | `false` | `false` | `false` |

Unit tests in `src-tauri/src/llama_swap.rs` cover these group-partitioning rules, transient reload detection, and `write_text_if_changed`.
