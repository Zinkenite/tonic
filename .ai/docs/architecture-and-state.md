# Architecture, IPC & State

Rust owns durable application state, upstream downloads and process management. React calls application commands through `src/api.ts`. Native window controls and plugin dialogs use Tauri APIs directly.

## Tauri IPC Contract

- **Field casing:** Rust structs use `#[serde(rename_all = "camelCase")]` so serialized JSON matches TypeScript camelCase interfaces in `src/types.ts`. Tauri command parameter names in Rust (`snake_case`) are invoked from JS as `camelCase` keys (for example `force_refresh` -> `{ forceRefresh }`).
- **Adding or changing a command:** Update the Rust handler and `tauri::generate_handler![...]` in `src-tauri/src/lib.rs`, the TypeScript types in `src/types.ts`, and the wrapper method in `src/api.ts` together.
- **Events**: `download-progress` comes from backend and model transfers. The IPC wrapper in `lib.rs` reports cancellation and errors, excluding duplicate reservations. Refresh affected lists on `done`. See [downloads](backends-and-models.md). `app-update-state` comes from [updater.rs](../../src-tauri/src/updater.rs) for GitHub Releases update checks, signed installer downloads, and pre-restart staging (which cancels active transfers and chat streams, stops the in-process MCP server, detaches logs and stops only a session-only child before NSIS runs). `tonic-state-changed` notifies the UI to refresh when the opt-in in-process [MCP server](../../src-tauri/src/mcp.rs) (loopback Streamable HTTP, active only while Tonic is open) mutates settings, model overrides, or router state.
- [Router logs](../../src-tauri/src/llama_swap/logs.rs) consumes the HTTP proxy and upstream streams for both managed and external routers. The launcher uses null standard streams so the router can outlive the UI. The log buffer retains 500 lines. See [routing](llama-swap-routing.md) for ownership and [chat](chat-and-capabilities.md) for stream events.

## Execution and consistency

- [AppState](../../src-tauri/src/state.rs) clones share the same state through an Arc. Move expensive synchronous scans, file operations and hardware queries onto blocking workers. Copy inputs under short locks and release standard mutex guards before awaiting I/O.
- Startup schedules config synchronization before optional router startup. The config writer mutex serializes YAML generation and replacement. The separate async lifecycle mutex serializes router transitions. Both are process-local.
- [Persistence](../../src-tauri/src/persistence.rs) flushes a unique temporary file beside the destination before replacing JSON or YAML. Registry and settings updates preserve the previous JSON in a sibling .bak file. On load failure, Tonic attempts to preserve the bad file, logs a warning and uses the backup or defaults. Chat files have no backup.
- Use AppState::update for staged JSON mutations. A subsequent router sync can fail after a change was saved. Surface the error and retry synchronization without repeating destructive work.

## Persisted State & On-Disk Layout

`AppState` (`src-tauri/src/state.rs`) is initialized once at startup and managed by Tauri. Default storage locations are listed below.

| Location | Contents | Notes |
| --- | --- | --- |
| `%APPDATA%\Tonic` (`dirs::config_dir()/Tonic`) | `settings.json`, `models.json`, `installed_backends.json`, `custom_backends.json`, `llama-swap-config.yaml`, `chats/<id>.json` | JSON files hold settings, overrides, backend registrations and conversations. YAML is generated output and manual changes can be overwritten. |
| `%LOCALAPPDATA%\Tonic\backends` (default `settings.backends_dir`) | `<backend_id>/<variant_id>/...` | Extracted upstream server binaries and companion DLLs. |
| `%LOCALAPPDATA%\Tonic\adapters` | `tonic-sherpa.exe` | [Provisioned on demand](../../src-tauri/src/adapters.rs). A versioned subdirectory may be used if the prior binary is locked. |
| `%USERPROFILE%\.tonic\models` (default `settings.models_dir`) | `<repo_author>__<repo_name>/<file>` | Default destination for Hugging Face downloads. Scanned together with `settings.extra_model_dirs`. |

### Important Storage Invariants

- **`installed_backends.json` keys:** Keyed by `<backend_id>:<variant_id>` (`backends::variant_key`).
- **`models.json` keys:** Keyed by the sanitized model ID produced by `models::sanitize_model_id` (see [Backends & Model Scanning](backends-and-models.md)).
- [Conversation persistence and indexing](chat-and-capabilities.md) covers chat file access.

## Frontend Runtime Conventions

- **Frameless window & UI system:** Visual tokens, frameless `TopBar` chrome, shared primitives (`Select`, `ConfirmDialog`), and UX quality standards live in [UI Style & Quality Standards](ui-style-and-quality.md).

- **Tab-aware polling:** `src/App.tsx` polls `getRouterStatus` every 2.5s on Monitor (5s elsewhere) and `getSystemSnapshot` every 2.5s on Monitor (20s elsewhere). Polls skip hidden windows and overlapping requests. Snapshot work runs on blocking workers with a one-second shared cache. Full process refreshes are spaced about five seconds apart and disk capacity is cached per model path for one minute.
- **Window capabilities:** `src-tauri/capabilities/default.json` grants window drag/minimize/maximize/close, `dialog:default`, and `opener:default` permissions for the `main` window.

## Hardware & Process Monitoring

`src-tauri/src/monitor.rs` collects CPU, RAM, disk usage for `models_dir`'s mount point, GPU metrics, and running local AI processes:

- **GPU telemetry:** Uses a persistent NVML handle in `nvidia.rs` with `nvidia-smi` fallback (live VRAM, utilization, temperature). If unavailable, falls back to a one-time WMI PowerShell query (`CREATE_NO_WINDOW`).
- **Process termination guard:** `kill_inference_process` refuses to terminate any PID whose process name does not match `INFERENCE_KEYWORDS` in `src-tauri/src/monitor.rs`. Matching uses substrings. Review potential false matches before expanding termination eligibility.

## Optional performance checks

Run these separately from routine tests. The first uses temporary synthetic data. The second samples real hardware and may invoke fallback utilities.

```powershell
cargo test --manifest-path src-tauri/Cargo.toml --release --lib library_and_history_timing -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml --release --lib telemetry_timing -- --ignored --nocapture
```

Compare cold and warm runs under similar load. These [measurements](../../src-tauri/src/regression_tests.rs) exclude desktop idle cost and inference throughput. Test live routing separately with a disposable configuration and compatible model.
