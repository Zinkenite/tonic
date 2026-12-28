use crate::backends;
use crate::capabilities;
use crate::llama_swap;
use crate::models;
use crate::monitor;
use crate::state::{AppState, DownloadProgressEvent, ModelOverride};
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerStatus {
    pub running: bool,
    pub enabled: bool,
    pub port: u16,
    pub endpoint_url: String,
    pub requires_auth: bool,
    pub error: Option<String>,
}

#[derive(Default)]
struct McpRuntimeInner {
    port: Option<u16>,
    token: String,
    shutdown: Option<CancellationToken>,
    task: Option<tokio::task::JoinHandle<()>>,
    last_error: Option<String>,
}

#[derive(Default)]
pub struct McpRuntime {
    inner: tokio::sync::Mutex<McpRuntimeInner>,
}

#[derive(Clone)]
struct McpContext {
    state: AppState,
    app: Option<AppHandle>,
    token: String,
    session_id: String,
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Option<Value>,
}

fn endpoint_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/mcp")
}

pub async fn get_status(state: &AppState) -> McpServerStatus {
    let (enabled, configured_port, token) = state
        .settings
        .lock()
        .map(|s| (s.mcp_enabled, s.mcp_port, s.mcp_token.clone()))
        .unwrap_or((false, 18080, String::new()));

    let inner = state.mcp.inner.lock().await;
    let running = inner
        .task
        .as_ref()
        .map(|t| !t.is_finished())
        .unwrap_or(false);
    let port = inner.port.unwrap_or(configured_port);
    McpServerStatus {
        running,
        enabled,
        port,
        endpoint_url: endpoint_url(port),
        requires_auth: !token.trim().is_empty(),
        error: inner.last_error.clone(),
    }
}

pub async fn stop_server(state: &AppState) {
    let mut inner = state.mcp.inner.lock().await;
    if let Some(shutdown) = inner.shutdown.take() {
        shutdown.cancel();
    }
    if let Some(task) = inner.task.take() {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), task).await;
    }
    inner.port = None;
}

pub async fn sync_server(app: &AppHandle, state: &AppState) -> McpServerStatus {
    let (enabled, port, token) = state
        .settings
        .lock()
        .map(|s| (s.mcp_enabled, s.mcp_port, s.mcp_token.trim().to_string()))
        .unwrap_or((false, 18080, String::new()));

    let mut inner = state.mcp.inner.lock().await;

    if !enabled {
        if let Some(shutdown) = inner.shutdown.take() {
            shutdown.cancel();
        }
        if let Some(task) = inner.task.take() {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), task).await;
        }
        inner.port = None;
        inner.token.clear();
        inner.last_error = None;
        return McpServerStatus {
            running: false,
            enabled: false,
            port,
            endpoint_url: endpoint_url(port),
            requires_auth: !token.is_empty(),
            error: None,
        };
    }

    let already_running = inner
        .task
        .as_ref()
        .map(|t| !t.is_finished())
        .unwrap_or(false);
    if already_running && inner.port == Some(port) && inner.token == token {
        return McpServerStatus {
            running: true,
            enabled: true,
            port,
            endpoint_url: endpoint_url(port),
            requires_auth: !token.is_empty(),
            error: None,
        };
    }

    if let Some(shutdown) = inner.shutdown.take() {
        shutdown.cancel();
    }
    if let Some(task) = inner.task.take() {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), task).await;
    }
    inner.port = None;

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    match TcpListener::bind(addr).await {
        Ok(listener) => {
            let shutdown = CancellationToken::new();
            let shutdown_signal = shutdown.clone();
            let ctx = Arc::new(McpContext {
                state: state.clone(),
                app: Some(app.clone()),
                token: token.clone(),
                session_id: uuid::Uuid::new_v4().to_string(),
            });
            let router = build_router(ctx);
            let task = tokio::spawn(async move {
                let _ = axum::serve(listener, router)
                    .with_graceful_shutdown(async move {
                        shutdown_signal.cancelled().await;
                    })
                    .await;
            });

            inner.port = Some(port);
            inner.token = token.clone();
            inner.shutdown = Some(shutdown);
            inner.task = Some(task);
            inner.last_error = None;

            let line = state.push_log(
                "info",
                format!("MCP server listening on {}", endpoint_url(port)),
            );
            let _ = app.emit("router-log", line);

            McpServerStatus {
                running: true,
                enabled: true,
                port,
                endpoint_url: endpoint_url(port),
                requires_auth: !token.is_empty(),
                error: None,
            }
        }
        Err(err) => {
            let msg = format!("Failed to bind MCP server on 127.0.0.1:{port}: {err}");
            inner.last_error = Some(msg.clone());
            let line = state.push_log("error", msg.clone());
            let _ = app.emit("router-log", line);

            McpServerStatus {
                running: false,
                enabled: true,
                port,
                endpoint_url: endpoint_url(port),
                requires_auth: !token.is_empty(),
                error: Some(msg),
            }
        }
    }
}

fn build_router(ctx: Arc<McpContext>) -> Router {
    Router::new()
        .route(
            "/mcp",
            post(handle_mcp_post)
                .get(handle_mcp_get)
                .delete(handle_mcp_delete),
        )
        .with_state(ctx)
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        trimmed.split(':').next().unwrap_or("")
    };
    matches!(
        host_only.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

fn is_allowed_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    if trimmed.eq_ignore_ascii_case("null") {
        return true;
    }
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or("");
    let authority = without_scheme.split('/').next().unwrap_or("");
    is_loopback_host(authority)
}

fn validate_security(headers: &HeaderMap, expected_token: &str) -> Result<(), Response> {
    if let Some(host_val) = headers.get(header::HOST) {
        let host_str = host_val.to_str().unwrap_or("");
        if !is_loopback_host(host_str) {
            return Err((
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "Forbidden Host header" })),
            )
                .into_response());
        }
    }

    if let Some(origin_val) = headers.get(header::ORIGIN) {
        let origin_str = origin_val.to_str().unwrap_or("");
        if !is_allowed_origin(origin_str) {
            return Err((
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "Forbidden Origin header" })),
            )
                .into_response());
        }
    }

    if !expected_token.is_empty() {
        let auth = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(str::trim);
        if auth != Some(expected_token) {
            return Err((
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": "Invalid or missing Bearer token" })),
            )
                .into_response());
        }
    }

    Ok(())
}

async fn handle_mcp_get(State(ctx): State<Arc<McpContext>>, headers: HeaderMap) -> Response {
    if let Err(resp) = validate_security(&headers, &ctx.token) {
        return resp;
    }
    let mut resp = StatusCode::METHOD_NOT_ALLOWED.into_response();
    resp.headers_mut()
        .insert(header::ALLOW, HeaderValue::from_static("POST, DELETE"));
    resp
}

async fn handle_mcp_delete(State(ctx): State<Arc<McpContext>>, headers: HeaderMap) -> Response {
    if let Err(resp) = validate_security(&headers, &ctx.token) {
        return resp;
    }
    StatusCode::NO_CONTENT.into_response()
}

async fn handle_mcp_post(
    State(ctx): State<Arc<McpContext>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = validate_security(&headers, &ctx.token) {
        return resp;
    }

    let req: JsonRpcRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(jsonrpc_error(
                    Value::Null,
                    -32700,
                    format!("Parse error: {err}"),
                )),
            )
                .into_response();
        }
    };

    // JSON-RPC notifications have no id -> return 202 Accepted
    let Some(id) = req.id else {
        return StatusCode::ACCEPTED.into_response();
    };

    let response_body = match req.method.as_str() {
        "initialize" => handle_initialize(id, req.params),
        "ping" => jsonrpc_result(id, json!({})),
        "tools/list" => jsonrpc_result(id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(&ctx, id, req.params).await,
        "resources/list" => jsonrpc_result(id, json!({ "resources": resource_definitions() })),
        "resources/read" => handle_resource_read(&ctx, id, req.params).await,
        other => jsonrpc_error(id, -32601, format!("Method not found: {other}")),
    };

    let mut resp = (StatusCode::OK, Json(response_body)).into_response();
    if let Ok(val) = HeaderValue::from_str(&ctx.session_id) {
        resp.headers_mut().insert("mcp-session-id", val);
    }
    resp
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn handle_initialize(id: Value, params: Option<Value>) -> Value {
    let requested = params
        .as_ref()
        .and_then(|p| p.get("protocolVersion"))
        .and_then(|v| v.as_str());
    let protocol_version = match requested {
        Some(v) if SUPPORTED_PROTOCOL_VERSIONS.contains(&v) => v,
        _ => DEFAULT_PROTOCOL_VERSION,
    };

    jsonrpc_result(
        id,
        json!({
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": {},
                "resources": {}
            },
            "serverInfo": {
                "name": "tonic",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": "Tonic local AI model and llama-swap control plane. Inspect hardware/models/backends, debug generated llama-swap YAML and logs, tune model overrides, benchmark inference, and install models or backends."
        }),
    )
}

fn resource_definitions() -> Value {
    json!([
        {
            "uri": "tonic://status",
            "name": "Router Status",
            "description": "Live llama-swap router status, endpoint URL, and currently loaded models.",
            "mimeType": "application/json"
        },
        {
            "uri": "tonic://models",
            "name": "Local Models",
            "description": "Scanned local models with GGUF geometry, mmproj pairings, backend availability, and overrides.",
            "mimeType": "application/json"
        },
        {
            "uri": "tonic://backends",
            "name": "Backends",
            "description": "Local backend catalog, installed variants, and custom backends.",
            "mimeType": "application/json"
        },
        {
            "uri": "tonic://hardware",
            "name": "Hardware Snapshot",
            "description": "CPU, RAM, GPU VRAM/utilization/CUDA, disk storage, and running inference processes.",
            "mimeType": "application/json"
        },
        {
            "uri": "tonic://config/llama-swap.yaml",
            "name": "Generated llama-swap Config",
            "description": "The generated llama-swap-config.yaml routing configuration.",
            "mimeType": "text/yaml"
        }
    ])
}

async fn handle_resource_read(ctx: &McpContext, id: Value, params: Option<Value>) -> Value {
    let uri = params
        .as_ref()
        .and_then(|p| p.get("uri"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let result: Result<(String, &str), String> = match uri {
        "tonic://status" => {
            let status = llama_swap::get_router_status(&ctx.state).await;
            serde_json::to_string_pretty(&status)
                .map(|s| (s, "application/json"))
                .map_err(|e| e.to_string())
        }
        "tonic://models" => {
            let st = ctx.state.clone();
            match tokio::task::spawn_blocking(move || models::scan_local_models(&st)).await {
                Ok(list) => serde_json::to_string_pretty(&list)
                    .map(|s| (s, "application/json"))
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            }
        }
        "tonic://backends" => {
            let payload = backends::list_backends(&ctx.state, false, true).await;
            serde_json::to_string_pretty(&payload)
                .map(|s| (s, "application/json"))
                .map_err(|e| e.to_string())
        }
        "tonic://hardware" => match monitor::collect_system_snapshot(&ctx.state).await {
            Ok(snap) => serde_json::to_string_pretty(&snap)
                .map(|s| (s, "application/json"))
                .map_err(|e| e.to_string()),
            Err(e) => Err(e),
        },
        "tonic://config/llama-swap.yaml" => {
            let st = ctx.state.clone();
            match tokio::task::spawn_blocking(move || llama_swap::build_config_yaml(&st)).await {
                Ok(Ok(yaml)) => Ok((yaml, "text/yaml")),
                Ok(Err(e)) => Err(e),
                Err(e) => Err(e.to_string()),
            }
        }
        other => Err(format!("Unknown resource URI: {other}")),
    };

    match result {
        Ok((text, mime)) => jsonrpc_result(
            id,
            json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": mime,
                    "text": text
                }]
            }),
        ),
        Err(err) => jsonrpc_error(id, -32602, err),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "get_system_snapshot",
            "description": "Get live CPU, RAM, GPU (VRAM, utilization, temp, power, CUDA), disk space, and running inference processes.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "get_router_status",
            "description": "Get llama-swap router status, endpoint URL, running models, binary path, version, and config path.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "get_router_logs",
            "description": "Read recent llama-swap proxy and upstream log lines from Tonic's live log buffer.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500, "description": "Maximum number of most recent log lines to return (default 100)." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "get_settings",
            "description": "Get Tonic application settings (secrets such as hfToken and mcpToken are redacted).",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "list_models",
            "description": "List local discovered models with GGUF memory metadata, mmproj pairings, backend availability, and overrides.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": { "type": "string", "description": "Optional filter by task (e.g. chat, vision, embed, audio, image)." },
                    "routableOnly": { "type": "boolean", "description": "If true, only return models that are currently routable in llama-swap." },
                    "favoritesOnly": { "type": "boolean", "description": "If true, only return favorited models." },
                    "forceRefresh": { "type": "boolean", "description": "If true, rescan model directories instead of using the 60s cache." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "get_model_config_yaml",
            "description": "Inspect the exact llama-swap YAML entry and launch command generated for a specific model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modelId": { "type": "string", "description": "Model ID from list_models." }
                },
                "required": ["modelId"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_model_capabilities",
            "description": "Inspect model capabilities (thinking/reasoning controls, vision, context length, default sampling) from GGUF headers and live /props if ready.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modelId": { "type": "string", "description": "Model ID from list_models." }
                },
                "required": ["modelId"],
                "additionalProperties": false
            }
        },
        {
            "name": "list_backends",
            "description": "List backend catalog, installed variants, runtime status, CLI capabilities, and custom backends.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "localOnly": { "type": "boolean", "description": "If true (default), skip remote GitHub release fetches and return local inventory immediately." },
                    "forceRefresh": { "type": "boolean", "description": "If true (and localOnly is false), bypass cached GitHub release metadata." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "probe_backend",
            "description": "Run a bounded --help/--version launch probe on an installed backend variant binary.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "backendId": { "type": "string", "description": "Backend ID (e.g. llama.cpp, ik_llama.cpp, rustingstrata, betelgeuse, llama-swap, whisper.cpp, sherpa-onnx)." },
                    "variantId": { "type": "string", "description": "Installed variant ID." }
                },
                "required": ["backendId", "variantId"],
                "additionalProperties": false
            }
        },
        {
            "name": "detect_existing_model_dirs",
            "description": "Detect common existing local model caches (LM Studio, Hugging Face Hub, Lemonade) that can be added to extraModelDirs.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "start_router",
            "description": "Ensure the llama-swap router is running (or restart it if restart=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "restart": { "type": "boolean", "description": "Force a fresh restart of Tonic-managed llama-swap." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "load_model",
            "description": "Load a routable model via llama-swap and wait until it reports ready.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modelId": { "type": "string", "description": "Model ID to load." }
                },
                "required": ["modelId"],
                "additionalProperties": false
            }
        },
        {
            "name": "unload_model",
            "description": "Unload a currently running model from llama-swap.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modelId": { "type": "string", "description": "Model ID to unload." }
                },
                "required": ["modelId"],
                "additionalProperties": false
            }
        },
        {
            "name": "unload_all_models",
            "description": "Unload all currently running models from llama-swap.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "test_model_inference",
            "description": "Run a benchmark inference prompt against a model via llama-swap and return reply, latency, prompt/generation timings, token counts, and tokens/sec.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modelId": { "type": "string", "description": "Model ID to test." },
                    "prompt": { "type": "string", "description": "Prompt text to send (default: 'Say hello in one short sentence.')." }
                },
                "required": ["modelId"],
                "additionalProperties": false
            }
        },
        {
            "name": "save_model_override",
            "description": "Partially update a model's configuration override (merged onto existing settings) and regenerate llama-swap-config.yaml.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modelId": { "type": "string", "description": "Model ID to configure." },
                    "favorite": { "type": "boolean" },
                    "backendId": { "type": ["string", "null"] },
                    "variantId": { "type": ["string", "null"] },
                    "parallelSlots": { "type": ["integer", "null"], "minimum": 1 },
                    "ctxSize": { "type": ["integer", "null"], "minimum": 256 },
                    "gpuLayers": { "type": ["integer", "null"] },
                    "gpuFitMode": { "type": ["string", "null"], "enum": ["auto", "off", null] },
                    "kvCachePreset": { "type": ["string", "null"], "enum": ["q8_0", "q4_0", null] },
                    "mmprojPath": { "type": ["string", "null"] },
                    "extraArgs": { "type": "string" },
                    "ttlSecs": { "type": ["integer", "null"], "minimum": 0 },
                    "customCmd": { "type": ["string", "null"] },
                    "task": { "type": ["string", "null"] },
                    "concurrency": { "type": ["string", "null"], "enum": ["auto", "coexist", "exclusive", null] },
                    "preloadOnStart": { "type": "boolean" }
                },
                "required": ["modelId"],
                "additionalProperties": false
            }
        },
        {
            "name": "save_settings",
            "description": "Partially update safe Tonic settings (concurrencyMode, defaultTtlSecs, extraModelDirs, preferredVariants, autoStartRouter, sessionOnly) and regenerate llama-swap-config.yaml.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "extraModelDirs": { "type": "array", "items": { "type": "string" } },
                    "defaultTtlSecs": { "type": "integer", "minimum": 0 },
                    "concurrencyMode": { "type": "string", "enum": ["single", "byTask", "concurrent"] },
                    "autoStartRouter": { "type": "boolean" },
                    "sessionOnly": { "type": "boolean" },
                    "preferredVariants": { "type": "object", "additionalProperties": { "type": "string" } }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "search_huggingface",
            "description": "Search Hugging Face for local-compatible models (GGUF, audio.cpp, Whisper, Sherpa-ONNX, etc.).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "formatFilter": { "type": "string", "description": "Optional filter: 'all', 'gguf', 'audiocpp', 'whisper', 'onnx' (default 'gguf')." },
                    "sort": { "type": "string", "description": "Sort key: 'downloads', 'likes', 'lastModified' (default 'downloads')." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Max results (default 15)." }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_hf_model_detail",
            "description": "Inspect a Hugging Face repository's downloadable files, exact byte sizes, and quantizations.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repoId": { "type": "string", "description": "Hugging Face repo ID (e.g. 'bartowski/Qwen_Qwen3-8B-GGUF')." }
                },
                "required": ["repoId"],
                "additionalProperties": false
            }
        },
        {
            "name": "start_model_download",
            "description": "Start downloading a Hugging Face model file in the background. Returns a downloadId immediately; poll get_download_status to track progress.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repoId": { "type": "string" },
                    "filename": { "type": "string" },
                    "expectedSize": { "type": "integer", "minimum": 0, "description": "Optional expected byte size from get_hf_model_detail." }
                },
                "required": ["repoId", "filename"],
                "additionalProperties": false
            }
        },
        {
            "name": "start_backend_install",
            "description": "Start downloading and installing a backend variant in the background. Returns a downloadId immediately; poll get_download_status to track progress.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "backendId": { "type": "string" },
                    "variantId": { "type": "string" }
                },
                "required": ["backendId", "variantId"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_download_status",
            "description": "Get progress and status for a specific downloadId or all tracked downloads in the current Tonic session.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "downloadId": { "type": "string", "description": "Optional downloadId returned by start_model_download or start_backend_install." }
                },
                "additionalProperties": false
            }
        },
        {
            "name": "cancel_download",
            "description": "Cancel an active model download or backend installation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "downloadId": { "type": "string" }
                },
                "required": ["downloadId"],
                "additionalProperties": false
            }
        }
    ])
}

async fn handle_tool_call(ctx: &McpContext, id: Value, params: Option<Value>) -> Value {
    let Some(params) = params else {
        return jsonrpc_error(id, -32602, "Missing params");
    };
    let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
        return jsonrpc_error(id, -32602, "Missing tool name");
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let outcome = dispatch_tool(ctx, name, &args).await;
    match outcome {
        Ok(val) => {
            let text = match val {
                Value::String(s) => s,
                other => serde_json::to_string_pretty(&other).unwrap_or_else(|_| other.to_string()),
            };
            jsonrpc_result(
                id,
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false
                }),
            )
        }
        Err(err) => jsonrpc_result(
            id,
            json!({
                "content": [{ "type": "text", "text": err }],
                "isError": true
            }),
        ),
    }
}

fn require_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Missing required string argument '{key}'"))
}

fn emit_state_changed(ctx: &McpContext, scope: &str) {
    if let Some(app) = &ctx.app {
        let _ = app.emit("tonic-state-changed", scope);
    }
}

async fn dispatch_tool(ctx: &McpContext, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "get_system_snapshot" => {
            let snap = monitor::collect_system_snapshot(&ctx.state).await?;
            serde_json::to_value(snap).map_err(|e| e.to_string())
        }
        "get_router_status" => {
            let status = llama_swap::get_router_status(&ctx.state).await;
            if let Some(app) = &ctx.app {
                llama_swap::sync_external_log_stream(app, &ctx.state, &status).await;
            }
            serde_json::to_value(status).map_err(|e| e.to_string())
        }
        "get_router_logs" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(100)
                .clamp(1, 500) as usize;
            let logs = ctx.state.logs.lock().map_err(|e| e.to_string())?;
            let skip = logs.len().saturating_sub(limit);
            let recent: Vec<_> = logs.iter().skip(skip).cloned().collect();
            serde_json::to_value(recent).map_err(|e| e.to_string())
        }
        "get_settings" => {
            let s = ctx
                .state
                .settings
                .lock()
                .map_err(|e| e.to_string())?
                .clone();
            let mut val = serde_json::to_value(&s).map_err(|e| e.to_string())?;
            if let Some(obj) = val.as_object_mut() {
                let has_hf = !s.hf_token.trim().is_empty();
                let has_mcp = !s.mcp_token.trim().is_empty();
                obj.remove("hfToken");
                obj.remove("mcpToken");
                obj.insert("hfTokenConfigured".into(), json!(has_hf));
                obj.insert("mcpTokenConfigured".into(), json!(has_mcp));
            }
            Ok(val)
        }
        "list_models" => {
            let task_filter = args
                .get("task")
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_lowercase());
            let routable_only = args
                .get("routableOnly")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let favorites_only = args
                .get("favoritesOnly")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let force_refresh = args
                .get("forceRefresh")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let st = ctx.state.clone();
            let mut list = tokio::task::spawn_blocking(move || {
                if force_refresh {
                    models::invalidate(&st);
                }
                models::scan_local_models(&st)
            })
            .await
            .map_err(|e| e.to_string())?;

            if let Some(task) = task_filter {
                list.retain(|m| m.task.eq_ignore_ascii_case(&task));
            }
            if routable_only {
                list.retain(|m| m.routable);
            }
            if favorites_only {
                list.retain(|m| m.favorite);
            }
            serde_json::to_value(list).map_err(|e| e.to_string())
        }
        "get_model_config_yaml" => {
            let model_id = require_str(args, "modelId")?.to_string();
            let st = ctx.state.clone();
            let yaml = tokio::task::spawn_blocking(move || {
                llama_swap::build_model_config_yaml(&st, &model_id)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(Value::String(yaml))
        }
        "get_model_capabilities" => {
            let model_id = require_str(args, "modelId")?;
            let caps = capabilities::get_model_capabilities(&ctx.state, model_id).await;
            serde_json::to_value(caps).map_err(|e| e.to_string())
        }
        "list_backends" => {
            let local_only = args
                .get("localOnly")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let force_refresh = args
                .get("forceRefresh")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let payload = backends::list_backends(&ctx.state, force_refresh, local_only).await;
            serde_json::to_value(payload).map_err(|e| e.to_string())
        }
        "probe_backend" => {
            let backend_id = require_str(args, "backendId")?;
            let variant_id = require_str(args, "variantId")?;
            let (path, _) = backends::find_installed_backend_binary_and_variant(
                &ctx.state,
                backend_id,
                Some(variant_id),
            )
            .ok_or("Missing installed executable")?;
            let mut cmd = tokio::process::Command::new(path);
            cmd.arg(if backend_id == "llama-swap" {
                "--version"
            } else {
                "--help"
            })
            .kill_on_drop(true)
            .stdin(std::process::Stdio::null());
            #[cfg(windows)]
            cmd.creation_flags(0x08000000);
            let output = tokio::time::timeout(std::time::Duration::from_secs(8), cmd.output())
                .await
                .map_err(|_| "Executable check timed out")?
                .map_err(|e| e.to_string())?;
            if !output.status.success() {
                return Err(format!(
                    "{backend_id} check returned {}. Check runtime dependencies or CLI support.",
                    output.status
                ));
            }
            Ok(Value::String(format!(
                "{backend_id} ({variant_id}) launched successfully. Model loading was not tested."
            )))
        }
        "detect_existing_model_dirs" => {
            let st = ctx.state.clone();
            let dirs = tokio::task::spawn_blocking(move || models::detect_existing_model_dirs(&st))
                .await
                .map_err(|e| e.to_string())?;
            serde_json::to_value(dirs).map_err(|e| e.to_string())
        }
        "start_router" => {
            let app = ctx
                .app
                .as_ref()
                .ok_or("Router launch requires an active Tonic app handle")?;
            let restart = args
                .get("restart")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let status = if restart {
                llama_swap::start_router(app, &ctx.state).await?
            } else {
                llama_swap::ensure_router_running(app, &ctx.state).await?
            };
            emit_state_changed(ctx, "router");
            serde_json::to_value(status).map_err(|e| e.to_string())
        }
        "load_model" => {
            let model_id = require_str(args, "modelId")?;
            let msg = llama_swap::load_model(&ctx.state, model_id).await?;
            emit_state_changed(ctx, "router");
            Ok(json!({ "modelId": model_id, "status": msg }))
        }
        "unload_model" => {
            let model_id = require_str(args, "modelId")?;
            llama_swap::unload_model(&ctx.state, model_id).await?;
            emit_state_changed(ctx, "router");
            Ok(json!({ "modelId": model_id, "unloaded": true }))
        }
        "unload_all_models" => {
            llama_swap::unload_all_models(&ctx.state).await?;
            emit_state_changed(ctx, "router");
            Ok(json!({ "unloadedAll": true }))
        }
        "test_model_inference" => {
            let model_id = require_str(args, "modelId")?;
            let prompt = args
                .get("prompt")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Say hello in one short sentence.");
            let res = llama_swap::test_model_inference(&ctx.state, model_id, prompt).await?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        "save_model_override" => {
            let model_id = require_str(args, "modelId")?.to_string();
            let args_clone = args.clone();
            let st = ctx.state.clone();
            let saved = tokio::task::spawn_blocking(move || -> Result<ModelOverride, String> {
                let mut ov = st
                    .model_overrides
                    .lock()
                    .map_err(|e| e.to_string())?
                    .get(&model_id)
                    .cloned()
                    .unwrap_or_else(|| ModelOverride {
                        id: model_id.clone(),
                        ..Default::default()
                    });
                apply_model_override_patch(&mut ov, &args_clone)?;
                if let Ok(mut cache) = st.model_capabilities_cache.lock() {
                    cache.remove(&model_id);
                }
                models::save_model_override(&st, ov.clone())?;
                Ok(ov)
            })
            .await
            .map_err(|e| e.to_string())??;
            emit_state_changed(ctx, "models");
            serde_json::to_value(saved).map_err(|e| e.to_string())
        }
        "save_settings" => {
            let args_clone = args.clone();
            let st = ctx.state.clone();
            tokio::task::spawn_blocking(move || -> Result<(), String> {
                st.update(&st.settings, "settings.json", |s| {
                    if let Some(arr) = args_clone.get("extraModelDirs").and_then(|v| v.as_array()) {
                        s.extra_model_dirs = arr
                            .iter()
                            .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                            .filter(|s| !s.is_empty())
                            .collect();
                    }
                    if let Some(ttl) = args_clone.get("defaultTtlSecs").and_then(|v| v.as_u64()) {
                        s.default_ttl_secs = ttl as u32;
                    }
                    if let Some(mode) = args_clone.get("concurrencyMode").and_then(|v| v.as_str()) {
                        if matches!(mode, "single" | "byTask" | "concurrent") {
                            s.concurrency_mode = mode.to_string();
                        }
                    }
                    if let Some(v) = args_clone.get("autoStartRouter").and_then(|v| v.as_bool()) {
                        s.auto_start_router = v;
                    }
                    if let Some(v) = args_clone.get("sessionOnly").and_then(|v| v.as_bool()) {
                        s.session_only = v;
                    }
                    if let Some(map) = args_clone
                        .get("preferredVariants")
                        .and_then(|v| v.as_object())
                    {
                        let mut next: HashMap<String, String> = HashMap::new();
                        for (k, v) in map {
                            if let Some(val) = v.as_str() {
                                next.insert(k.clone(), val.to_string());
                            }
                        }
                        s.preferred_variants = next;
                    }
                })?;
                st.model_capabilities_cache.lock().unwrap().clear();
                models::invalidate(&st);
                llama_swap::write_config_yaml(&st)?;
                Ok(())
            })
            .await
            .map_err(|e| e.to_string())??;
            emit_state_changed(ctx, "settings");
            Ok(json!({ "saved": true }))
        }
        "search_huggingface" => {
            let query = require_str(args, "query")?;
            let format_filter = args
                .get("formatFilter")
                .and_then(|v| v.as_str())
                .unwrap_or("gguf");
            let sort = args
                .get("sort")
                .and_then(|v| v.as_str())
                .unwrap_or("downloads");
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(15)
                .clamp(1, 50) as u32;
            let task_filter = args.get("taskFilter").and_then(|v| v.as_str());
            let list = models::search_huggingface(
                &ctx.state,
                query,
                format_filter,
                sort,
                limit,
                task_filter,
                None,
            )
            .await?;
            serde_json::to_value(list).map_err(|e| e.to_string())
        }
        "get_hf_model_detail" => {
            let repo_id = require_str(args, "repoId")?;
            let detail = models::get_hf_model_detail(&ctx.state, repo_id).await?;
            serde_json::to_value(detail).map_err(|e| e.to_string())
        }
        "start_model_download" => {
            let app = ctx
                .app
                .clone()
                .ok_or("Downloads require an active Tonic app handle")?;
            let repo_id = require_str(args, "repoId")?.to_string();
            let filename = require_str(args, "filename")?.to_string();
            let expected_size = args
                .get("expectedSize")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let download_id = format!("model:{repo_id}/{filename}");

            let initial = DownloadProgressEvent {
                id: download_id.clone(),
                kind: "model".into(),
                label: filename.clone(),
                downloaded_bytes: 0,
                total_bytes: expected_size,
                status: "downloading".into(),
                error: None,
            };
            record_download_status(&ctx.state, initial.clone());
            let _ = app.emit("download-progress", initial);

            let state = ctx.state.clone();
            let dl_id_bg = download_id.clone();
            let label_bg = filename.clone();
            tokio::spawn(async move {
                if let Err(err) =
                    models::download_hf_file(&app, &state, &repo_id, &filename, expected_size).await
                {
                    if err != "Destination is already in use" {
                        let cancelled = err == "Download cancelled";
                        let ev = DownloadProgressEvent {
                            id: dl_id_bg,
                            kind: "model".into(),
                            label: label_bg,
                            downloaded_bytes: 0,
                            total_bytes: 0,
                            status: if cancelled { "cancelled" } else { "error" }.into(),
                            error: (!cancelled).then_some(err),
                        };
                        record_download_status(&state, ev.clone());
                        let _ = app.emit("download-progress", ev);
                    }
                }
            });

            Ok(json!({
                "downloadId": download_id,
                "status": "started"
            }))
        }
        "start_backend_install" => {
            let app = ctx
                .app
                .clone()
                .ok_or("Backend installation requires an active Tonic app handle")?;
            let backend_id = require_str(args, "backendId")?.to_string();
            let variant_id = require_str(args, "variantId")?.to_string();
            let download_id = format!("backend:{backend_id}:{variant_id}");

            let initial = DownloadProgressEvent {
                id: download_id.clone(),
                kind: "backend".into(),
                label: format!("{backend_id} ({variant_id})"),
                downloaded_bytes: 0,
                total_bytes: 0,
                status: "downloading".into(),
                error: None,
            };
            record_download_status(&ctx.state, initial.clone());
            let _ = app.emit("download-progress", initial);

            let state = ctx.state.clone();
            let dl_id_bg = download_id.clone();
            let label_bg = backend_id.clone();
            tokio::spawn(async move {
                if let Err(err) =
                    backends::install_backend_variant(&app, &state, &backend_id, &variant_id).await
                {
                    if err != "Destination is already in use" {
                        let cancelled = err == "Download cancelled";
                        let ev = DownloadProgressEvent {
                            id: dl_id_bg,
                            kind: "backend".into(),
                            label: label_bg,
                            downloaded_bytes: 0,
                            total_bytes: 0,
                            status: if cancelled { "cancelled" } else { "error" }.into(),
                            error: (!cancelled).then_some(err),
                        };
                        record_download_status(&state, ev.clone());
                        let _ = app.emit("download-progress", ev);
                    }
                }
            });

            Ok(json!({
                "downloadId": download_id,
                "status": "started"
            }))
        }
        "get_download_status" => {
            let map = ctx
                .state
                .download_statuses
                .lock()
                .map_err(|e| e.to_string())?;
            if let Some(dl_id) = args.get("downloadId").and_then(|v| v.as_str()) {
                match map.get(dl_id) {
                    Some(ev) => serde_json::to_value(ev).map_err(|e| e.to_string()),
                    None => Err(format!("No tracked download with id '{dl_id}'")),
                }
            } else {
                let all: Vec<_> = map.values().cloned().collect();
                serde_json::to_value(all).map_err(|e| e.to_string())
            }
        }
        "cancel_download" => {
            let dl_id = require_str(args, "downloadId")?;
            ctx.state.active_downloads.cancel(dl_id);
            Ok(json!({ "downloadId": dl_id, "cancelled": true }))
        }
        other => Err(format!("Unknown tool: {other}")),
    }
}

pub fn record_download_status(state: &AppState, ev: DownloadProgressEvent) {
    if let Ok(mut map) = state.download_statuses.lock() {
        map.insert(ev.id.clone(), ev);
    }
}

fn apply_model_override_patch(ov: &mut ModelOverride, args: &Value) -> Result<(), String> {
    if let Some(v) = args.get("favorite").and_then(|v| v.as_bool()) {
        ov.favorite = v;
    }
    if let Some(v) = args.get("backendId") {
        ov.backend_id = v
            .as_str()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if let Some(v) = args.get("variantId") {
        ov.variant_id = v
            .as_str()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if let Some(v) = args.get("parallelSlots") {
        ov.parallel_slots = v.as_u64().map(|n| n as u32);
    }
    if let Some(v) = args.get("ctxSize") {
        ov.ctx_size = v.as_u64().map(|n| n as u32);
    }
    if let Some(v) = args.get("gpuLayers") {
        ov.gpu_layers = v.as_i64().map(|n| n as i32);
    }
    if let Some(v) = args.get("gpuFitMode") {
        ov.gpu_fit_mode = match v.as_str() {
            Some("auto") => Some("auto".into()),
            Some("off") => Some("off".into()),
            None if v.is_null() => None,
            _ => return Err("gpuFitMode must be 'auto', 'off', or null".into()),
        };
    }
    if let Some(v) = args.get("kvCachePreset") {
        ov.kv_cache_preset = match v.as_str() {
            Some("q8_0") => Some("q8_0".into()),
            Some("q4_0") => Some("q4_0".into()),
            Some("q2") => Some("q2".into()),
            Some("nvfp4") => Some("nvfp4".into()),
            None if v.is_null() => None,
            _ => return Err("kvCachePreset must be 'q8_0', 'q4_0', 'q2', 'nvfp4', or null".into()),
        };
    }
    if let Some(v) = args.get("mmprojPath") {
        ov.mmproj_path = v
            .as_str()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if let Some(v) = args.get("extraArgs").and_then(|v| v.as_str()) {
        ov.extra_args = v.to_string();
    }
    if let Some(v) = args.get("ttlSecs") {
        ov.ttl_secs = v.as_u64().map(|n| n as u32);
    }
    if let Some(v) = args.get("customCmd") {
        ov.custom_cmd = v
            .as_str()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if let Some(v) = args.get("task") {
        ov.task = v
            .as_str()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if let Some(v) = args.get("concurrency") {
        ov.concurrency = match v.as_str() {
            Some("auto") => Some("auto".into()),
            Some("coexist") => Some("coexist".into()),
            Some("exclusive") => Some("exclusive".into()),
            None if v.is_null() => None,
            _ => return Err("concurrency must be 'auto', 'coexist', 'exclusive', or null".into()),
        };
    }
    if let Some(v) = args.get("preloadOnStart").and_then(|v| v.as_bool()) {
        ov.preload_on_start = v;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn spawn_test_server(token: &str) -> (String, AppState, CancellationToken) {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::in_dir(dir.keep());
        state.settings.lock().unwrap().hf_token = "hf_secret_do_not_leak".into();
        state.settings.lock().unwrap().mcp_token = token.into();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = CancellationToken::new();
        let shutdown_signal = shutdown.clone();
        let ctx = Arc::new(McpContext {
            state: state.clone(),
            app: None,
            token: token.to_string(),
            session_id: "test-session".into(),
        });
        let router = build_router(ctx);
        tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    shutdown_signal.cancelled().await;
                })
                .await;
        });

        (
            format!("http://127.0.0.1:{}/mcp", addr.port()),
            state,
            shutdown,
        )
    }

    #[test]
    fn host_and_origin_validation_blocks_non_loopback() {
        assert!(is_loopback_host("127.0.0.1:18080"));
        assert!(is_loopback_host("localhost:18080"));
        assert!(is_loopback_host("[::1]:18080"));
        assert!(!is_loopback_host("evil.com:18080"));
        assert!(!is_loopback_host("192.168.1.5:18080"));

        assert!(is_allowed_origin("http://127.0.0.1:5173"));
        assert!(is_allowed_origin("http://localhost:3000"));
        assert!(is_allowed_origin("null"));
        assert!(!is_allowed_origin("https://evil.example"));
    }

    #[tokio::test]
    async fn mcp_initialize_list_tools_and_redact_secrets() {
        let (url, _state, shutdown) = spawn_test_server("secret-token").await;
        let client = reqwest::Client::new();

        // Missing auth -> 401
        let unauth = client
            .post(&url)
            .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping"}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Bad Origin -> 403
        let bad_origin = client
            .post(&url)
            .header("Authorization", "Bearer secret-token")
            .header("Origin", "https://attacker.example")
            .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping"}))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_origin.status(), StatusCode::FORBIDDEN);

        // Initialize
        let init: Value = client
            .post(&url)
            .header("Authorization", "Bearer secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["serverInfo"]["name"], "tonic");

        // tools/list
        let tools: Value = client
            .post(&url)
            .header("Authorization", "Bearer secret-token")
            .json(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(tools["result"]["tools"].as_array().unwrap().len() >= 20);

        // get_settings must redact hfToken and mcpToken
        let settings_resp: Value = client
            .post(&url)
            .header("Authorization", "Bearer secret-token")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "get_settings", "arguments": {} }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let text = settings_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(!text.contains("hf_secret_do_not_leak"));
        assert!(!text.contains("secret-token"));
        assert!(text.contains("\"hfTokenConfigured\": true"));
        assert!(text.contains("\"mcpTokenConfigured\": true"));

        shutdown.cancel();
    }
}
