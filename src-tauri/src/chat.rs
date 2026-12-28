use crate::capabilities::{self, ModelCapabilities};
use crate::llama_swap;
use crate::state::AppState;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatImageAttachment {
    pub id: String,
    pub name: String,
    pub mime_type: String,
    pub data_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ChatMetrics {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub ttft_ms: Option<u64>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub images: Vec<ChatImageAttachment>,
    pub created_at: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub metrics: Option<ChatMetrics>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ChatParams {
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub repeat_penalty: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub reasoning_budget_tokens: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatConversation {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub params: ChatParams,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatConversationSummary {
    pub id: String,
    pub title: String,
    pub model_id: Option<String>,
    pub message_count: usize,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatStreamRequest {
    pub stream_id: String,
    pub model_id: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub params: ChatParams,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatStreamEvent {
    pub stream_id: String,
    pub kind: String, // "status" | "delta" | "reasoning" | "done" | "error" | "cancelled"
    pub content: Option<String>,
    pub metrics: Option<ChatMetrics>,
    pub error: Option<String>,
}

fn chats_dir(state: &AppState) -> PathBuf {
    state.config_dir.join("chats")
}

fn validate_conversation_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > 128 {
        return Err("Invalid conversation ID length".to_string());
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("Invalid conversation ID characters".to_string());
    }
    Ok(())
}

fn conversation_path(state: &AppState, id: &str) -> Result<PathBuf, String> {
    validate_conversation_id(id)?;
    Ok(chats_dir(state).join(format!("{}.json", id)))
}

pub type SummaryIndex =
    std::collections::HashMap<PathBuf, (std::time::SystemTime, u64, ChatConversationSummary)>;
pub fn list_conversations(state: &AppState) -> Result<Vec<ChatConversationSummary>, String> {
    let dir = chats_dir(state);
    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut summaries = Vec::new();
    let mut index = state.summaries.lock().map_err(|e| e.to_string())?;
    let mut next = SummaryIndex::new();
    let entries = fs::read_dir(&dir).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(time) = meta.modified() else { continue };
        if let Some((t, len, summary)) = index.get(&path) {
            if *t == time && *len == meta.len() {
                summaries.push(summary.clone());
                next.insert(path, (*t, *len, summary.clone()));
                continue;
            }
        }
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(conv) = serde_json::from_str::<ChatConversation>(&raw) {
                let summary = ChatConversationSummary {
                    id: conv.id,
                    title: conv.title,
                    model_id: conv.model_id,
                    message_count: conv.messages.len(),
                    created_at: conv.created_at,
                    updated_at: conv.updated_at,
                };
                next.insert(path, (time, meta.len(), summary.clone()));
                summaries.push(summary);
            }
        }
    }

    *index = next;
    summaries.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(summaries)
}

pub fn get_conversation(state: &AppState, id: &str) -> Result<ChatConversation, String> {
    let path = conversation_path(state, id)?;
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("Failed to read conversation '{}': {}", id, e))?;
    serde_json::from_str::<ChatConversation>(&raw)
        .map_err(|e| format!("Corrupted conversation '{}': {}", id, e))
}

pub fn save_conversation(state: &AppState, conv: &ChatConversation) -> Result<(), String> {
    let path = conversation_path(state, &conv.id)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(conv).map_err(|e| e.to_string())?;
    let mut index = state.summaries.lock().map_err(|e| e.to_string())?;
    crate::persistence::atomic_write(&path, json.as_bytes())?;
    index.remove(&path);
    Ok(())
}

pub fn delete_conversation(state: &AppState, id: &str) -> Result<(), String> {
    let path = conversation_path(state, id)?;
    if path.exists() {
        let mut index = state.summaries.lock().map_err(|e| e.to_string())?;
        fs::remove_file(&path).map_err(|e| e.to_string())?;
        index.remove(&path);
    }
    Ok(())
}

fn build_openai_payload(
    req: &ChatStreamRequest,
    caps: Option<&ModelCapabilities>,
) -> serde_json::Value {
    let mut api_messages: Vec<serde_json::Value> = Vec::new();

    if !req.params.system_prompt.trim().is_empty() {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": req.params.system_prompt.trim(),
        }));
    }

    for msg in &req.messages {
        if msg.role != "user" && msg.role != "assistant" && msg.role != "system" {
            continue;
        }
        if msg.role == "user" && !msg.images.is_empty() {
            let mut parts: Vec<serde_json::Value> = Vec::new();
            if !msg.content.is_empty() {
                parts.push(serde_json::json!({
                    "type": "text",
                    "text": msg.content,
                }));
            }
            for img in &msg.images {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {
                        "url": img.data_url,
                    }
                }));
            }
            api_messages.push(serde_json::json!({
                "role": "user",
                "content": parts,
            }));
        } else {
            api_messages.push(serde_json::json!({
                "role": msg.role,
                "content": msg.content,
            }));
        }
    }

    let mut body = serde_json::json!({
        "model": req.model_id,
        "messages": api_messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    if let Some(obj) = body.as_object_mut() {
        if let Some(temp) = req.params.temperature {
            if temp.is_finite() {
                obj.insert("temperature".to_string(), serde_json::json!(temp));
            }
        }
        if let Some(top_p) = req.params.top_p {
            if top_p.is_finite() {
                obj.insert("top_p".to_string(), serde_json::json!(top_p));
            }
        }
        if let Some(min_p) = req.params.min_p {
            if min_p.is_finite() {
                obj.insert("min_p".to_string(), serde_json::json!(min_p));
            }
        }
        if let Some(top_k) = req.params.top_k {
            obj.insert("top_k".to_string(), serde_json::json!(top_k));
        }
        if let Some(repeat_penalty) = req.params.repeat_penalty {
            if repeat_penalty.is_finite() {
                obj.insert(
                    "repeat_penalty".to_string(),
                    serde_json::json!(repeat_penalty),
                );
            }
        }
        if let Some(presence_penalty) = req.params.presence_penalty {
            if presence_penalty.is_finite() {
                obj.insert(
                    "presence_penalty".to_string(),
                    serde_json::json!(presence_penalty),
                );
            }
        }
        if let Some(max_tokens) = req.params.max_tokens {
            if max_tokens > 0 {
                obj.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
            }
        }
        if let Some(seed) = req.params.seed {
            obj.insert("seed".to_string(), serde_json::json!(seed));
        }

        // Capability-aware reasoning controls
        let supports_enable_thinking = caps
            .map(|c| c.source == "unknown" || c.supports_enable_thinking)
            .unwrap_or(true);
        let supports_effort = caps.map(|c| c.supports_reasoning_effort).unwrap_or(false);
        let requested_effort = req
            .params
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let is_effort_allowed = |lvl: &str| -> bool {
            match caps {
                Some(c) => c.is_effort_supported(lvl),
                None => true,
            }
        };

        match req.params.enable_thinking {
            Some(false) => {
                if supports_enable_thinking {
                    obj.insert(
                        "chat_template_kwargs".to_string(),
                        serde_json::json!({ "enable_thinking": false }),
                    );
                }
                if supports_effort {
                    if is_effort_allowed("none") {
                        obj.insert("reasoning_effort".to_string(), serde_json::json!("none"));
                    } else if is_effort_allowed("off") {
                        obj.insert("reasoning_effort".to_string(), serde_json::json!("off"));
                    } else if !supports_enable_thinking {
                        if let Some(lowest) = caps
                            .and_then(|c| c.reasoning_effort_levels.first())
                            .cloned()
                        {
                            obj.insert("reasoning_effort".to_string(), serde_json::json!(lowest));
                        }
                    }
                }
                // Universal sampler-level off switch in llama-server
                obj.insert("reasoning_budget_tokens".to_string(), serde_json::json!(0));
            }
            Some(true) => {
                if supports_enable_thinking {
                    obj.insert(
                        "chat_template_kwargs".to_string(),
                        serde_json::json!({ "enable_thinking": true }),
                    );
                }
                if let Some(effort) = requested_effort {
                    if !effort.eq_ignore_ascii_case("none")
                        && !effort.eq_ignore_ascii_case("off")
                        && is_effort_allowed(effort)
                    {
                        obj.insert("reasoning_effort".to_string(), serde_json::json!(effort));
                    }
                }
                if let Some(budget) = req.params.reasoning_budget_tokens {
                    if budget > 0 {
                        obj.insert(
                            "reasoning_budget_tokens".to_string(),
                            serde_json::json!(budget),
                        );
                        obj.insert("thinking_budget".to_string(), serde_json::json!(budget));
                    }
                }
            }
            None => {
                if let Some(effort) = requested_effort {
                    if is_effort_allowed(effort) {
                        obj.insert("reasoning_effort".to_string(), serde_json::json!(effort));
                        if effort.eq_ignore_ascii_case("none") || effort.eq_ignore_ascii_case("off")
                        {
                            obj.insert("reasoning_budget_tokens".to_string(), serde_json::json!(0));
                        }
                    }
                }
                if let Some(budget) = req.params.reasoning_budget_tokens {
                    if budget >= 0 && !obj.contains_key("reasoning_budget_tokens") {
                        obj.insert(
                            "reasoning_budget_tokens".to_string(),
                            serde_json::json!(budget),
                        );
                        if budget > 0 {
                            obj.insert("thinking_budget".to_string(), serde_json::json!(budget));
                        }
                    }
                }
            }
        }
    }

    body
}

#[derive(Debug, Default, PartialEq)]
struct ParsedSseChunk {
    done: bool,
    content_delta: Option<String>,
    reasoning_delta: Option<String>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    tokens_per_sec: Option<f64>,
    error: Option<String>,
}

fn parse_sse_data_line(data: &str) -> ParsedSseChunk {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return ParsedSseChunk::default();
    }
    if trimmed == "[DONE]" {
        return ParsedSseChunk {
            done: true,
            ..Default::default()
        };
    }

    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return ParsedSseChunk::default();
    };

    let mut out = ParsedSseChunk::default();

    if let Some(err) = val.get("error") {
        let msg = err
            .get("message")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| err.to_string());
        out.error = Some(msg);
        return out;
    }

    if let Some(delta) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("delta"))
    {
        if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
            if !content.is_empty() {
                out.content_delta = Some(content.to_string());
            }
        }
        if let Some(reasoning) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(|v| v.as_str())
        {
            if !reasoning.is_empty() {
                out.reasoning_delta = Some(reasoning.to_string());
            }
        }
    }

    if let Some(usage) = val.get("usage") {
        if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            out.prompt_tokens = Some(pt);
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            out.completion_tokens = Some(ct);
        }
    }

    if let Some(timings) = val.get("timings") {
        if let Some(tps) = timings.get("predicted_per_second").and_then(|v| v.as_f64()) {
            if tps.is_finite() && tps > 0.0 {
                out.tokens_per_sec = Some(tps);
            }
        }
        if out.prompt_tokens.is_none() {
            out.prompt_tokens = timings.get("prompt_n").and_then(|v| v.as_u64());
        }
        if out.completion_tokens.is_none() {
            out.completion_tokens = timings.get("predicted_n").and_then(|v| v.as_u64());
        }
    }

    out
}

fn emit_stream_event(app: &AppHandle, ev: ChatStreamEvent) {
    let _ = app.emit("chat-stream", ev);
}

pub fn cancel_chat_stream(state: &AppState, stream_id: &str) -> Result<(), String> {
    if let Ok(mut map) = state.active_chat_streams.lock() {
        if let Some(tx) = map.remove(stream_id) {
            let _ = tx.send(());
        }
    }
    Ok(())
}

pub fn start_chat_stream(
    app: &AppHandle,
    state: &AppState,
    req: ChatStreamRequest,
) -> Result<(), String> {
    if req.model_id.trim().is_empty() {
        return Err("Select a model before sending a message.".to_string());
    }

    let (cancel_tx, mut cancel_rx) = tokio::sync::oneshot::channel::<()>();
    {
        let mut map = state
            .active_chat_streams
            .lock()
            .map_err(|e| e.to_string())?;
        map.insert(req.stream_id.clone(), cancel_tx);
    }

    let app_handle = app.clone();
    let stream_id = req.stream_id.clone();

    tauri::async_runtime::spawn(async move {
        let state = app_handle.state::<AppState>();

        // Ensure router is running (auto-start if stopped)
        let started = Instant::now();
        let mut router = llama_swap::get_router_status(&state).await;
        if !router.running {
            emit_stream_event(
                &app_handle,
                ChatStreamEvent {
                    stream_id: stream_id.clone(),
                    kind: "status".to_string(),
                    content: Some("Starting llama-swap router...".to_string()),
                    metrics: None,
                    error: None,
                },
            );
            let start_res = tokio::select! {
                _ = &mut cancel_rx => {
                    emit_cancelled(&app_handle, &state, &stream_id, None);
                    return;
                }
                res = llama_swap::ensure_router_running(&app_handle, &state) => res,
            };
            match start_res {
                Ok(status) => router = status,
                Err(err) => {
                    emit_error(&app_handle, &state, &stream_id, err);
                    return;
                }
            }
        } else if !router
            .running_model_states
            .iter()
            .any(|m| m.id == req.model_id && m.state == "ready")
        {
            emit_stream_event(
                &app_handle,
                ChatStreamEvent {
                    stream_id: stream_id.clone(),
                    kind: "status".to_string(),
                    content: Some(format!("Loading {}...", req.model_id)),
                    metrics: None,
                    error: None,
                },
            );
        }

        let (host, port) = {
            let Ok(s) = state.settings.lock() else {
                emit_error(
                    &app_handle,
                    &state,
                    &stream_id,
                    "Failed to lock settings".to_string(),
                );
                return;
            };
            (s.listen_host.clone(), s.listen_port)
        };

        let url = format!(
            "http://{}:{}/v1/chat/completions",
            llama_swap::local_connect_host(&host),
            port
        );
        let caps = capabilities::with_status(&state, &req.model_id, &router).await;
        let payload = build_openai_payload(&req, Some(&caps));
        let send_fut = state
            .http_client
            .post(&url)
            .json(&payload)
            .timeout(std::time::Duration::from_secs(600))
            .send();

        let resp = tokio::select! {
            _ = &mut cancel_rx => {
                emit_cancelled(&app_handle, &state, &stream_id, None);
                return;
            }
            res = send_fut => match res {
                Ok(r) => r,
                Err(e) => {
                    emit_error(
                        &app_handle,
                        &state,
                        &stream_id,
                        format!("Failed to reach llama-swap at {}: {}", url, e),
                    );
                    return;
                }
            }
        };

        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let detail = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| {
                            e.get("message")
                                .and_then(|m| m.as_str())
                                .or_else(|| e.as_str())
                        })
                        .map(|s| s.to_string())
                })
                .unwrap_or_else(|| text.chars().take(500).collect());
            emit_error(
                &app_handle,
                &state,
                &stream_id,
                format!("HTTP {}: {}", status, detail),
            );
            return;
        }

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut ttft_ms: Option<u64> = None;
        let mut prompt_tokens: Option<u64> = None;
        let mut completion_tokens: Option<u64> = None;
        let mut reported_tps: Option<f64> = None;
        let mut token_chunks: u64 = 0;

        loop {
            let next_chunk = tokio::select! {
                _ = &mut cancel_rx => {
                    let metrics = finalize_metrics(started, ttft_ms, prompt_tokens, completion_tokens, reported_tps, token_chunks);
                    emit_cancelled(&app_handle, &state, &stream_id, Some(metrics));
                    return;
                }
                item = byte_stream.next() => item,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };

            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    emit_error(
                        &app_handle,
                        &state,
                        &stream_id,
                        format!("Stream interrupted: {}", e),
                    );
                    return;
                }
            };

            line_buf.extend_from_slice(&bytes);

            while let Some(newline_pos) = line_buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = line_buf.drain(..=newline_pos).collect();
                let line = String::from_utf8_lossy(&raw_line);
                let trimmed = line.trim();

                if trimmed.is_empty() || trimmed.starts_with(':') {
                    continue;
                }

                if let Some(data) = trimmed.strip_prefix("data:") {
                    let parsed = parse_sse_data_line(data);
                    if let Some(err) = parsed.error {
                        emit_error(&app_handle, &state, &stream_id, err);
                        return;
                    }
                    if let Some(pt) = parsed.prompt_tokens {
                        prompt_tokens = Some(pt);
                    }
                    if let Some(ct) = parsed.completion_tokens {
                        completion_tokens = Some(ct);
                    }
                    if let Some(tps) = parsed.tokens_per_sec {
                        reported_tps = Some(tps);
                    }
                    if let Some(reasoning) = parsed.reasoning_delta {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        token_chunks += 1;
                        emit_stream_event(
                            &app_handle,
                            ChatStreamEvent {
                                stream_id: stream_id.clone(),
                                kind: "reasoning".to_string(),
                                content: Some(reasoning),
                                metrics: None,
                                error: None,
                            },
                        );
                    }
                    if let Some(delta) = parsed.content_delta {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        token_chunks += 1;
                        emit_stream_event(
                            &app_handle,
                            ChatStreamEvent {
                                stream_id: stream_id.clone(),
                                kind: "delta".to_string(),
                                content: Some(delta),
                                metrics: None,
                                error: None,
                            },
                        );
                    }
                    if parsed.done {
                        let metrics = finalize_metrics(
                            started,
                            ttft_ms,
                            prompt_tokens,
                            completion_tokens,
                            reported_tps,
                            token_chunks,
                        );
                        cleanup_stream(&state, &stream_id);
                        emit_stream_event(
                            &app_handle,
                            ChatStreamEvent {
                                stream_id: stream_id.clone(),
                                kind: "done".to_string(),
                                content: None,
                                metrics: Some(metrics),
                                error: None,
                            },
                        );
                        return;
                    }
                }
            }
        }

        // Flush any remaining partial line without trailing newline
        if !line_buf.is_empty() {
            let line = String::from_utf8_lossy(&line_buf);
            if let Some(data) = line.trim().strip_prefix("data:") {
                let parsed = parse_sse_data_line(data);
                if let Some(pt) = parsed.prompt_tokens {
                    prompt_tokens = Some(pt);
                }
                if let Some(ct) = parsed.completion_tokens {
                    completion_tokens = Some(ct);
                }
                if let Some(tps) = parsed.tokens_per_sec {
                    reported_tps = Some(tps);
                }
                if let Some(delta) = parsed.content_delta {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    token_chunks += 1;
                    emit_stream_event(
                        &app_handle,
                        ChatStreamEvent {
                            stream_id: stream_id.clone(),
                            kind: "delta".to_string(),
                            content: Some(delta),
                            metrics: None,
                            error: None,
                        },
                    );
                }
            }
        }

        let metrics = finalize_metrics(
            started,
            ttft_ms,
            prompt_tokens,
            completion_tokens,
            reported_tps,
            token_chunks,
        );
        cleanup_stream(&state, &stream_id);
        emit_stream_event(
            &app_handle,
            ChatStreamEvent {
                stream_id,
                kind: "done".to_string(),
                content: None,
                metrics: Some(metrics),
                error: None,
            },
        );
    });

    Ok(())
}

fn finalize_metrics(
    started: Instant,
    ttft_ms: Option<u64>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reported_tps: Option<f64>,
    token_chunks: u64,
) -> ChatMetrics {
    let duration_ms = started.elapsed().as_millis() as u64;
    let effective_completion = completion_tokens.or({
        if token_chunks > 0 {
            Some(token_chunks)
        } else {
            None
        }
    });

    let tokens_per_sec = reported_tps.or_else(|| {
        let toks = effective_completion?;
        if toks == 0 {
            return None;
        }
        let gen_ms = duration_ms.saturating_sub(ttft_ms.unwrap_or(0)).max(1);
        let tps = (toks as f64) / (gen_ms as f64 / 1000.0);
        if tps.is_finite() && tps > 0.0 {
            Some((tps * 10.0).round() / 10.0)
        } else {
            None
        }
    });

    ChatMetrics {
        prompt_tokens,
        completion_tokens: effective_completion,
        tokens_per_sec,
        ttft_ms,
        duration_ms: Some(duration_ms),
    }
}

fn cleanup_stream(state: &AppState, stream_id: &str) {
    if let Ok(mut map) = state.active_chat_streams.lock() {
        map.remove(stream_id);
    }
}

fn emit_cancelled(
    app: &AppHandle,
    state: &AppState,
    stream_id: &str,
    metrics: Option<ChatMetrics>,
) {
    cleanup_stream(state, stream_id);
    emit_stream_event(
        app,
        ChatStreamEvent {
            stream_id: stream_id.to_string(),
            kind: "cancelled".to_string(),
            content: None,
            metrics,
            error: None,
        },
    );
}

fn emit_error(app: &AppHandle, state: &AppState, stream_id: &str, error: String) {
    cleanup_stream(state, stream_id);
    emit_stream_event(
        app,
        ChatStreamEvent {
            stream_id: stream_id.to_string(),
            kind: "error".to_string(),
            content: None,
            metrics: None,
            error: Some(error),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_content_and_reasoning_sse_deltas() {
        let content_chunk = parse_sse_data_line(r#"{"choices":[{"delta":{"content":"Hello"}}]}"#);
        assert_eq!(content_chunk.content_delta.as_deref(), Some("Hello"));
        assert!(!content_chunk.done);

        let reasoning_chunk =
            parse_sse_data_line(r#"{"choices":[{"delta":{"reasoning_content":"Let me think"}}]}"#);
        assert_eq!(
            reasoning_chunk.reasoning_delta.as_deref(),
            Some("Let me think")
        );

        let done_chunk = parse_sse_data_line("[DONE]");
        assert!(done_chunk.done);
    }

    #[test]
    fn parses_usage_and_llama_cpp_timings() {
        let usage_chunk = parse_sse_data_line(
            r#"{"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":128},"timings":{"predicted_per_second":64.5}}"#,
        );
        assert_eq!(usage_chunk.prompt_tokens, Some(42));
        assert_eq!(usage_chunk.completion_tokens, Some(128));
        assert_eq!(usage_chunk.tokens_per_sec, Some(64.5));
    }

    #[test]
    fn validates_conversation_ids_against_path_traversal() {
        assert!(validate_conversation_id("conv_123-abc").is_ok());
        assert!(validate_conversation_id("../secret").is_err());
        assert!(validate_conversation_id("a/b").is_err());
        assert!(validate_conversation_id("").is_err());
    }

    #[test]
    fn builds_multimodal_payload_with_system_prompt() {
        let req = ChatStreamRequest {
            stream_id: "s1".into(),
            model_id: "qwen-vl".into(),
            params: ChatParams {
                system_prompt: "Be concise.".into(),
                temperature: Some(0.4),
                top_p: Some(0.9),
                min_p: Some(0.05),
                top_k: Some(40),
                repeat_penalty: Some(1.1),
                presence_penalty: Some(0.2),
                max_tokens: Some(512),
                seed: Some(7),
                enable_thinking: None,
                reasoning_effort: None,
                reasoning_budget_tokens: None,
            },
            messages: vec![ChatMessage {
                id: "m1".into(),
                role: "user".into(),
                content: "Describe this".into(),
                reasoning: None,
                images: vec![ChatImageAttachment {
                    id: "img1".into(),
                    name: "pic.png".into(),
                    mime_type: "image/png".into(),
                    data_url: "data:image/png;base64,AAAA".into(),
                }],
                created_at: "2026-01-01T00:00:00Z".into(),
                model_id: None,
                metrics: None,
                error: None,
            }],
        };

        let payload = build_openai_payload(&req, None);
        assert_eq!(payload["model"], "qwen-vl");
        assert_eq!(payload["temperature"], 0.4);
        assert_eq!(payload["top_p"], 0.9);
        assert_eq!(payload["min_p"], 0.05);
        assert_eq!(payload["top_k"], 40);
        assert_eq!(payload["repeat_penalty"], 1.1);
        assert_eq!(payload["presence_penalty"], 0.2);
        assert_eq!(payload["max_tokens"], 512);
        assert_eq!(payload["seed"], 7);
        assert_eq!(payload["messages"][0]["role"], "system");
        assert_eq!(payload["messages"][1]["content"][0]["type"], "text");
        assert_eq!(payload["messages"][1]["content"][1]["type"], "image_url");
        assert!(payload.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn omits_auto_sampling_params_when_none() {
        let req = ChatStreamRequest {
            stream_id: "s-auto".into(),
            model_id: "any".into(),
            params: ChatParams::default(),
            messages: vec![],
        };
        let payload = build_openai_payload(&req, None);
        assert!(payload.get("temperature").is_none());
        assert!(payload.get("top_p").is_none());
        assert!(payload.get("min_p").is_none());
        assert!(payload.get("top_k").is_none());
        assert!(payload.get("repeat_penalty").is_none());
        assert!(payload.get("presence_penalty").is_none());
        assert!(payload.get("reasoning_effort").is_none());
        assert!(payload.get("reasoning_budget_tokens").is_none());
        assert!(payload.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn handles_qwen_enable_thinking_and_budget() {
        let caps = ModelCapabilities {
            model_id: "qwen3".into(),
            source: "gguf".into(),
            architecture: Some("qwen35".into()),
            context_length: None,
            supports_thinking: true,
            supports_enable_thinking: true,
            supports_reasoning_effort: false,
            reasoning_effort_levels: vec![],
            reasoning_effort_rejected: vec![],
            supports_system_role: true,
            supports_vision: false,
            default_sampling: Default::default(),
        };

        let mut req = ChatStreamRequest {
            stream_id: "s2".into(),
            model_id: "qwen3".into(),
            params: ChatParams {
                enable_thinking: Some(false),
                ..Default::default()
            },
            messages: vec![],
        };

        let payload_off = build_openai_payload(&req, Some(&caps));
        assert_eq!(
            payload_off["chat_template_kwargs"]["enable_thinking"],
            serde_json::json!(false)
        );
        assert_eq!(payload_off["reasoning_budget_tokens"], 0);
        assert!(payload_off.get("thinking_budget").is_none());
        assert!(payload_off.get("reasoning_effort").is_none());

        req.params.enable_thinking = Some(true);
        req.params.reasoning_budget_tokens = Some(1024);
        let payload_on = build_openai_payload(&req, Some(&caps));
        assert_eq!(
            payload_on["chat_template_kwargs"]["enable_thinking"],
            serde_json::json!(true)
        );
        assert_eq!(payload_on["reasoning_budget_tokens"], 1024);
        assert_eq!(payload_on["thinking_budget"], 1024);
    }

    #[test]
    fn handles_qwen4_off_effort_without_conflict() {
        let qwen4_caps = ModelCapabilities {
            model_id: "qwen4".into(),
            source: "live".into(),
            architecture: Some("qwen4exp".into()),
            context_length: Some(100000),
            supports_thinking: true,
            supports_enable_thinking: true,
            supports_reasoning_effort: true,
            reasoning_effort_levels: vec![
                "off".into(),
                "low".into(),
                "high".into(),
                "xhigh".into(),
            ],
            reasoning_effort_rejected: vec!["none".into()],
            supports_system_role: true,
            supports_vision: true,
            default_sampling: Default::default(),
        };

        // Thinking Off -> enable_thinking=false + reasoning_effort="off" (never "low")
        let req_off = ChatStreamRequest {
            stream_id: "q4-off".into(),
            model_id: "qwen4".into(),
            params: ChatParams {
                enable_thinking: Some(false),
                reasoning_effort: Some("xhigh".into()),
                ..Default::default()
            },
            messages: vec![],
        };
        let payload_off = build_openai_payload(&req_off, Some(&qwen4_caps));
        assert_eq!(
            payload_off["chat_template_kwargs"]["enable_thinking"],
            serde_json::json!(false)
        );
        assert_eq!(payload_off["reasoning_effort"], "off");
        assert_eq!(payload_off["reasoning_budget_tokens"], 0);
        assert!(payload_off.get("thinking_budget").is_none());

        // Thinking On + stale effort="off" -> drops "off" to avoid template conflict
        let req_on = ChatStreamRequest {
            stream_id: "q4-on".into(),
            model_id: "qwen4".into(),
            params: ChatParams {
                enable_thinking: Some(true),
                reasoning_effort: Some("off".into()),
                reasoning_budget_tokens: Some(512),
                ..Default::default()
            },
            messages: vec![],
        };
        let payload_on = build_openai_payload(&req_on, Some(&qwen4_caps));
        assert_eq!(
            payload_on["chat_template_kwargs"]["enable_thinking"],
            serde_json::json!(true)
        );
        assert!(payload_on.get("reasoning_effort").is_none());
        assert_eq!(payload_on["reasoning_budget_tokens"], 512);
        assert_eq!(payload_on["thinking_budget"], 512);

        // Thinking Auto + effort="off" -> sends reasoning_effort="off" + budget 0 (no thinking_budget)
        let req_auto_off = ChatStreamRequest {
            stream_id: "q4-auto-off".into(),
            model_id: "qwen4".into(),
            params: ChatParams {
                enable_thinking: None,
                reasoning_effort: Some("off".into()),
                ..Default::default()
            },
            messages: vec![],
        };
        let payload_auto_off = build_openai_payload(&req_auto_off, Some(&qwen4_caps));
        assert_eq!(payload_auto_off["reasoning_effort"], "off");
        assert_eq!(payload_auto_off["reasoning_budget_tokens"], 0);
        assert!(payload_auto_off.get("thinking_budget").is_none());
    }

    #[test]
    fn handles_inkling_and_muse_glimmer_reasoning_effort_safely() {
        let inkling_caps = ModelCapabilities {
            model_id: "inkling2".into(),
            source: "gguf".into(),
            architecture: Some("inkling2_loop".into()),
            context_length: None,
            supports_thinking: true,
            supports_enable_thinking: false,
            supports_reasoning_effort: true,
            reasoning_effort_levels: vec![
                "none".into(),
                "minimal".into(),
                "low".into(),
                "medium".into(),
                "high".into(),
                "xhigh".into(),
                "max".into(),
            ],
            reasoning_effort_rejected: vec![],
            supports_system_role: true,
            supports_vision: false,
            default_sampling: Default::default(),
        };

        let muse_caps = ModelCapabilities {
            model_id: "muse".into(),
            source: "live".into(),
            architecture: Some("muse-glimmer".into()),
            context_length: Some(131072),
            supports_thinking: true,
            supports_enable_thinking: false,
            supports_reasoning_effort: true,
            reasoning_effort_levels: vec![
                "low".into(),
                "medium".into(),
                "high".into(),
                "xhigh".into(),
            ],
            reasoning_effort_rejected: vec!["none".into()],
            supports_system_role: true,
            supports_vision: false,
            default_sampling: Default::default(),
        };

        // Inkling: Thinking Off -> reasoning_effort = "none" + reasoning_budget_tokens = 0, no enable_thinking
        let req_off = ChatStreamRequest {
            stream_id: "s3".into(),
            model_id: "inkling2".into(),
            params: ChatParams {
                enable_thinking: Some(false),
                ..Default::default()
            },
            messages: vec![],
        };
        let inkling_off = build_openai_payload(&req_off, Some(&inkling_caps));
        assert!(inkling_off.get("chat_template_kwargs").is_none());
        assert_eq!(inkling_off["reasoning_effort"], "none");
        assert_eq!(inkling_off["reasoning_budget_tokens"], 0);

        // Muse Glimmer: Thinking Off -> NEVER sends "none" (drops to lowest "low" + budget 0)
        let muse_off = build_openai_payload(&req_off, Some(&muse_caps));
        assert!(muse_off.get("chat_template_kwargs").is_none());
        assert_eq!(muse_off["reasoning_effort"], "low");
        assert_eq!(muse_off["reasoning_budget_tokens"], 0);

        // Switching from Inkling ("minimal") to Muse Glimmer -> silently drops unsupported "minimal"
        let req_stale_effort = ChatStreamRequest {
            stream_id: "s4".into(),
            model_id: "muse".into(),
            params: ChatParams {
                reasoning_effort: Some("minimal".into()),
                ..Default::default()
            },
            messages: vec![],
        };
        let muse_stale = build_openai_payload(&req_stale_effort, Some(&muse_caps));
        assert!(muse_stale.get("reasoning_effort").is_none());
    }
}
