use super::RouterStatus;
use crate::state::{AppState, ExternalLogStream};
use futures_util::StreamExt;
use tauri::{AppHandle, Emitter, Manager};
pub(super) fn classify_log_level(line: &str) -> &'static str {
    let trimmed = line.trim_start();
    let upper_prefix: String = trimmed
        .chars()
        .take(10)
        .collect::<String>()
        .to_ascii_uppercase();
    if upper_prefix.starts_with("[ERROR]")
        || upper_prefix.starts_with("[FATAL]")
        || upper_prefix.starts_with("[ERR]")
    {
        return "error";
    }
    if upper_prefix.starts_with("[WARN]") || upper_prefix.starts_with("[WRN]") {
        return "warn";
    }
    // llama-server timestamped format: e.g. "0.00.002.907 W ..." or "0.00.002.907 E ..."
    let mut parts = trimmed.split_whitespace();
    if let (Some(first), Some(second)) = (parts.next(), parts.next()) {
        if first.chars().all(|c| c.is_ascii_digit() || c == '.') {
            if matches!(second, "E" | "ERR" | "ERROR" | "FATAL") {
                return "error";
            }
            if matches!(second, "W" | "WRN" | "WARN" | "WARNING") {
                return "warn";
            }
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("level=error")
        || lower.contains("cuda out of memory")
        || lower.contains("out of memory")
        || lower.contains("cuda error")
        || lower.contains("fatal:")
        || lower.contains("panic:")
        || lower.starts_with("error:")
        || lower.contains(" error: ")
        || lower.contains("failed to load")
        || lower.contains("failed to start")
        || lower.contains("failed to initialize")
        || lower.contains("segmentation fault")
    {
        return "error";
    }
    if lower.contains("level=warn")
        || lower.starts_with("warn:")
        || lower.starts_with("warning:")
        || lower.contains(" warning: ")
        || lower.contains("deprecated")
        || lower.contains("retrying")
    {
        return "warn";
    }
    "info"
}

pub(super) fn drain_complete_log_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
        let mut raw = buf.drain(..=pos).collect::<Vec<u8>>();
        if raw.last() == Some(&b'\n') {
            raw.pop();
        }
        if raw.last() == Some(&b'\r') {
            raw.pop();
        }
        let line = String::from_utf8_lossy(&raw).to_string();
        if !line.trim().is_empty() {
            lines.push(line);
        }
    }
    lines
}

async fn stream_http_log_endpoint(app: AppHandle, urls: Vec<String>) {
    let client = {
        let state = app.state::<AppState>();
        state.http_client.clone()
    };

    let mut resp = None;
    for url in urls {
        match client.get(&url).send().await {
            Ok(r) if r.status().is_success() => {
                resp = Some(r);
                break;
            }
            _ => continue,
        }
    }

    let Some(resp) = resp else {
        return;
    };

    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();

    while let Some(chunk_res) = stream.next().await {
        let Ok(chunk) = chunk_res else {
            break;
        };
        buf.extend_from_slice(&chunk);
        for msg in drain_complete_log_lines(&mut buf) {
            let level = classify_log_level(&msg);
            let state = app.state::<AppState>();
            let log = state.push_log(level, msg);
            let _ = app.emit("router-log", log);
        }
    }

    if !buf.is_empty() {
        let tail = String::from_utf8_lossy(&buf)
            .trim_end_matches('\r')
            .to_string();
        if !tail.trim().is_empty() {
            let level = classify_log_level(&tail);
            let state = app.state::<AppState>();
            let log = state.push_log(level, tail);
            let _ = app.emit("router-log", log);
        }
    }
}

pub async fn stop_external_log_stream(state: &AppState) {
    let mut guard = state.external_log_stream.lock().await;
    if let Some(stream) = guard.take() {
        for task in stream.tasks {
            task.abort();
        }
    }
}

pub async fn sync_external_log_stream(app: &AppHandle, state: &AppState, status: &RouterStatus) {
    if !status.running {
        stop_external_log_stream(state).await;
        return;
    }

    let base_url = status.endpoint_url.trim_end_matches("/v1").to_string();

    let mut guard = state.external_log_stream.lock().await;
    if let Some(existing) = guard.as_ref() {
        if existing.base_url == base_url && existing.tasks.iter().any(|t| !t.is_finished()) {
            return;
        }
    }
    if let Some(old) = guard.take() {
        for task in old.tasks {
            task.abort();
        }
    }

    let proxy_task = tokio::spawn(stream_http_log_endpoint(
        app.clone(),
        vec![
            format!("{}/logs/stream/proxy", base_url),
            format!("{}/logs/stream", base_url),
        ],
    ));
    let upstream_task = tokio::spawn(stream_http_log_endpoint(
        app.clone(),
        vec![format!("{}/logs/stream/upstream", base_url)],
    ));

    *guard = Some(ExternalLogStream {
        base_url,
        tasks: vec![proxy_task, upstream_task],
    });
}
