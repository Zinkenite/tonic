use crate::llama_swap;
use crate::state::AppState;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_updater::{Update, UpdaterExt};
use tokio_util::sync::CancellationToken;

pub const GITHUB_REPO: &str = "Zinkenite/tonic";
pub const RELEASES_PAGE_URL: &str = "https://github.com/Zinkenite/tonic/releases";
pub const APP_UPDATE_EVENT: &str = "app-update-state";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AppUpdateInfo {
    pub current_version: String,
    pub version: String,
    pub published_at: Option<String>,
    pub notes: String,
    pub release_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppUpdateState {
    pub phase: String,
    pub current_version: String,
    pub is_dev_build: bool,
    pub last_checked_at: Option<String>,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub info: Option<AppUpdateInfo>,
    pub error: Option<String>,
    pub releases_url: String,
}

impl AppUpdateState {
    pub fn initial() -> Self {
        Self {
            phase: "idle".to_string(),
            current_version: current_version(),
            is_dev_build: cfg!(debug_assertions),
            last_checked_at: None,
            downloaded_bytes: 0,
            total_bytes: 0,
            info: None,
            error: None,
            releases_url: RELEASES_PAGE_URL.to_string(),
        }
    }
}

pub struct PendingUpdate {
    pub update: Update,
    pub info: AppUpdateInfo,
    pub bytes: Option<Vec<u8>>,
}

pub struct UpdaterRuntime {
    pub status: Mutex<AppUpdateState>,
    pub pending: tokio::sync::Mutex<Option<PendingUpdate>>,
    pub cancel_token: Mutex<Option<CancellationToken>>,
}

impl Default for UpdaterRuntime {
    fn default() -> Self {
        Self {
            status: Mutex::new(AppUpdateState::initial()),
            pending: tokio::sync::Mutex::new(None),
            cancel_token: Mutex::new(None),
        }
    }
}

#[derive(Debug, Deserialize)]
struct GithubReleaseResponse {
    body: Option<String>,
    html_url: Option<String>,
    published_at: Option<String>,
}

pub fn current_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

pub(crate) fn format_release_tag(version: &str) -> String {
    let trimmed = version.trim();
    if trimmed.starts_with('v') || trimmed.starts_with('V') {
        trimmed.to_string()
    } else {
        format!("v{trimmed}")
    }
}

pub(crate) fn default_release_url(version: &str) -> String {
    format!("{RELEASES_PAGE_URL}/tag/{}", format_release_tag(version))
}

pub(crate) fn humanize_updater_error(err: &str) -> String {
    let lower = err.to_ascii_lowercase();
    if lower.contains("pubkey") || lower.contains("public key") || lower.contains("minisign") {
        return "Auto-update signing key is not configured or does not match this release. You can still download the installer manually from GitHub.".to_string();
    }
    if lower.contains("404") || lower.contains("not found") {
        return "No published updater manifest (latest.json) was found on GitHub Releases yet."
            .to_string();
    }
    err.to_string()
}

pub fn get_state(state: &AppState) -> AppUpdateState {
    state
        .updater
        .status
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| AppUpdateState::initial())
}

fn update_and_emit(
    app: &AppHandle,
    state: &AppState,
    mutate: impl FnOnce(&mut AppUpdateState),
) -> AppUpdateState {
    let snapshot = {
        let mut guard = state.updater.status.lock().unwrap();
        mutate(&mut guard);
        guard.clone()
    };
    let _ = app.emit(APP_UPDATE_EVENT, &snapshot);
    snapshot
}

async fn fetch_github_release_metadata(
    state: &AppState,
    version: &str,
) -> Option<GithubReleaseResponse> {
    let tag = format_release_tag(version);
    let candidates = [
        format!("https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{tag}"),
        format!(
            "https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{}",
            version.trim()
        ),
    ];

    for url in candidates {
        let req = state
            .http_client
            .get(&url)
            .header("Accept", "application/vnd.github+json")
            .timeout(Duration::from_secs(5));
        if let Ok(resp) = req.send().await {
            if resp.status().is_success() {
                if let Ok(parsed) = resp.json::<GithubReleaseResponse>().await {
                    return Some(parsed);
                }
            }
        }
    }
    None
}

pub async fn check_for_update(
    app: &AppHandle,
    state: &AppState,
    silent: bool,
) -> Result<AppUpdateState, String> {
    {
        let current = get_state(state);
        if matches!(
            current.phase.as_str(),
            "checking" | "downloading" | "verifying" | "installing"
        ) {
            return Ok(current);
        }
        // If an update is already staged and ready to install, keep it unless manually re-checked.
        if silent && current.phase == "ready" {
            return Ok(current);
        }
    }

    let previous_phase = get_state(state).phase;
    if !silent {
        update_and_emit(app, state, |s| {
            s.phase = "checking".to_string();
            s.error = None;
        });
    }

    let app_for_exit = app.clone();
    let updater = app
        .updater_builder()
        .timeout(Duration::from_secs(20))
        .on_before_exit(move || {
            let handle = app_for_exit.clone();
            tauri::async_runtime::block_on(async move {
                let st = handle.state::<AppState>();
                crate::mcp::stop_server(&st).await;
                llama_swap::stop_external_log_stream(&st).await;
                llama_swap::stop_session_router(&st).await;
            });
            app_for_exit.cleanup_before_exit();
        })
        .build()
        .map_err(|e| {
            let msg = humanize_updater_error(&e.to_string());
            if !silent {
                update_and_emit(app, state, |s| {
                    s.phase = "error".to_string();
                    s.error = Some(msg.clone());
                });
            }
            msg
        })?;

    match updater.check().await {
        Ok(Some(update)) => {
            let checked_at = Utc::now().to_rfc3339();
            let fallback_notes = update.body.clone().unwrap_or_default();
            let fallback_date = update.date.map(|d| d.to_string());
            let mut release_url = default_release_url(&update.version);
            let mut notes = fallback_notes;
            let mut published_at = fallback_date;

            if let Some(gh) = fetch_github_release_metadata(state, &update.version).await {
                if let Some(body) = gh.body {
                    if !body.trim().is_empty() {
                        notes = body;
                    }
                }
                if let Some(url) = gh.html_url {
                    if !url.trim().is_empty() {
                        release_url = url;
                    }
                }
                if let Some(pub_at) = gh.published_at {
                    if !pub_at.trim().is_empty() {
                        published_at = Some(pub_at);
                    }
                }
            }

            let info = AppUpdateInfo {
                current_version: update.current_version.clone(),
                version: update.version.clone(),
                published_at,
                notes,
                release_url,
            };

            let mut already_ready = false;
            let mut ready_bytes_len = 0u64;
            {
                let mut pending = state.updater.pending.lock().await;
                if let Some(existing) = pending.as_mut() {
                    if existing.info.version == info.version && existing.bytes.is_some() {
                        existing.info = info.clone();
                        already_ready = true;
                        ready_bytes_len = existing.bytes.as_ref().map_or(0, |b| b.len() as u64);
                    } else {
                        *pending = Some(PendingUpdate {
                            update,
                            info: info.clone(),
                            bytes: None,
                        });
                    }
                } else {
                    *pending = Some(PendingUpdate {
                        update,
                        info: info.clone(),
                        bytes: None,
                    });
                }
            }

            let next = update_and_emit(app, state, |s| {
                s.last_checked_at = Some(checked_at);
                s.info = Some(info);
                s.error = None;
                if already_ready {
                    s.phase = "ready".to_string();
                    s.downloaded_bytes = ready_bytes_len;
                    s.total_bytes = ready_bytes_len;
                } else {
                    s.phase = "available".to_string();
                    s.downloaded_bytes = 0;
                    s.total_bytes = 0;
                }
            });

            Ok(next)
        }
        Ok(None) => {
            let checked_at = Utc::now().to_rfc3339();
            *state.updater.pending.lock().await = None;
            let next = update_and_emit(app, state, |s| {
                s.phase = "up_to_date".to_string();
                s.last_checked_at = Some(checked_at);
                s.downloaded_bytes = 0;
                s.total_bytes = 0;
                s.info = None;
                s.error = None;
            });
            Ok(next)
        }
        Err(err) => {
            let raw = err.to_string();
            let msg = humanize_updater_error(&raw);
            state.push_log("warn", format!("Update check failed: {raw}"));
            if silent {
                let current = update_and_emit(app, state, |s| {
                    if s.phase == "checking" {
                        s.phase = previous_phase;
                    }
                });
                Ok(current)
            } else {
                update_and_emit(app, state, |s| {
                    s.phase = "error".to_string();
                    s.error = Some(msg.clone());
                });
                Err(msg)
            }
        }
    }
}

pub async fn download_update(app: &AppHandle, state: &AppState) -> Result<AppUpdateState, String> {
    let (update, info) = {
        let current = get_state(state);
        if matches!(
            current.phase.as_str(),
            "downloading" | "verifying" | "installing"
        ) {
            return Ok(current);
        }
        let pending = state.updater.pending.lock().await;
        match pending.as_ref() {
            Some(p) if p.bytes.is_some() => {
                let len = p.bytes.as_ref().map_or(0, |b| b.len() as u64);
                let next = update_and_emit(app, state, |s| {
                    s.phase = "ready".to_string();
                    s.downloaded_bytes = len;
                    s.total_bytes = len;
                    s.error = None;
                });
                return Ok(next);
            }
            Some(p) => (p.update.clone(), p.info.clone()),
            None => {
                return Err("No pending update found. Check for updates first.".to_string());
            }
        }
    };

    let token = CancellationToken::new();
    {
        let mut guard = state.updater.cancel_token.lock().unwrap();
        *guard = Some(token.clone());
    }

    update_and_emit(app, state, |s| {
        s.phase = "downloading".to_string();
        s.downloaded_bytes = 0;
        s.total_bytes = 0;
        s.error = None;
    });

    let downloaded = Arc::new(AtomicU64::new(0));
    let total = Arc::new(AtomicU64::new(0));
    let last_emit = Arc::new(Mutex::new(Instant::now() - Duration::from_secs(1)));

    let app_chunk = app.clone();
    let state_chunk = state.clone();
    let downloaded_chunk = downloaded.clone();
    let total_chunk = total.clone();
    let last_emit_chunk = last_emit.clone();

    let app_finish = app.clone();
    let state_finish = state.clone();
    let downloaded_finish = downloaded.clone();
    let total_finish = total.clone();

    let download_fut = update.download(
        move |chunk_len, content_len| {
            let dl =
                downloaded_chunk.fetch_add(chunk_len as u64, Ordering::Relaxed) + chunk_len as u64;
            let tot = content_len.unwrap_or(0);
            if tot > 0 {
                total_chunk.store(tot, Ordering::Relaxed);
            }

            let should_emit = {
                let mut last = last_emit_chunk.lock().unwrap();
                if last.elapsed() >= Duration::from_millis(120) || (tot > 0 && dl >= tot) {
                    *last = Instant::now();
                    true
                } else {
                    false
                }
            };

            if should_emit {
                let effective_total = total_chunk.load(Ordering::Relaxed);
                update_and_emit(&app_chunk, &state_chunk, |s| {
                    if s.phase == "downloading" {
                        s.downloaded_bytes = dl;
                        s.total_bytes = effective_total;
                    }
                });
            }
        },
        move || {
            let dl = downloaded_finish.load(Ordering::Relaxed);
            let tot = total_finish.load(Ordering::Relaxed).max(dl);
            update_and_emit(&app_finish, &state_finish, |s| {
                if s.phase == "downloading" {
                    s.phase = "verifying".to_string();
                    s.downloaded_bytes = dl;
                    s.total_bytes = tot;
                }
            });
        },
    );

    let outcome = tokio::select! {
        biased;
        _ = token.cancelled() => Err("Update download cancelled".to_string()),
        res = download_fut => res.map_err(|e| humanize_updater_error(&e.to_string())),
    };

    {
        let mut guard = state.updater.cancel_token.lock().unwrap();
        *guard = None;
    }

    match outcome {
        Ok(bytes) => {
            let size = bytes.len() as u64;
            {
                let mut pending = state.updater.pending.lock().await;
                if let Some(p) = pending.as_mut() {
                    if p.info.version == info.version {
                        p.bytes = Some(bytes);
                    }
                }
            }
            let next = update_and_emit(app, state, |s| {
                s.phase = "ready".to_string();
                s.downloaded_bytes = size;
                s.total_bytes = size;
                s.error = None;
            });
            state.push_log(
                "info",
                format!("Downloaded and verified Tonic v{}", info.version),
            );
            Ok(next)
        }
        Err(err) if err == "Update download cancelled" => {
            let next = update_and_emit(app, state, |s| {
                s.phase = if s.info.is_some() {
                    "available".to_string()
                } else {
                    "idle".to_string()
                };
                s.downloaded_bytes = 0;
                s.total_bytes = 0;
                s.error = None;
            });
            Ok(next)
        }
        Err(msg) => {
            state.push_log("error", format!("App update download failed: {msg}"));
            update_and_emit(app, state, |s| {
                s.phase = "error".to_string();
                s.error = Some(msg.clone());
            });
            Err(msg)
        }
    }
}

pub fn cancel_download(app: &AppHandle, state: &AppState) -> AppUpdateState {
    if let Ok(guard) = state.updater.cancel_token.lock() {
        if let Some(token) = guard.as_ref() {
            token.cancel();
        }
    }
    update_and_emit(app, state, |s| {
        if s.phase == "downloading" || s.phase == "verifying" {
            s.phase = if s.info.is_some() {
                "available".to_string()
            } else {
                "idle".to_string()
            };
            s.downloaded_bytes = 0;
            s.total_bytes = 0;
            s.error = None;
        }
    })
}

pub async fn install_update(app: &AppHandle, state: &AppState) -> Result<(), String> {
    let (update, bytes, version) = {
        let pending = state.updater.pending.lock().await;
        match pending.as_ref() {
            Some(p) => match p.bytes.as_ref() {
                Some(b) => (p.update.clone(), b.clone(), p.info.version.clone()),
                None => {
                    return Err(
                        "Update has not been downloaded yet. Download the update first."
                            .to_string(),
                    );
                }
            },
            None => {
                return Err("No downloaded update is ready to install.".to_string());
            }
        }
    };

    update_and_emit(app, state, |s| {
        s.phase = "installing".to_string();
        s.error = None;
    });

    state.push_log(
        "info",
        format!("Preparing to install Tonic v{version}; stopping active tasks..."),
    );

    // Cancel active backend/model downloads and active chat streams cleanly.
    state.active_downloads.cancel_all();
    if let Ok(mut streams) = state.active_chat_streams.lock() {
        for (_, cancel_tx) in streams.drain() {
            let _ = cancel_tx.send(());
        }
    }

    // Independent routers serve other clients during UI updates.
    crate::mcp::stop_server(state).await;
    llama_swap::stop_external_log_stream(state).await;
    llama_swap::stop_session_router(state).await;

    let install_result = tokio::task::spawn_blocking(move || update.install(bytes))
        .await
        .map_err(|e| e.to_string())?;

    if let Err(err) = install_result {
        let msg = humanize_updater_error(&err.to_string());
        state.push_log("error", format!("Failed to install Tonic update: {msg}"));
        update_and_emit(app, state, |s| {
            s.phase = "error".to_string();
            s.error = Some(msg.clone());
        });
        return Err(msg);
    }

    Ok(())
}
