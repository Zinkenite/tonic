mod adapters;
mod advisor;
mod archives;
mod audio;
mod backends;
mod capabilities;
mod chat;
mod downloads;
mod inventory;
mod llama_swap;
mod mcp;
mod models;
mod monitor;
mod nvidia;
mod persistence;
mod state;
mod updater;

pub use llama_swap::run_start_router_detached;

use crate::audio::{
    AudioModelLiveInfo, AudioSpeechTestRequest, AudioSpeechTestResult,
    AudioTranscriptionTestRequest, AudioTranscriptionTestResult,
};
use crate::backends::BackendsPayload;
use crate::capabilities::ModelCapabilities;
use crate::chat::{ChatConversation, ChatConversationSummary, ChatStreamRequest};
use crate::llama_swap::{ModelTestResult, RouterStatus};
use crate::mcp::McpServerStatus;
use crate::models::{DetectedModelDir, HfModelDetail, HfModelSummary, LocalModel};
use crate::monitor::SystemSnapshot;
use crate::state::{
    AppSettings, AppState, CustomBackend, InstalledBackendRecord, LogLine, ModelOverride,
};
use crate::updater::AppUpdateState;

use tauri::{AppHandle, Emitter, Listener, Manager, State};

#[tauri::command]
fn get_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    state
        .settings
        .lock()
        .map(|s| s.clone())
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn save_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<AppSettings, String> {
    let st = state.inner().clone();
    let saved = tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&settings.models_dir).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&settings.backends_dir).map_err(|e| e.to_string())?;
        llama_swap::sync_windows_startup(settings.start_router_on_windows_startup)?;
        st.update(&st.settings, "settings.json", |s| *s = settings.clone())?;
        st.model_capabilities_cache.lock().unwrap().clear();
        llama_swap::write_config_yaml(&st)?;
        Ok::<AppSettings, String>(settings)
    })
    .await
    .map_err(|e| e.to_string())??;
    mcp::sync_server(&app, &state).await;
    Ok(saved)
}

#[tauri::command]
async fn get_mcp_status(state: State<'_, AppState>) -> Result<McpServerStatus, String> {
    Ok(mcp::get_status(&state).await)
}

#[tauri::command]
async fn list_backends(
    state: State<'_, AppState>,
    force_refresh: bool,
    local_only: Option<bool>,
) -> Result<BackendsPayload, String> {
    Ok(backends::list_backends(&state, force_refresh, local_only.unwrap_or(false)).await)
}

#[tauri::command]
async fn probe_backend(
    state: State<'_, AppState>,
    backend_id: String,
    variant_id: String,
) -> Result<String, String> {
    let (path, _) =
        backends::find_installed_backend_binary_and_variant(&state, &backend_id, Some(&variant_id))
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
    if backend_id == "rustingstrata" {
        let rt = llama_swap::inspect_rustingstrata_runtime(&state);
        return Ok(format!(
            "RustingStrata launched successfully. {}",
            rt.probe_summary()
        ));
    }
    if backend_id == "basalt-ampere" {
        let rt = llama_swap::inspect_basalt_runtime(&state);
        return Ok(format!(
            "Basalt-Ampere launched successfully. {}",
            rt.probe_summary()
        ));
    }
    Ok(format!(
        "{backend_id} ({variant_id}) launched successfully. Model loading was not tested."
    ))
}

#[tauri::command]
async fn setup_basalt_runtime(state: State<'_, AppState>) -> Result<String, String> {
    let state_clone = state.inner().clone();
    let result =
        tokio::task::spawn_blocking(move || llama_swap::setup_basalt_runtime(&state_clone))
            .await
            .map_err(|e| format!("Basalt runtime setup task failed: {e}"))??;
    let _ = llama_swap::sync_config(&state).await;
    Ok(result)
}

#[tauri::command]
async fn install_backend_variant(
    app: AppHandle,
    state: State<'_, AppState>,
    backend_id: String,
    variant_id: String,
) -> Result<InstalledBackendRecord, String> {
    backends::install_backend_variant(&app, &state, &backend_id, &variant_id)
        .await
        .inspect_err(|err| {
            report_download_error(
                &app,
                format!("backend:{backend_id}:{variant_id}"),
                "backend",
                &backend_id,
                err,
            )
        })
}

#[tauri::command]
async fn uninstall_backend_variant(
    state: State<'_, AppState>,
    backend_id: String,
    variant_id: String,
) -> Result<(), String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        backends::uninstall_backend_variant(&state, &backend_id, &variant_id)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn add_custom_backend(
    state: State<'_, AppState>,
    backend: CustomBackend,
) -> Result<Vec<CustomBackend>, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let list = state.update(&state.custom_backends, "custom_backends.json", |guard| {
            guard.retain(|b| b.id != backend.id);
            guard.push(backend);
        })?;
        llama_swap::write_config_yaml(&state)?;
        Ok(list)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn remove_custom_backend(
    state: State<'_, AppState>,
    backend_id: String,
) -> Result<Vec<CustomBackend>, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let list = state.update(&state.custom_backends, "custom_backends.json", |guard| {
            guard.retain(|b| b.id != backend_id);
        })?;
        llama_swap::write_config_yaml(&state)?;
        Ok(list)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn scan_local_models(
    force_refresh: Option<bool>,
    state: State<'_, AppState>,
) -> Result<Vec<LocalModel>, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        if force_refresh.unwrap_or(true) {
            models::invalidate(&state);
        }
        Ok(models::scan_local_models(&state))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn save_model_override(
    state: State<'_, AppState>,
    model_override: ModelOverride,
) -> Result<(), String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        if let Ok(mut cache) = state.model_capabilities_cache.lock() {
            cache.remove(&model_override.id);
        }
        models::save_model_override(&state, model_override)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn delete_local_model(
    state: State<'_, AppState>,
    model_id: String,
    file_path: String,
) -> Result<(), String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || models::delete_local_model(&state, &model_id, &file_path))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn detect_existing_model_dirs(
    state: State<'_, AppState>,
) -> Result<Vec<DetectedModelDir>, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || Ok(models::detect_existing_model_dirs(&state)))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn search_huggingface(
    state: State<'_, AppState>,
    query: String,
    format_filter: String,
    sort: String,
    limit: u32,
    task_filter: Option<String>,
    filters: Option<models::HfSearchFilters>,
) -> Result<Vec<HfModelSummary>, String> {
    models::search_huggingface(
        &state,
        &query,
        &format_filter,
        &sort,
        limit,
        task_filter.as_deref(),
        filters.as_ref(),
    )
    .await
}

#[tauri::command]
async fn get_hf_model_detail(
    state: State<'_, AppState>,
    repo_id: String,
) -> Result<HfModelDetail, String> {
    models::get_hf_model_detail(&state, &repo_id).await
}

#[tauri::command]
async fn download_hf_file(
    app: AppHandle,
    state: State<'_, AppState>,
    repo_id: String,
    filename: String,
    expected_size: u64,
) -> Result<String, String> {
    models::download_hf_file(&app, &state, &repo_id, &filename, expected_size)
        .await
        .inspect_err(|err| {
            report_download_error(
                &app,
                format!("model:{repo_id}/{filename}"),
                "model",
                &filename,
                err,
            )
        })
}

#[tauri::command]
async fn download_hf_repo_bundle(
    app: AppHandle,
    state: State<'_, AppState>,
    repo_id: String,
) -> Result<String, String> {
    models::download_hf_repo_bundle(&app, &state, &repo_id)
        .await
        .inspect_err(|err| {
            report_download_error(
                &app,
                format!("model:{repo_id}/__hf_bundle__"),
                "model",
                &repo_id,
                err,
            )
        })
}

#[tauri::command]
async fn test_audio_speech(
    app: AppHandle,
    state: State<'_, AppState>,
    request: AudioSpeechTestRequest,
) -> Result<AudioSpeechTestResult, String> {
    audio::test_audio_speech(&app, &state, request).await
}

#[tauri::command]
async fn test_audio_transcription(
    app: AppHandle,
    state: State<'_, AppState>,
    request: AudioTranscriptionTestRequest,
) -> Result<AudioTranscriptionTestResult, String> {
    audio::test_audio_transcription(&app, &state, request).await
}

#[tauri::command]
fn cancel_audio_test(state: State<'_, AppState>, request_id: String) -> Result<(), String> {
    audio::cancel_audio_test(&state, &request_id);
    Ok(())
}

#[tauri::command]
async fn get_audio_model_info(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<AudioModelLiveInfo, String> {
    Ok(audio::get_audio_model_info(&state, &model_id).await)
}

#[tauri::command]
fn save_audio_bytes(path: String, audio_base64: String) -> Result<(), String> {
    audio::save_audio_bytes(&path, &audio_base64)
}

fn report_download_error(app: &AppHandle, id: String, kind: &str, label: &str, err: &str) {
    if err == "Destination is already in use" {
        return;
    }
    let cancelled = err == "Download cancelled";
    let _ = app.emit(
        "download-progress",
        state::DownloadProgressEvent {
            id,
            kind: kind.into(),
            label: label.into(),
            downloaded_bytes: 0,
            total_bytes: 0,
            status: if cancelled { "cancelled" } else { "error" }.into(),
            error: (!cancelled).then(|| err.to_owned()),
        },
    );
}
#[tauri::command]
fn cancel_download(state: State<'_, AppState>, download_id: String) -> Result<(), String> {
    state.active_downloads.cancel(&download_id);
    Ok(())
}

#[tauri::command]
async fn get_router_status(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<RouterStatus, String> {
    let status = llama_swap::get_router_status(&state).await;
    llama_swap::sync_external_log_stream(&app, &state, &status).await;
    Ok(status)
}

#[tauri::command]
async fn start_router(
    restart: Option<bool>,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<RouterStatus, String> {
    if restart.unwrap_or(false) {
        llama_swap::start_router(&app, &state).await
    } else {
        llama_swap::ensure_router_running(&app, &state).await
    }
}

#[tauri::command]
async fn stop_router(state: State<'_, AppState>) -> Result<RouterStatus, String> {
    llama_swap::stop_router(&state).await?;
    Ok(llama_swap::get_router_status(&state).await)
}

#[tauri::command]
async fn load_model(state: State<'_, AppState>, model_id: String) -> Result<String, String> {
    llama_swap::load_model(&state, &model_id).await
}

#[tauri::command]
fn cancel_model_load(state: State<'_, AppState>, model_id: String) {
    if let Some(token) = state.pending_loads.lock().unwrap().get(&model_id) {
        token.cancel()
    }
}
#[tauri::command]
async fn unload_model(state: State<'_, AppState>, model_id: String) -> Result<(), String> {
    llama_swap::unload_model(&state, &model_id).await
}

#[tauri::command]
async fn unload_all_models(state: State<'_, AppState>) -> Result<(), String> {
    llama_swap::unload_all_models(&state).await
}

#[tauri::command]
async fn get_generated_config_yaml(state: State<'_, AppState>) -> Result<String, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || llama_swap::build_config_yaml(&state))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn get_model_config_yaml(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<String, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || llama_swap::build_model_config_yaml(&state, &model_id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn test_model_inference(
    state: State<'_, AppState>,
    model_id: String,
    prompt: String,
) -> Result<ModelTestResult, String> {
    llama_swap::test_model_inference(&state, &model_id, &prompt).await
}

#[tauri::command]
async fn test_hf_token(state: State<'_, AppState>, token: String) -> Result<String, String> {
    models::test_hf_token(&state, &token).await
}

#[tauri::command]
async fn kill_inference_process(state: State<'_, AppState>, pid: u32) -> Result<(), String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || monitor::kill_inference_process(&state, pid))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn get_router_logs(state: State<'_, AppState>) -> Result<Vec<LogLine>, String> {
    state
        .logs
        .lock()
        .map(|l| l.iter().cloned().collect())
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn clear_router_logs(state: State<'_, AppState>) -> Result<(), String> {
    if let Ok(mut l) = state.logs.lock() {
        l.clear();
    }
    Ok(())
}

#[tauri::command]
async fn get_system_snapshot(state: State<'_, AppState>) -> Result<SystemSnapshot, String> {
    monitor::collect_system_snapshot(&state).await
}

#[tauri::command]
async fn list_conversations(
    state: State<'_, AppState>,
) -> Result<Vec<ChatConversationSummary>, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || chat::list_conversations(&state))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn get_conversation(
    state: State<'_, AppState>,
    id: String,
) -> Result<ChatConversation, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || chat::get_conversation(&state, &id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn save_conversation(
    state: State<'_, AppState>,
    conversation: ChatConversation,
) -> Result<(), String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || chat::save_conversation(&state, &conversation))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn delete_conversation(state: State<'_, AppState>, id: String) -> Result<(), String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || chat::delete_conversation(&state, &id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn chat_stream_start(
    app: AppHandle,
    state: State<'_, AppState>,
    request: ChatStreamRequest,
) -> Result<(), String> {
    chat::start_chat_stream(&app, &state, request)
}

#[tauri::command]
fn chat_stream_cancel(state: State<'_, AppState>, stream_id: String) -> Result<(), String> {
    chat::cancel_chat_stream(&state, &stream_id)
}

#[tauri::command]
async fn get_model_capabilities(
    state: State<'_, AppState>,
    model_id: String,
) -> Result<ModelCapabilities, String> {
    Ok(capabilities::get_model_capabilities(&state, &model_id).await)
}

#[tauri::command]
fn get_app_update_state(state: State<'_, AppState>) -> Result<AppUpdateState, String> {
    Ok(updater::get_state(&state))
}

#[tauri::command]
async fn check_for_app_update(
    app: AppHandle,
    state: State<'_, AppState>,
    silent: Option<bool>,
) -> Result<AppUpdateState, String> {
    updater::check_for_update(&app, &state, silent.unwrap_or(false)).await
}

#[tauri::command]
async fn download_app_update(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<AppUpdateState, String> {
    updater::download_update(&app, &state).await
}

#[tauri::command]
fn cancel_app_update_download(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<AppUpdateState, String> {
    Ok(updater::cancel_download(&app, &state))
}

#[tauri::command]
async fn install_app_update(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    updater::install_update(&app, &state).await
}

#[tauri::command]
fn open_in_explorer(path: String) -> Result<(), String> {
    let p = std::path::PathBuf::from(&path);
    let target = if p.is_file() {
        p.parent().unwrap_or(&p).to_path_buf()
    } else {
        p
    };
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer")
            .arg(target)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app_state = AppState::new();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(app_state)
        .setup(|app| {
            let dl_state = app.state::<AppState>().inner().clone();
            app.listen("download-progress", move |event| {
                if let Ok(ev) =
                    serde_json::from_str::<state::DownloadProgressEvent>(event.payload())
                {
                    mcp::record_download_status(&dl_state, ev);
                }
            });

            let handle = app.handle().clone();
            let auto_start = app
                .state::<AppState>()
                .settings
                .lock()
                .map(|s| s.auto_start_router)
                .unwrap_or(false);
            tauri::async_runtime::spawn(async move {
                let state = handle.state::<AppState>();
                mcp::sync_server(&handle, &state).await;
                let result = async {
                    llama_swap::sync_config(&state).await?;
                    if auto_start {
                        llama_swap::ensure_router_running(&handle, &state).await?;
                    }
                    Ok::<(), String>(())
                }
                .await;
                if let Err(err) = result {
                    let line = state.push_log("error", format!("Startup failed: {err}"));
                    let _ = handle.emit("router-log", line);
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                let handle = window.app_handle().clone();
                tauri::async_runtime::block_on(async move {
                    let state = handle.state::<AppState>();
                    advisor::cancel_active_trial();
                    mcp::stop_server(&state).await;
                    llama_swap::stop_external_log_stream(&state).await;
                    llama_swap::stop_session_router(&state).await;
                });
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            get_mcp_status,
            list_backends,
            advisor::advisor_trial,
            advisor::advisor_cancel_trial,
            advisor::rustingstrata_get_calibration,
            advisor::rustingstrata_calibrate,
            advisor::rustingstrata_delete_calibration,
            probe_backend,
            setup_basalt_runtime,
            install_backend_variant,
            uninstall_backend_variant,
            add_custom_backend,
            remove_custom_backend,
            scan_local_models,
            save_model_override,
            delete_local_model,
            detect_existing_model_dirs,
            search_huggingface,
            get_hf_model_detail,
            download_hf_file,
            download_hf_repo_bundle,
            cancel_download,
            test_audio_speech,
            test_audio_transcription,
            cancel_audio_test,
            get_audio_model_info,
            save_audio_bytes,
            get_router_status,
            start_router,
            stop_router,
            load_model,
            cancel_model_load,
            unload_model,
            unload_all_models,
            get_generated_config_yaml,
            get_model_config_yaml,
            test_model_inference,
            test_hf_token,
            kill_inference_process,
            get_router_logs,
            clear_router_logs,
            get_system_snapshot,
            open_in_explorer,
            list_conversations,
            get_conversation,
            save_conversation,
            delete_conversation,
            chat_stream_start,
            chat_stream_cancel,
            get_model_capabilities,
            get_app_update_state,
            check_for_app_update,
            download_app_update,
            cancel_app_update_download,
            install_app_update,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Tonic");
}

#[cfg(test)]
mod regression_tests;
