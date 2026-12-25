mod backends;
mod llama_swap;
mod models;
mod monitor;
mod state;

use crate::backends::BackendsPayload;
use crate::llama_swap::RouterStatus;
use crate::models::{DetectedModelDir, HfModelDetail, HfModelSummary, LocalModel};
use crate::monitor::SystemSnapshot;
use crate::state::{
    AppSettings, AppState, CustomBackend, InstalledBackendRecord, LogLine, ModelOverride,
};
use std::sync::atomic::Ordering;
use tauri::{AppHandle, Manager, State};

#[tauri::command]
fn get_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    state
        .settings
        .lock()
        .map(|s| s.clone())
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn save_settings(state: State<'_, AppState>, settings: AppSettings) -> Result<AppSettings, String> {
    let _ = std::fs::create_dir_all(&settings.models_dir);
    let _ = std::fs::create_dir_all(&settings.backends_dir);
    {
        let mut guard = state.settings.lock().map_err(|e| e.to_string())?;
        *guard = settings.clone();
    }
    state.save_settings()?;
    let _ = llama_swap::write_config_yaml(&state);
    Ok(settings)
}

#[tauri::command]
async fn list_backends(
    state: State<'_, AppState>,
    force_refresh: bool,
) -> Result<BackendsPayload, String> {
    Ok(backends::list_backends(&state, force_refresh).await)
}

#[tauri::command]
async fn install_backend_variant(
    app: AppHandle,
    state: State<'_, AppState>,
    backend_id: String,
    variant_id: String,
) -> Result<InstalledBackendRecord, String> {
    backends::install_backend_variant(&app, &state, &backend_id, &variant_id).await
}

#[tauri::command]
fn uninstall_backend_variant(
    state: State<'_, AppState>,
    backend_id: String,
    variant_id: String,
) -> Result<(), String> {
    backends::uninstall_backend_variant(&state, &backend_id, &variant_id)
}

#[tauri::command]
fn add_custom_backend(
    state: State<'_, AppState>,
    backend: CustomBackend,
) -> Result<Vec<CustomBackend>, String> {
    let list = {
        let mut guard = state.custom_backends.lock().map_err(|e| e.to_string())?;
        guard.retain(|b| b.id != backend.id);
        guard.push(backend);
        guard.clone()
    };
    state.save_custom_backends()?;
    let _ = llama_swap::write_config_yaml(&state);
    Ok(list)
}

#[tauri::command]
fn remove_custom_backend(
    state: State<'_, AppState>,
    backend_id: String,
) -> Result<Vec<CustomBackend>, String> {
    let list = {
        let mut guard = state.custom_backends.lock().map_err(|e| e.to_string())?;
        guard.retain(|b| b.id != backend_id);
        guard.clone()
    };
    state.save_custom_backends()?;
    let _ = llama_swap::write_config_yaml(&state);
    Ok(list)
}

#[tauri::command]
fn scan_local_models(state: State<'_, AppState>) -> Result<Vec<LocalModel>, String> {
    Ok(models::scan_local_models(&state))
}

#[tauri::command]
fn save_model_override(state: State<'_, AppState>, model_override: ModelOverride) -> Result<(), String> {
    models::save_model_override(&state, model_override)
}

#[tauri::command]
fn delete_local_model(
    state: State<'_, AppState>,
    model_id: String,
    file_path: String,
) -> Result<(), String> {
    models::delete_local_model(&state, &model_id, &file_path)
}

#[tauri::command]
fn detect_existing_model_dirs(state: State<'_, AppState>) -> Result<Vec<DetectedModelDir>, String> {
    Ok(models::detect_existing_model_dirs(&state))
}

#[tauri::command]
async fn search_huggingface(
    state: State<'_, AppState>,
    query: String,
    format_filter: String,
    sort: String,
    limit: u32,
) -> Result<Vec<HfModelSummary>, String> {
    models::search_huggingface(&state, &query, &format_filter, &sort, limit).await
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
    models::download_hf_file(&app, &state, &repo_id, &filename, expected_size).await
}

#[tauri::command]
fn cancel_download(state: State<'_, AppState>, download_id: String) -> Result<(), String> {
    if let Ok(map) = state.active_downloads.lock() {
        if let Some(flag) = map.get(&download_id) {
            flag.store(true, Ordering::Relaxed);
        }
    }
    Ok(())
}

#[tauri::command]
async fn get_router_status(state: State<'_, AppState>) -> Result<RouterStatus, String> {
    Ok(llama_swap::get_router_status(&state).await)
}

#[tauri::command]
async fn start_router(app: AppHandle, state: State<'_, AppState>) -> Result<RouterStatus, String> {
    llama_swap::start_router(&app, &state).await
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
async fn unload_model(state: State<'_, AppState>, model_id: String) -> Result<(), String> {
    llama_swap::unload_model(&state, &model_id).await
}

#[tauri::command]
async fn unload_all_models(state: State<'_, AppState>) -> Result<(), String> {
    llama_swap::unload_all_models(&state).await
}

#[tauri::command]
fn get_generated_config_yaml(state: State<'_, AppState>) -> Result<String, String> {
    llama_swap::build_config_yaml(&state)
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
fn get_system_snapshot(state: State<'_, AppState>) -> Result<SystemSnapshot, String> {
    let models_dir = state
        .settings
        .lock()
        .map(|s| s.models_dir.clone())
        .unwrap_or_default();
    Ok(monitor::collect_system_snapshot(&models_dir))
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
    let _ = llama_swap::write_config_yaml(&app_state);

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(app_state)
        .setup(|app| {
            let handle = app.handle().clone();
            let auto_start = app
                .state::<AppState>()
                .settings
                .lock()
                .map(|s| s.auto_start_router)
                .unwrap_or(false);
            if auto_start {
                tauri::async_runtime::spawn(async move {
                    let state = handle.state::<AppState>();
                    let _ = llama_swap::start_router(&handle, &state).await;
                });
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                let handle = window.app_handle().clone();
                tauri::async_runtime::block_on(async move {
                    let state = handle.state::<AppState>();
                    let _ = llama_swap::stop_router(&state).await;
                });
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            list_backends,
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
            cancel_download,
            get_router_status,
            start_router,
            stop_router,
            load_model,
            unload_model,
            unload_all_models,
            get_generated_config_yaml,
            get_router_logs,
            clear_router_logs,
            get_system_snapshot,
            open_in_explorer,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Tonic");
}
