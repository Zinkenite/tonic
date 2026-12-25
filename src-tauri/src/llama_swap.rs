use crate::backends::find_installed_binary_for_backend;
use crate::models::scan_local_models;
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterStatus {
    pub running: bool,
    pub managed_by_tonic: bool,
    pub endpoint_url: String,
    pub ui_url: String,
    pub binary_path: Option<String>,
    pub version: Option<String>,
    pub running_models: Vec<String>,
    pub config_path: String,
}

#[derive(Debug, Serialize)]
struct SwapConfig {
    #[serde(rename = "healthCheckTimeout")]
    health_check_timeout: u32,
    models: BTreeMap<String, SwapModelEntry>,
}

#[derive(Debug, Serialize)]
struct SwapModelEntry {
    cmd: String,
    ttl: u32,
    #[serde(rename = "checkEndpoint", skip_serializing_if = "Option::is_none")]
    check_endpoint: Option<String>,
}

pub fn detect_llama_swap_binary(state: &AppState) -> Option<String> {
    if let Ok(settings) = state.settings.lock() {
        if !settings.llama_swap_path.trim().is_empty()
            && Path::new(&settings.llama_swap_path).exists()
        {
            return Some(settings.llama_swap_path.clone());
        }
    }

    // Check Tonic-installed llama-swap
    if let Some(p) = find_installed_binary_for_backend(state, "llama-swap", None) {
        return Some(p);
    }

    // Check PATH
    if let Ok(p) = which::which("llama-swap") {
        return Some(p.to_string_lossy().to_string());
    }

    // Check WinGet packages folder on Windows
    if let Some(local_app) = dirs::data_local_dir() {
        let winget_pkgs = local_app.join("Microsoft").join("WinGet").join("Packages");
        if let Ok(entries) = fs::read_dir(&winget_pkgs) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("mostlygeek.llama-swap") {
                    let candidate = entry.path().join("llama-swap.exe");
                    if candidate.exists() {
                        return Some(candidate.to_string_lossy().to_string());
                    }
                }
            }
        }
        let winget_link = local_app
            .join("Microsoft")
            .join("WinGet")
            .join("Links")
            .join("llama-swap.exe");
        if winget_link.exists() {
            return Some(winget_link.to_string_lossy().to_string());
        }
    }

    None
}

pub fn probe_llama_swap_version(binary_path: &str) -> Option<String> {
    let mut cmd = std::process::Command::new(binary_path);
    cmd.arg("--version");
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = cmd.output().ok()?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for token in text.split_whitespace() {
        if token.starts_with('v') && token.len() > 1 && token[1..].chars().all(|c| c.is_ascii_digit() || c == '.') {
            return Some(token.to_string());
        }
    }
    None
}

pub fn build_config_yaml(state: &AppState) -> Result<String, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let custom_backends = state
        .custom_backends
        .lock()
        .map_err(|e| e.to_string())?
        .clone();
    let local_models = scan_local_models(state);

    let mut models_map = BTreeMap::new();

    for m in local_models {
        let ttl = m.ttl_secs.unwrap_or(settings.default_ttl_secs);

        // If user explicitly provided a full custom command, honor it verbatim
        if let Some(custom) = &m.custom_cmd {
            if !custom.trim().is_empty() {
                models_map.insert(
                    m.id.clone(),
                    SwapModelEntry {
                        cmd: custom.trim().to_string(),
                        ttl,
                        check_endpoint: None,
                    },
                );
                continue;
            }
        }

        // Check custom backends first
        if let Some(cb) = custom_backends.iter().find(|c| c.id == m.backend_id) {
            let expanded = cb
                .args_template
                .replace("{model}", &format!("\"{}\"", m.file_path))
                .replace("{port}", "${PORT}");
            let mut cmd = format!("\"{}\" {}", cb.executable_path, expanded);
            if !m.extra_args.trim().is_empty() {
                cmd.push(' ');
                cmd.push_str(m.extra_args.trim());
            }
            models_map.insert(
                m.id.clone(),
                SwapModelEntry {
                    cmd,
                    ttl,
                    check_endpoint: if cb.check_endpoint.trim().is_empty() {
                        None
                    } else {
                        Some(cb.check_endpoint.clone())
                    },
                },
            );
            continue;
        }

        let Some(bin_path) =
            find_installed_binary_for_backend(state, &m.backend_id, m.variant_id.as_deref())
        else {
            continue;
        };

        let (cmd, check_endpoint) = match m.backend_id.as_str() {
            "llama.cpp" | "ik_llama.cpp" => {
                let mut parts = vec![
                    format!("\"{}\"", bin_path),
                    "--port ${PORT}".to_string(),
                    format!("-m \"{}\"", m.file_path),
                ];
                if let Some(ctx) = m.ctx_size {
                    parts.push(format!("-c {}", ctx));
                }
                if let Some(ngl) = m.gpu_layers {
                    parts.push(format!("-ngl {}", ngl));
                }
                if m.task == "embed" {
                    parts.push("--embedding".to_string());
                }
                if !m.extra_args.trim().is_empty() {
                    parts.push(m.extra_args.trim().to_string());
                }
                (parts.join(" "), Some("/health".to_string()))
            }
            "whisper.cpp" => {
                let mut parts = vec![
                    format!("\"{}\"", bin_path),
                    "--port ${PORT}".to_string(),
                    format!("-m \"{}\"", m.file_path),
                ];
                if !m.extra_args.trim().is_empty() {
                    parts.push(m.extra_args.trim().to_string());
                }
                (parts.join(" "), Some("/".to_string()))
            }
            "sherpa-onnx" => {
                let mut parts = vec![
                    format!("\"{}\"", bin_path),
                    "--port=${PORT}".to_string(),
                ];
                if !m.extra_args.trim().is_empty() {
                    parts.push(m.extra_args.trim().to_string());
                }
                (parts.join(" "), None)
            }
            "stable-diffusion.cpp" => {
                let mut parts = vec![
                    format!("\"{}\"", bin_path),
                    "--listen-port ${PORT}".to_string(),
                    format!("-m \"{}\"", m.file_path),
                ];
                if !m.extra_args.trim().is_empty() {
                    parts.push(m.extra_args.trim().to_string());
                }
                (parts.join(" "), None)
            }
            _ => continue,
        };

        models_map.insert(
            m.id.clone(),
            SwapModelEntry {
                cmd,
                ttl,
                check_endpoint,
            },
        );
    }

    let cfg = SwapConfig {
        health_check_timeout: 180,
        models: models_map,
    };

    let yaml = serde_yaml::to_string(&cfg).map_err(|e| e.to_string())?;
    Ok(format!(
        "# Auto-generated by Tonic — edits are watched live by llama-swap\n{}",
        yaml
    ))
}

pub fn write_config_yaml(state: &AppState) -> Result<PathBuf, String> {
    let yaml = build_config_yaml(state)?;
    let path = state.config_yaml_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(&path, yaml).map_err(|e| e.to_string())?;
    Ok(path)
}

pub async fn start_router(app: &AppHandle, state: &AppState) -> Result<RouterStatus, String> {
    let binary = detect_llama_swap_binary(state)
        .ok_or_else(|| "llama-swap binary not found. Install it from the Backends tab or set its path in Settings.".to_string())?;

    let config_path = write_config_yaml(state)?;
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };

    // Stop any existing managed instance first
    stop_router(state).await?;

    let listen_addr = format!("{}:{}", host, port);
    let mut cmd = Command::new(&binary);
    cmd.args([
        "--config",
        &config_path.to_string_lossy(),
        "--watch-config",
        "--listen",
        &listen_addr,
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start llama-swap: {}", e))?;

    let line = state.push_log(
        "info",
        format!("Started llama-swap on http://{}", listen_addr),
    );
    let _ = app.emit("router-log", line);

    if let Some(stdout) = child.stdout.take() {
        let app_clone = app.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout).lines();
            while let Ok(Some(msg)) = reader.next_line().await {
                let state = app_clone.state::<AppState>();
                let log = state.push_log("info", msg);
                let _ = app_clone.emit("router-log", log);
            }
        });
    }

    if let Some(stderr) = child.stderr.take() {
        let app_clone = app.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            while let Ok(Some(msg)) = reader.next_line().await {
                let state = app_clone.state::<AppState>();
                let log = state.push_log("warn", msg);
                let _ = app_clone.emit("router-log", log);
            }
        });
    }

    {
        let mut guard = state.router_child.lock().await;
        *guard = Some(child);
    }

    // Give llama-swap a short moment to bind the socket
    tokio::time::sleep(std::time::Duration::from_millis(450)).await;
    Ok(get_router_status(state).await)
}

pub async fn stop_router(state: &AppState) -> Result<(), String> {
    let mut guard = state.router_child.lock().await;
    if let Some(mut child) = guard.take() {
        let _ = child.kill().await;
        let _ = child.wait().await;
        state.push_log("info", "Stopped llama-swap router");
    }
    Ok(())
}

pub async fn get_router_status(state: &AppState) -> RouterStatus {
    let (host, port) = state
        .settings
        .lock()
        .map(|s| (s.listen_host.clone(), s.listen_port))
        .unwrap_or_else(|_| ("127.0.0.1".to_string(), 8080));

    let base_url = format!("http://{}:{}", host, port);
    let endpoint_url = format!("{}/v1", base_url);
    let ui_url = format!("{}/ui/", base_url);
    let binary_path = detect_llama_swap_binary(state);
    let version = binary_path.as_deref().and_then(probe_llama_swap_version);
    let config_path = state.config_yaml_path().to_string_lossy().to_string();

    let managed_by_tonic = {
        let mut guard = state.router_child.lock().await;
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => true,
                _ => {
                    *guard = None;
                    false
                }
            }
        } else {
            false
        }
    };

    // Probe running models from llama-swap HTTP API
    let mut running = false;
    let mut running_models = Vec::new();

    if let Ok(resp) = state
        .http_client
        .get(format!("{}/running", base_url))
        .timeout(std::time::Duration::from_millis(900))
        .send()
        .await
    {
        if resp.status().is_success() {
            running = true;
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                if let Some(arr) = val.get("running").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(m) = item.get("model").and_then(|v| v.as_str()) {
                            running_models.push(m.to_string());
                        } else if let Some(s) = item.as_str() {
                            running_models.push(s.to_string());
                        }
                    }
                }
            }
        }
    } else if managed_by_tonic {
        running = true;
    }

    RouterStatus {
        running,
        managed_by_tonic,
        endpoint_url,
        ui_url,
        binary_path,
        version,
        running_models,
        config_path,
    }
}

pub async fn load_model(state: &AppState, model_id: &str) -> Result<String, String> {
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };
    let _ = write_config_yaml(state);
    // Hitting /upstream/<model>/health triggers llama-swap to load the model on demand
    let url = format!("http://{}:{}/upstream/{}/health", host, port, model_id);
    let resp = state
        .http_client
        .get(&url)
        .timeout(std::time::Duration::from_secs(180))
        .send()
        .await
        .map_err(|e| format!("Failed to reach llama-swap (is the router running?): {}", e))?;

    if resp.status().is_success() || resp.status().as_u16() == 404 {
        // 404 on /health still means the upstream server started and responded
        Ok(format!("Model '{}' loaded", model_id))
    } else {
        let body = resp.text().await.unwrap_or_default();
        Err(format!("Failed to load '{}': {}", model_id, body))
    }
}

pub async fn unload_model(state: &AppState, model_id: &str) -> Result<(), String> {
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };
    let url = format!("http://{}:{}/api/models/unload/{}", host, port, model_id);
    let resp = state
        .http_client
        .post(&url)
        .send()
        .await
        .map_err(|e| format!("Failed to unload '{}': {}", model_id, e))?;
    if !resp.status().is_success() {
        return Err(format!("llama-swap returned {}", resp.status()));
    }
    Ok(())
}

pub async fn unload_all_models(state: &AppState) -> Result<(), String> {
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };
    let url = format!("http://{}:{}/api/models/unload", host, port);
    let resp = state
        .http_client
        .post(&url)
        .send()
        .await
        .map_err(|e| format!("Failed to unload all models: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("llama-swap returned {}", resp.status()));
    }
    Ok(())
}

use tauri::Manager;
