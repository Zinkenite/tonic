use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use tokio::process::Child;

pub const MAX_LOG_LINES: usize = 500;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSettings {
    pub models_dir: String,
    pub extra_model_dirs: Vec<String>,
    pub backends_dir: String,
    pub llama_swap_path: String,
    pub listen_host: String,
    pub listen_port: u16,
    pub default_ttl_secs: u32,
    pub auto_start_router: bool,
    pub hf_token: String,
    pub show_technical_details: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        let base_data = dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Tonic");
        let models_dir = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".tonic")
            .join("models");
        let backends_dir = base_data.join("backends");

        Self {
            models_dir: models_dir.to_string_lossy().to_string(),
            extra_model_dirs: Vec::new(),
            backends_dir: backends_dir.to_string_lossy().to_string(),
            llama_swap_path: String::new(),
            listen_host: "127.0.0.1".to_string(),
            listen_port: 8080,
            default_ttl_secs: 300,
            auto_start_router: false,
            hf_token: String::new(),
            show_technical_details: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ModelOverride {
    pub id: String,
    pub favorite: bool,
    pub backend_id: Option<String>,
    pub variant_id: Option<String>,
    pub ctx_size: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub extra_args: String,
    pub ttl_secs: Option<u32>,
    pub custom_cmd: Option<String>,
    pub task: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CustomBackend {
    pub id: String,
    pub name: String,
    pub category: String,
    pub executable_path: String,
    pub args_template: String,
    pub check_endpoint: String,
    pub supported_extensions: Vec<String>,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstalledBackendRecord {
    pub backend_id: String,
    pub variant_id: String,
    pub version: String,
    pub install_dir: String,
    pub executable_path: String,
    pub installed_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogLine {
    pub timestamp: String,
    pub level: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgressEvent {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub status: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CachedReleaseInfo {
    pub tag_name: String,
    pub published_at: String,
    pub html_url: String,
    pub assets: Vec<ReleaseAssetInfo>,
    pub fetched_at_unix: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReleaseAssetInfo {
    pub name: String,
    pub download_url: String,
    pub size: u64,
}

pub struct AppState {
    pub config_dir: PathBuf,
    pub settings: Mutex<AppSettings>,
    pub model_overrides: Mutex<HashMap<String, ModelOverride>>,
    pub installed_backends: Mutex<HashMap<String, InstalledBackendRecord>>,
    pub custom_backends: Mutex<Vec<CustomBackend>>,
    pub release_cache: Mutex<HashMap<String, CachedReleaseInfo>>,
    pub logs: Mutex<VecDeque<LogLine>>,
    pub router_child: tokio::sync::Mutex<Option<Child>>,
    pub active_downloads: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub http_client: reqwest::Client,
}

impl AppState {
    pub fn new() -> Self {
        let config_dir = dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Tonic");
        let _ = fs::create_dir_all(&config_dir);

        let settings: AppSettings = load_json(&config_dir.join("settings.json")).unwrap_or_default();
        let _ = fs::create_dir_all(&settings.models_dir);
        let _ = fs::create_dir_all(&settings.backends_dir);

        let model_overrides: HashMap<String, ModelOverride> =
            load_json(&config_dir.join("models.json")).unwrap_or_default();
        let installed_backends: HashMap<String, InstalledBackendRecord> =
            load_json(&config_dir.join("installed_backends.json")).unwrap_or_default();
        let custom_backends: Vec<CustomBackend> =
            load_json(&config_dir.join("custom_backends.json")).unwrap_or_default();

        let http_client = reqwest::Client::builder()
            .user_agent("Tonic/0.1.0 (https://github.com/tonic-local)")
            .build()
            .expect("Failed to create HTTP client");

        Self {
            config_dir,
            settings: Mutex::new(settings),
            model_overrides: Mutex::new(model_overrides),
            installed_backends: Mutex::new(installed_backends),
            custom_backends: Mutex::new(custom_backends),
            release_cache: Mutex::new(HashMap::new()),
            logs: Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)),
            router_child: tokio::sync::Mutex::new(None),
            active_downloads: Mutex::new(HashMap::new()),
            http_client,
        }
    }

    pub fn config_yaml_path(&self) -> PathBuf {
        self.config_dir.join("llama-swap-config.yaml")
    }

    pub fn save_settings(&self) -> Result<(), String> {
        let settings = self.settings.lock().map_err(|e| e.to_string())?;
        save_json(&self.config_dir.join("settings.json"), &*settings)
    }

    pub fn save_model_overrides(&self) -> Result<(), String> {
        let overrides = self.model_overrides.lock().map_err(|e| e.to_string())?;
        save_json(&self.config_dir.join("models.json"), &*overrides)
    }

    pub fn save_installed_backends(&self) -> Result<(), String> {
        let installed = self.installed_backends.lock().map_err(|e| e.to_string())?;
        save_json(&self.config_dir.join("installed_backends.json"), &*installed)
    }

    pub fn save_custom_backends(&self) -> Result<(), String> {
        let custom = self.custom_backends.lock().map_err(|e| e.to_string())?;
        save_json(&self.config_dir.join("custom_backends.json"), &*custom)
    }

    pub fn push_log(&self, level: &str, message: impl Into<String>) -> LogLine {
        let line = LogLine {
            timestamp: Utc::now().format("%H:%M:%S").to_string(),
            level: level.to_string(),
            message: message.into(),
        };
        if let Ok(mut logs) = self.logs.lock() {
            if logs.len() >= MAX_LOG_LINES {
                logs.pop_front();
            }
            logs.push_back(line.clone());
        }
        line
    }
}

fn load_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Option<T> {
    let data = fs::read_to_string(path).ok()?;
    serde_json::from_str(&data).ok()
}

fn save_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    fs::write(path, json).map_err(|e| e.to_string())
}
