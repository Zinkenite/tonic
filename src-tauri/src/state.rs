use crate::persistence::{load_json, save_json};
use chrono::{DateTime, Local, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use sysinfo::System;
use tokio::process::Child;

pub const MAX_LOG_LINES: usize = 500;

fn default_concurrency_mode() -> String {
    "single".to_string()
}

fn default_auto_check_updates() -> bool {
    true
}

fn default_mcp_port() -> u16 {
    18080
}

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
    #[serde(default)]
    pub session_only: bool,
    #[serde(default)]
    pub preferred_variants: HashMap<String, String>,
    #[serde(default)]
    pub start_router_on_windows_startup: bool,
    pub hf_token: String,
    pub show_technical_details: bool,
    #[serde(default = "default_concurrency_mode")]
    pub concurrency_mode: String,
    #[serde(default = "default_auto_check_updates")]
    pub auto_check_updates: bool,
    #[serde(default)]
    pub skipped_update_version: Option<String>,
    #[serde(default)]
    pub mcp_enabled: bool,
    #[serde(default = "default_mcp_port")]
    pub mcp_port: u16,
    #[serde(default)]
    pub mcp_token: String,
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
            session_only: false,
            preferred_variants: Default::default(),
            start_router_on_windows_startup: false,
            hf_token: String::new(),
            show_technical_details: false,
            concurrency_mode: default_concurrency_mode(),
            auto_check_updates: default_auto_check_updates(),
            skipped_update_version: None,
            mcp_enabled: false,
            mcp_port: default_mcp_port(),
            mcp_token: String::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RustingStrataOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_host: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_margin_mb: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_drafts: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_rows: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arena: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_webui: Option<bool>,
}

impl RustingStrataOptions {
    pub fn normalized(&self) -> Option<Self> {
        let gpu_backend = self.gpu_backend.as_deref().and_then(|s| {
            match s.trim().to_ascii_lowercase().as_str() {
                "cuda" => Some("cuda".to_string()),
                "vulkan" => Some("vulkan".to_string()),
                "hip" => Some("hip".to_string()),
                _ => None,
            }
        });
        let kv_host = self.kv_host.filter(|&v| v);
        let vram_margin_mb = self.vram_margin_mb;
        let mtp_drafts = self.mtp_drafts.filter(|&n| n <= 8);
        let ple_rows =
            self.ple_rows
                .as_deref()
                .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                    "auto" => Some("auto".to_string()),
                    "ram" => Some("ram".to_string()),
                    "disk" => Some("disk".to_string()),
                    _ => None,
                });
        let arena = self.arena.filter(|&v| v);
        let enable_webui = self.enable_webui.filter(|&v| v);

        if gpu_backend.is_none()
            && kv_host.is_none()
            && vram_margin_mb.is_none()
            && mtp_drafts.is_none()
            && ple_rows.is_none()
            && arena.is_none()
            && enable_webui.is_none()
        {
            None
        } else {
            Some(Self {
                gpu_backend,
                kv_host,
                vram_margin_mb,
                mtp_drafts,
                ple_rows,
                arena,
                enable_webui,
            })
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BetelgeuseOptions {
    /// "qwen4-fast" | "qwen4-basinkv" | "glimmer" | "generic" (None = Auto)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Bounded GPU expert cache size in MiB (None = Auto from detected GPU VRAM)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_mib: Option<u32>,
    /// Share of MoE cache misses computed on CPU (0.0..=1.0)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_cpu_share: Option<f32>,
    /// Host-backed BasinKV cache size in MiB (e.g. 256)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_host_mib: Option<u32>,
    /// Muse-Glimmer packed engine mode: "base" | "da2" | "agent" | "solo"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glimmer_mode: Option<String>,
    /// Speculative draft/adapter GGUF path: None = auto-pair, Some("") = disabled, Some(path) = explicit
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_path: Option<String>,
    /// Qwen4 PLE shard path: None = auto-detect sibling 00002-of-00002, Some("") = disabled, Some(path) = explicit
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_path: Option<String>,
    /// Phase-aware prefill ubatch size (e.g. 2048, 4096, 8192)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ubatch: Option<u32>,
    /// Minimum tokens threshold before switching prefill phase (e.g. 4096 or 32768)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_min_tokens: Option<u32>,
    /// Opt-in embedded /betelgeuse web dashboard (default false -> passes --no-webui)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_dashboard: Option<bool>,
}

impl BetelgeuseOptions {
    pub fn normalized(&self) -> Option<Self> {
        let profile =
            self.profile
                .as_deref()
                .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                    "qwen4-fast" => Some("qwen4-fast".to_string()),
                    "qwen4-basinkv" => Some("qwen4-basinkv".to_string()),
                    "glimmer" => Some("glimmer".to_string()),
                    "generic" => Some("generic".to_string()),
                    _ => None,
                });
        let moe_cache_mib = self.moe_cache_mib;
        let moe_cache_cpu_share = self
            .moe_cache_cpu_share
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));
        let kv_host_mib = self.kv_host_mib.filter(|&v| v > 0);
        let glimmer_mode = self.glimmer_mode.as_deref().and_then(|s| {
            match s.trim().to_ascii_lowercase().as_str() {
                "base" => Some("base".to_string()),
                "da2" => Some("da2".to_string()),
                "agent" => Some("agent".to_string()),
                "solo" => Some("solo".to_string()),
                _ => None,
            }
        });
        let draft_path = self.draft_path.as_deref().map(|s| s.trim().to_string());
        let ple_path = self.ple_path.as_deref().map(|s| s.trim().to_string());
        let prefill_ubatch = self.prefill_ubatch.filter(|&v| v > 0);
        let prefill_min_tokens = self.prefill_min_tokens.filter(|&v| v > 0);
        let enable_dashboard = self.enable_dashboard.filter(|&v| v);

        if profile.is_none()
            && moe_cache_mib.is_none()
            && moe_cache_cpu_share.is_none()
            && kv_host_mib.is_none()
            && glimmer_mode.is_none()
            && draft_path.is_none()
            && ple_path.is_none()
            && prefill_ubatch.is_none()
            && prefill_min_tokens.is_none()
            && enable_dashboard.is_none()
        {
            None
        } else {
            Some(Self {
                profile,
                moe_cache_mib,
                moe_cache_cpu_share,
                kv_host_mib,
                glimmer_mode,
                draft_path,
                ple_path,
                prefill_ubatch,
                prefill_min_tokens,
                enable_dashboard,
            })
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioCppOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruct: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
}

impl AudioCppOptions {
    pub fn normalized(&self) -> Option<Self> {
        let trim_opt = |v: &Option<String>| {
            v.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let family = trim_opt(&self.family);
        let audio_task = trim_opt(&self.audio_task);
        let compute_backend = self.compute_backend.as_deref().and_then(|s| {
            match s.trim().to_ascii_lowercase().as_str() {
                "cuda" => Some("cuda".to_string()),
                "vulkan" => Some("vulkan".to_string()),
                "cpu" => Some("cpu".to_string()),
                "cpu-optimized" => Some("cpu-optimized".to_string()),
                "hip" | "rocm" => Some("hip".to_string()),
                _ => None,
            }
        });
        let voice_id = trim_opt(&self.voice_id);
        let instruct = trim_opt(&self.instruct);
        let language = trim_opt(&self.language);
        let voice_ref = trim_opt(&self.voice_ref);
        let reference_text = trim_opt(&self.reference_text);
        let threads = self.threads.filter(|&n| n > 0 && n <= 256);

        if family.is_none()
            && audio_task.is_none()
            && compute_backend.is_none()
            && voice_id.is_none()
            && instruct.is_none()
            && language.is_none()
            && voice_ref.is_none()
            && reference_text.is_none()
            && threads.is_none()
        {
            None
        } else {
            Some(Self {
                family,
                audio_task,
                compute_backend,
                voice_id,
                instruct,
                language,
                voice_ref,
                reference_text,
                threads,
            })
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
    pub parallel_slots: Option<u32>,
    pub ctx_size: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub extra_args: String,
    pub ttl_secs: Option<u32>,
    pub custom_cmd: Option<String>,
    pub task: Option<String>,
    #[serde(default)]
    pub concurrency: Option<String>,
    #[serde(default)]
    pub preload_on_start: bool,
    #[serde(default)]
    pub gpu_fit_mode: Option<String>,
    #[serde(default)]
    pub kv_cache_preset: Option<String>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rustingstrata: Option<RustingStrataOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub betelgeuse: Option<BetelgeuseOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audiocpp: Option<AudioCppOptions>,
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

pub struct ExternalLogStream {
    pub base_url: String,
    pub tasks: Vec<tokio::task::JoinHandle<()>>,
}

#[derive(Clone)]
pub struct AppState(Arc<SharedState>);
impl std::ops::Deref for AppState {
    type Target = SharedState;
    fn deref(&self) -> &SharedState {
        &self.0
    }
}
pub struct SharedState {
    pub pending_loads: Mutex<HashMap<String, tokio_util::sync::CancellationToken>>,
    pub pending_audio_tests: Mutex<HashMap<String, tokio_util::sync::CancellationToken>>,
    pub lifecycle: tokio::sync::Mutex<()>,
    pub config_writer: Mutex<()>,
    pub inventory: Mutex<Option<crate::models::Inventory>>,
    pub snapshots: tokio::sync::Mutex<Option<(std::time::Instant, crate::monitor::SystemSnapshot)>>,
    pub summaries: Mutex<crate::chat::SummaryIndex>,
    pub last_process_refresh: Mutex<Option<std::time::Instant>>,
    pub storage_cache: Mutex<Option<(String, std::time::Instant, crate::monitor::DiskStorageInfo)>>,
    pub config_dir: PathBuf,
    pub settings: Mutex<AppSettings>,
    pub model_overrides: Mutex<HashMap<String, ModelOverride>>,
    pub installed_backends: Mutex<HashMap<String, InstalledBackendRecord>>,
    pub custom_backends: Mutex<Vec<CustomBackend>>,
    pub release_cache: Mutex<HashMap<String, CachedReleaseInfo>>,
    pub logs: Mutex<VecDeque<LogLine>>,
    pub router_child: tokio::sync::Mutex<Option<Child>>,
    pub router_started_at: Mutex<Option<DateTime<Utc>>>,
    pub external_log_stream: tokio::sync::Mutex<Option<ExternalLogStream>>,
    pub active_downloads: crate::downloads::Registry,
    pub active_chat_streams: Mutex<HashMap<String, tokio::sync::oneshot::Sender<()>>>,
    pub model_capabilities_cache:
        Mutex<HashMap<String, (std::time::Instant, crate::capabilities::ModelCapabilities)>>,
    pub cli_caps_cache: Mutex<HashMap<(String, u64, u64), crate::backends::BackendCliCaps>>,
    pub sys: Mutex<System>,
    pub cached_static_gpus: Mutex<Option<Vec<crate::monitor::GpuInfo>>>,
    pub http_client: reqwest::Client,
    pub updater: crate::updater::UpdaterRuntime,
    pub mcp: crate::mcp::McpRuntime,
    pub download_statuses: Mutex<HashMap<String, DownloadProgressEvent>>,
}

impl AppState {
    pub fn new() -> Self {
        let config_dir = dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Tonic");
        Self::in_dir(config_dir)
    }
    pub fn in_dir(config_dir: PathBuf) -> Self {
        let mut warnings = Vec::new();

        let settings: AppSettings = load_json(&config_dir.join("settings.json"), &mut warnings);
        let _ = fs::create_dir_all(&settings.models_dir);
        let _ = fs::create_dir_all(&settings.backends_dir);

        let model_overrides: HashMap<String, ModelOverride> =
            load_json(&config_dir.join("models.json"), &mut warnings);
        let installed_backends: HashMap<String, InstalledBackendRecord> =
            load_json(&config_dir.join("installed_backends.json"), &mut warnings);
        let custom_backends: Vec<CustomBackend> =
            load_json(&config_dir.join("custom_backends.json"), &mut warnings);

        let http_client = reqwest::Client::builder()
            .user_agent(concat!(
                "Tonic/",
                env!("CARGO_PKG_VERSION"),
                " (https://github.com/Zinkenite/tonic)"
            ))
            .build()
            .expect("Failed to create HTTP client");

        // Avoid System::new_all() here so startup (including `--start-router`) does not
        // synchronously enumerate all OS processes, disks, and hardware before opening.
        let mut sys = System::new();
        sys.refresh_cpu_usage();

        let state = Self(Arc::new(SharedState {
            pending_loads: Default::default(),
            pending_audio_tests: Default::default(),
            lifecycle: Default::default(),
            config_writer: Default::default(),
            inventory: Default::default(),
            snapshots: Default::default(),
            summaries: Default::default(),
            last_process_refresh: Default::default(),
            storage_cache: Default::default(),
            config_dir,
            settings: Mutex::new(settings),
            model_overrides: Mutex::new(model_overrides),
            installed_backends: Mutex::new(installed_backends),
            custom_backends: Mutex::new(custom_backends),
            release_cache: Mutex::new(HashMap::new()),
            logs: Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)),
            router_child: tokio::sync::Mutex::new(None),
            router_started_at: Mutex::new(None),
            external_log_stream: tokio::sync::Mutex::new(None),
            active_downloads: Default::default(),
            active_chat_streams: Mutex::new(HashMap::new()),
            model_capabilities_cache: Mutex::new(HashMap::new()),
            cli_caps_cache: Mutex::new(HashMap::new()),
            sys: Mutex::new(sys),
            cached_static_gpus: Mutex::new(None),
            http_client,
            updater: Default::default(),
            mcp: Default::default(),
            download_statuses: Mutex::new(HashMap::new()),
        }));
        for warning in warnings {
            state.push_log("warn", warning);
        }
        state
    }

    pub fn config_yaml_path(&self) -> PathBuf {
        self.config_dir.join("llama-swap-config.yaml")
    }

    pub fn update<T: Clone + Serialize>(
        &self,
        store: &Mutex<T>,
        filename: &str,
        change: impl FnOnce(&mut T),
    ) -> Result<T, String> {
        let mut guard = store.lock().map_err(|e| e.to_string())?;
        let mut next = guard.clone();
        change(&mut next);
        save_json(&self.config_dir.join(filename), &next)?;
        *guard = next.clone();
        Ok(next)
    }
    pub fn push_log(&self, level: &str, message: impl Into<String>) -> LogLine {
        let line = LogLine {
            timestamp: Local::now().format("%H:%M:%S").to_string(),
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
