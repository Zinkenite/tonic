use crate::backends::{
    find_installed_backend_binary_and_variant, find_installed_binary_for_backend,
    find_installed_cuda_runtime_dirs, find_installed_cuda_runtime_dirs_with_labels,
};
use crate::models::scan_local_models;
use crate::state::AppState;
mod logs;
#[cfg(test)]
use logs::classify_log_level;
#[cfg(test)]
use logs::drain_complete_log_lines;
pub use logs::{stop_external_log_stream, sync_external_log_stream};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;
use tauri::{AppHandle, Emitter};

use tokio::process::Command;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;
#[cfg(target_os = "windows")]
const WINDOWS_RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
#[cfg(target_os = "windows")]
const WINDOWS_STARTUP_VALUE_NAME: &str = "TonicLlamaSwap";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunningModelInfo {
    pub id: String,
    pub state: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterStatus {
    pub running: bool,
    pub managed_by_tonic: bool,
    pub endpoint_url: String,
    pub ui_url: String,
    pub listen_host: String,
    pub listen_port: u16,
    pub uptime_secs: Option<u64>,
    pub binary_path: Option<String>,
    pub version: Option<String>,
    pub running_models: Vec<String>,
    pub running_model_states: Vec<RunningModelInfo>,
    pub config_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelTestResult {
    pub model_id: String,
    pub latency_ms: u64,
    pub prompt_ms: Option<f64>,
    pub generation_ms: Option<f64>,
    pub status_code: u16,
    pub reply: String,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub tokens_per_sec: Option<f64>,
}

pub(crate) fn local_connect_host(host: &str) -> &str {
    match host.trim() {
        "" | "0.0.0.0" | "::" | "[::]" => "127.0.0.1",
        other => other,
    }
}

#[derive(Debug, Serialize)]
struct SwapConfig {
    #[serde(rename = "healthCheckTimeout")]
    health_check_timeout: u32,
    models: BTreeMap<String, SwapModelEntry>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    groups: BTreeMap<String, SwapGroupEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hooks: Option<SwapHooks>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct SwapHooks {
    on_startup: SwapOnStartupHook,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct SwapOnStartupHook {
    preload: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SwapModelEntry {
    cmd: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    proxy: Option<String>,
    ttl: u32,
    #[serde(rename = "checkEndpoint", skip_serializing_if = "Option::is_none")]
    check_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    env: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct SwapGroupEntry {
    swap: bool,
    exclusive: bool,
    #[serde(skip_serializing_if = "is_false")]
    persistent: bool,
    members: Vec<String>,
}

fn is_false(v: &bool) -> bool {
    !*v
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
    type VersionEntry = (String, Option<SystemTime>, Option<String>);
    static VERSION_CACHE: OnceLock<Mutex<Option<VersionEntry>>> = OnceLock::new();
    let mtime = fs::metadata(binary_path)
        .ok()
        .and_then(|m| m.modified().ok());
    let cache = VERSION_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some((cached_path, cached_mtime, cached_ver)) = guard.as_ref() {
            if cached_path == binary_path && *cached_mtime == mtime {
                return cached_ver.clone();
            }
        }
    }

    let mut cmd = std::process::Command::new(binary_path);
    cmd.arg("--version");
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let version = cmd.output().ok().and_then(|output| {
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        text.split_whitespace()
            .find(|token| {
                token.starts_with('v')
                    && token.len() > 1
                    && token[1..].chars().all(|c| c.is_ascii_digit() || c == '.')
            })
            .map(|token| token.to_string())
    });

    if let Ok(mut guard) = cache.lock() {
        *guard = Some((binary_path.to_string(), mtime, version.clone()));
    }
    version
}

type RoutingConfig = (
    BTreeMap<String, SwapModelEntry>,
    BTreeMap<String, SwapGroupEntry>,
    Vec<String>,
);
fn build_models_and_groups(state: &AppState) -> Result<RoutingConfig, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let custom_backends = state
        .custom_backends
        .lock()
        .map_err(|e| e.to_string())?
        .clone();
    let local_models = scan_local_models(state);

    let mut models_map = BTreeMap::new();
    let mut routable_meta: Vec<(String, String, String)> = Vec::new();
    let mut preload_models: Vec<String> = Vec::new();

    for m in local_models {
        let ttl = m.ttl_secs.unwrap_or(settings.default_ttl_secs);

        // If user explicitly provided a full custom command, honor it verbatim
        if let Some(custom) = &m.custom_cmd {
            if !custom.trim().is_empty() {
                if m.preload_on_start {
                    preload_models.push(m.id.clone());
                }
                models_map.insert(
                    m.id.clone(),
                    SwapModelEntry {
                        cmd: custom.trim().to_string(),
                        proxy: None,
                        ttl,
                        check_endpoint: None,
                        env: Vec::new(),
                    },
                );
                routable_meta.push((m.id, m.task, m.concurrency));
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
            if m.preload_on_start {
                preload_models.push(m.id.clone());
            }
            models_map.insert(
                m.id.clone(),
                SwapModelEntry {
                    cmd,
                    proxy: None,
                    ttl,
                    check_endpoint: if cb.check_endpoint.trim().is_empty() {
                        None
                    } else {
                        Some(cb.check_endpoint.clone())
                    },
                    env: Vec::new(),
                },
            );
            routable_meta.push((m.id, m.task, m.concurrency));
            continue;
        }

        let Some((bin_path, resolved_variant)) = find_installed_backend_binary_and_variant(
            state,
            &m.backend_id,
            m.variant_id.as_deref(),
        ) else {
            continue;
        };

        let (cmd, proxy, check_endpoint, env) = match m.backend_id.as_str() {
            "llama.cpp" | "ik_llama.cpp" => {
                let caps =
                    crate::backends::probe_binary_cli_caps(state, &bin_path).unwrap_or_default();
                (
                    build_llama_server_cmd(&bin_path, &m, caps),
                    None,
                    Some("/health".to_string()),
                    Vec::new(),
                )
            }
            "rustingstrata" => {
                let explicit_gpu_backend = m
                    .rustingstrata
                    .as_ref()
                    .and_then(|o| o.gpu_backend.as_deref());
                let needs_cuda_env = m.gpu_layers != Some(0)
                    && !matches!(explicit_gpu_backend, Some("vulkan" | "hip"));
                let (env, fallback_gpu_backend) = if needs_cuda_env {
                    let rt = inspect_rustingstrata_runtime(state);
                    let fallback =
                        if explicit_gpu_backend.is_none() && rt.should_fallback_to_vulkan() {
                            Some("vulkan")
                        } else {
                            None
                        };
                    (build_rustingstrata_env_from_status(&rt), fallback)
                } else {
                    (Vec::new(), None)
                };
                (
                    build_rustingstrata_server_cmd(&bin_path, &m, fallback_gpu_backend),
                    None,
                    Some("/health".to_string()),
                    env,
                )
            }
            "betelgeuse" => (
                build_betelgeuse_server_cmd(&bin_path, &m),
                None,
                Some("/health".to_string()),
                Vec::new(),
            ),
            "whisper.cpp" => (
                build_whisper_server_cmd(&bin_path, &m.file_path, &m.extra_args),
                None,
                Some("/".to_string()),
                Vec::new(),
            ),
            "audio.cpp" => {
                let Some(cmd) =
                    build_audiocpp_server_cmd(&bin_path, resolved_variant.as_deref(), &m)
                else {
                    continue;
                };
                (cmd, None, Some("/health".to_string()), Vec::new())
            }
            "sherpa-onnx" => {
                let mut sherpa_args =
                    build_sherpa_onnx_model_args(Path::new(&m.file_path), &m.extra_args);
                let (runtime_args, extra_dll_dirs) = build_sherpa_onnx_runtime_args(
                    state,
                    Path::new(&bin_path),
                    resolved_variant.as_deref(),
                    &m.extra_args,
                );
                sherpa_args.extend(runtime_args);
                if !m.extra_args.trim().is_empty() {
                    sherpa_args.push(m.extra_args.trim().to_string());
                }
                let adapter = crate::adapters::sherpa()?;
                let mut parts = vec![
                    format!("\"{}\"", adapter.to_string_lossy()),
                    "--port".to_string(),
                    "${PORT}".to_string(),
                    "--bin".to_string(),
                    format!("\"{}\"", bin_path),
                ];
                for dir in extra_dll_dirs {
                    parts.push("--extra-path".to_string());
                    parts.push(format!("\"{}\"", dir.to_string_lossy()));
                }
                parts.push("--".to_string());
                parts.extend(sherpa_args);
                (
                    parts.join(" "),
                    Some("http://127.0.0.1:${PORT}".to_string()),
                    Some("/health".to_string()),
                    Vec::new(),
                )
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
                (parts.join(" "), None, None, Vec::new())
            }
            _ => continue,
        };

        if m.preload_on_start {
            preload_models.push(m.id.clone());
        }
        models_map.insert(
            m.id.clone(),
            SwapModelEntry {
                cmd,
                proxy,
                ttl,
                check_endpoint,
                env,
            },
        );
        routable_meta.push((m.id, m.task, m.concurrency));
    }

    let groups_map = build_groups_map(&settings.concurrency_mode, &routable_meta);
    Ok((models_map, groups_map, preload_models))
}

fn extra_args_has_flag(extra_args: &str, flags: &[&str]) -> bool {
    extra_args.split_whitespace().any(|tok| {
        flags.iter().any(|f| {
            tok == *f
                || tok
                    .strip_prefix(f)
                    .is_some_and(|rest| rest.starts_with('='))
        })
    })
}

fn build_llama_server_cmd(
    bin_path: &str,
    m: &crate::models::LocalModel,
    caps: crate::backends::BackendCliCaps,
) -> String {
    let mut parts = vec![
        format!("\"{}\"", bin_path),
        "--port ${PORT}".to_string(),
        format!("-m \"{}\"", m.file_path),
    ];
    if let Some(slots) = m.parallel_slots.filter(|n| *n > 0) {
        parts.push(format!("--parallel {slots}"));
    }
    if let Some(ctx) = m.ctx_size {
        parts.push(format!("-c {}", ctx));
    }
    if let Some(ngl) = m.gpu_layers {
        parts.push(format!("-ngl {}", ngl));
    } else if m.gpu_fit_mode != "off"
        && caps.supports_fit
        && !extra_args_has_flag(&m.extra_args, &["--fit", "-fit"])
    {
        parts.push("--fit on".to_string());
    }
    if let Some(kv) = m
        .kv_cache_preset
        .as_deref()
        .filter(|kv| matches!(*kv, "q8_0" | "q4_0"))
    {
        if caps.supports_kv_quant {
            if !extra_args_has_flag(&m.extra_args, &["-fa", "--flash-attn"]) {
                if caps.supports_fa_value {
                    parts.push("-fa on".to_string());
                } else {
                    parts.push("-fa".to_string());
                }
            }
            if !extra_args_has_flag(&m.extra_args, &["-ctk", "--cache-type-k"]) {
                parts.push(format!("-ctk {}", kv));
            }
            if !extra_args_has_flag(&m.extra_args, &["-ctv", "--cache-type-v"]) {
                parts.push(format!("-ctv {}", kv));
            }
        }
    }
    if let Some(mmproj) = crate::inventory::resolve_effective_mmproj(
        m.mmproj_path.as_deref(),
        m.detected_mmproj_path.as_deref(),
    ) {
        if caps.supports_mmproj
            && Path::new(mmproj).is_file()
            && !extra_args_has_flag(&m.extra_args, &["--mmproj"])
        {
            parts.push(format!("--mmproj \"{}\"", mmproj));
        }
    }
    if m.task == "embed" {
        parts.push("--embedding".to_string());
    }
    if !m.extra_args.trim().is_empty() {
        parts.push(m.extra_args.trim().to_string());
    }
    parts.join(" ")
}

fn build_rustingstrata_server_cmd(
    bin_path: &str,
    m: &crate::models::LocalModel,
    fallback_gpu_backend: Option<&str>,
) -> String {
    let strata = m.rustingstrata.as_ref();
    let mut parts = vec![format!("\"{}\"", bin_path), "serve".to_string()];
    if !extra_args_has_flag(&m.extra_args, &["--addr"]) {
        parts.push("--addr 127.0.0.1:${PORT}".to_string());
    }
    parts.push(format!("--model \"{}\"", m.file_path));
    if strata.and_then(|o| o.enable_webui) != Some(true)
        && !extra_args_has_flag(&m.extra_args, &["--no-webui"])
    {
        parts.push("--no-webui".to_string());
    }
    let is_cpu = m.gpu_layers == Some(0);
    if !extra_args_has_flag(&m.extra_args, &["--gpu", "--fast-cpu"]) {
        if is_cpu {
            parts.push("--fast-cpu".to_string());
        } else {
            parts.push("--gpu".to_string());
        }
    }
    if !is_cpu && !extra_args_has_flag(&m.extra_args, &["--backend"]) {
        let effective_gpu_backend = strata
            .and_then(|o| o.gpu_backend.as_deref())
            .or(fallback_gpu_backend);
        if let Some(gpu_backend) = effective_gpu_backend {
            if matches!(gpu_backend, "cuda" | "vulkan" | "hip") {
                parts.push(format!("--backend {gpu_backend}"));
            }
        }
    }
    if let Some(slots) = m.parallel_slots.filter(|n| *n > 0) {
        if !extra_args_has_flag(&m.extra_args, &["--parallel"]) {
            parts.push(format!("--parallel {slots}"));
        }
    }
    if let Some(ctx) = m.ctx_size {
        if !extra_args_has_flag(&m.extra_args, &["--ctx"]) {
            parts.push(format!("--ctx {ctx}"));
        }
    }
    if let Some(kv) = m.kv_cache_preset.as_deref() {
        if !extra_args_has_flag(&m.extra_args, &["--kv", "--k", "--v"]) {
            let mapped = match kv {
                "q8_0" => Some("q8"),
                "q5" => Some("q5"),
                "q4_0" => Some("q4"),
                "q2" => Some("q2"),
                "turbo4" | "turbo4-3" | "turbo3" | "turbo4-2" | "turbo3-2" | "turbo2" => Some(kv),
                _ => None,
            };
            if let Some(kv_flag) = mapped {
                parts.push(format!("--kv {kv_flag}"));
            }
        }
    }
    if strata.and_then(|o| o.kv_host) == Some(true)
        && !extra_args_has_flag(&m.extra_args, &["--kv-host"])
    {
        parts.push("--kv-host all".to_string());
    }
    if let Some(margin) = strata.and_then(|o| o.vram_margin_mb) {
        if !extra_args_has_flag(&m.extra_args, &["--vram-margin"]) {
            parts.push(format!("--vram-margin {margin}"));
        }
    }
    if let Some(drafts) = strata.and_then(|o| o.mtp_drafts) {
        if !extra_args_has_flag(&m.extra_args, &["--mtp"]) {
            parts.push(format!("--mtp {drafts}"));
        }
    }
    if let Some(ple_rows) = strata.and_then(|o| o.ple_rows.as_deref()) {
        if matches!(ple_rows, "auto" | "ram" | "disk")
            && !extra_args_has_flag(&m.extra_args, &["--ple-rows"])
        {
            parts.push(format!("--ple-rows {ple_rows}"));
        }
    }
    if strata.and_then(|o| o.arena) == Some(true)
        && !extra_args_has_flag(&m.extra_args, &["--arena"])
    {
        parts.push("--arena".to_string());
    }
    if !extra_args_has_flag(&m.extra_args, &["--mmproj"]) {
        if m.mmproj_path.as_deref() == Some("") {
            parts.push("--mmproj none".to_string());
        } else if let Some(mmproj) = crate::inventory::resolve_effective_mmproj(
            m.mmproj_path.as_deref(),
            m.detected_mmproj_path.as_deref(),
        ) {
            if Path::new(mmproj).is_file() {
                parts.push(format!("--mmproj \"{}\"", mmproj));
            }
        }
    }
    if !m.extra_args.trim().is_empty() {
        parts.push(m.extra_args.trim().to_string());
    }
    parts.join(" ")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BetelgeuseAutoPlan {
    profile: &'static str,
    moe_cache_mib: u32,
    threads: usize,
    glimmer_mode: &'static str,
}

fn detect_physical_cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        sysinfo::System::new()
            .physical_core_count()
            .filter(|&c| c > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| (n.get() / 2).max(1))
                    .unwrap_or(4)
            })
    })
}

fn compute_betelgeuse_auto_plan(
    model_name: &str,
    file_path: &str,
    vram_mib: Option<u32>,
    physical_cores: usize,
    requested_ctx: Option<u32>,
    detected_draft_kind: Option<&str>,
    explicit_profile: Option<&str>,
) -> BetelgeuseAutoPlan {
    let lower = format!("{model_name} {file_path}").to_ascii_lowercase();
    let profile = match explicit_profile {
        Some("qwen4-fast") => "qwen4-fast",
        Some("qwen4-basinkv") => "qwen4-basinkv",
        Some("glimmer") => "glimmer",
        Some("generic") => "generic",
        _ => {
            if lower.contains("glimmer") || lower.contains("fq4-g256") || lower.contains("fq4_g256")
            {
                "glimmer"
            } else if lower.contains("qwen4") {
                if requested_ctx.unwrap_or(0) > 32768 {
                    "qwen4-basinkv"
                } else {
                    "qwen4-fast"
                }
            } else {
                "generic"
            }
        }
    };

    // Mirrors Betelgeuse tools/ux/betelgeuse.py::auto_config()
    let weights_est: u32 = if lower.contains("ud-iq4_xs") {
        8000
    } else if lower.contains("gsq") {
        6100
    } else {
        7000
    };
    let moe_cache_mib = match vram_mib.filter(|&v| v > 0) {
        Some(v) => (v.saturating_sub(weights_est + 1536) / 256 * 256).min(4096),
        None => 2800,
    };

    // Mirrors Betelgeuse tools/ux/betelgeuse.py::choose_threads()
    let threads = if physical_cores > 1 {
        (physical_cores - 1).clamp(1, 8)
    } else {
        1
    };

    let glimmer_mode = match detected_draft_kind {
        Some("dflash2") => "agent",
        Some("solospec") => "solo",
        _ => "base",
    };

    BetelgeuseAutoPlan {
        profile,
        moe_cache_mib,
        threads,
        glimmer_mode,
    }
}

fn resolve_effective_draft(
    override_path: Option<&str>,
    detected_path: Option<&str>,
    detected_kind: Option<&str>,
    available: &[crate::models::DraftCandidate],
) -> Option<(String, String)> {
    match override_path {
        Some("") => None,
        Some(explicit) => {
            let trimmed = explicit.trim();
            if trimmed.is_empty() {
                return None;
            }
            let kind = available
                .iter()
                .find(|c| c.path.eq_ignore_ascii_case(trimmed))
                .map(|c| c.kind.clone())
                .unwrap_or_else(|| {
                    let lower = trimmed.to_ascii_lowercase();
                    if lower.contains("solospec") {
                        "solospec".to_string()
                    } else {
                        "dflash2".to_string()
                    }
                });
            Some((trimmed.to_string(), kind))
        }
        None => detected_path.map(|p| {
            (
                p.to_string(),
                detected_kind.unwrap_or("dflash2").to_string(),
            )
        }),
    }
}

fn resolve_effective_ple(override_path: Option<&str>, model_file_path: &str) -> Option<String> {
    match override_path {
        Some("") => None,
        Some(explicit) => {
            let trimmed = explicit.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        None => {
            let model_path = Path::new(model_file_path);
            let fname = model_path.file_name()?.to_str()?;
            if !fname.contains("00001-of-00002") {
                return None;
            }
            let sibling_name = fname.replace("00001-of-00002", "00002-of-00002");
            let sibling = model_path.with_file_name(sibling_name);
            sibling
                .is_file()
                .then(|| sibling.to_string_lossy().into_owned())
        }
    }
}

fn build_betelgeuse_server_cmd(bin_path: &str, m: &crate::models::LocalModel) -> String {
    let vram_mib = crate::nvidia::primary_vram_mib();
    let physical_cores = detect_physical_cores();
    build_betelgeuse_server_cmd_with_hw(bin_path, m, vram_mib, physical_cores)
}

fn build_betelgeuse_server_cmd_with_hw(
    bin_path: &str,
    m: &crate::models::LocalModel,
    vram_mib: Option<u32>,
    physical_cores: usize,
) -> String {
    let opts = m.betelgeuse.as_ref();
    let effective_draft = resolve_effective_draft(
        opts.and_then(|o| o.draft_path.as_deref()),
        m.detected_draft_path.as_deref(),
        m.detected_draft_kind.as_deref(),
        &m.available_draft_files,
    );
    let effective_draft_kind = effective_draft.as_ref().map(|(_, k)| k.as_str());
    let plan = compute_betelgeuse_auto_plan(
        &m.name,
        &m.file_path,
        vram_mib,
        physical_cores,
        m.ctx_size,
        effective_draft_kind,
        opts.and_then(|o| o.profile.as_deref()),
    );

    let mut parts = vec![format!("\"{}\"", bin_path)];
    if !extra_args_has_flag(&m.extra_args, &["--host"]) {
        parts.push("--host 127.0.0.1".to_string());
    }
    parts.push("--port ${PORT}".to_string());
    parts.push(format!("-m \"{}\"", m.file_path));

    if opts.and_then(|o| o.enable_dashboard) != Some(true)
        && !extra_args_has_flag(&m.extra_args, &["--no-webui", "--webui"])
    {
        parts.push("--no-webui".to_string());
    }

    match plan.profile {
        "qwen4-fast" | "qwen4-basinkv" => {
            let is_basinkv = plan.profile == "qwen4-basinkv";
            let effective_ctx = m.ctx_size.unwrap_or(if is_basinkv { 65536 } else { 16384 });
            if !extra_args_has_flag(&m.extra_args, &["-c", "--ctx-size"]) {
                parts.push(format!("-c {effective_ctx}"));
            }
            if !extra_args_has_flag(&m.extra_args, &["-t", "--threads"]) {
                parts.push(format!("-t {}", plan.threads));
            }
            let slots = m.parallel_slots.filter(|&n| n > 0).unwrap_or(1);
            if !extra_args_has_flag(&m.extra_args, &["-np", "--parallel"]) {
                parts.push(format!("--parallel {slots}"));
            }
            if !extra_args_has_flag(&m.extra_args, &["-b", "--batch-size"]) {
                parts.push("-b 512".to_string());
            }
            if !extra_args_has_flag(&m.extra_args, &["-ub", "--ubatch-size"]) {
                parts.push("-ub 512".to_string());
            }
            let ngl = m.gpu_layers.unwrap_or(99);
            if !extra_args_has_flag(&m.extra_args, &["-ngl", "--gpu-layers", "--n-gpu-layers"]) {
                parts.push(format!("-ngl {ngl}"));
            }
            // Betelgeuse Qwen4 MoE/BasinKV profiles require --fit off so llama.cpp auto-fit
            // does not override explicit MoE placement and bounded expert cache sizing.
            if !extra_args_has_flag(&m.extra_args, &["--fit", "-fit"]) {
                parts.push("--fit off".to_string());
            }
            if !extra_args_has_flag(&m.extra_args, &["-fa", "--flash-attn"]) {
                parts.push("-fa on".to_string());
            }
            let kv_default = if is_basinkv { "nvfp4" } else { "q4_0" };
            let kv = m
                .kv_cache_preset
                .as_deref()
                .filter(|v| matches!(*v, "nvfp4" | "q8_0" | "q4_0"))
                .unwrap_or(kv_default);
            if !extra_args_has_flag(&m.extra_args, &["-ctk", "--cache-type-k"]) {
                parts.push(format!("-ctk {kv}"));
            }
            if !extra_args_has_flag(&m.extra_args, &["-ctv", "--cache-type-v"]) {
                parts.push(format!("-ctv {kv}"));
            }
            let kv_host = opts
                .and_then(|o| o.kv_host_mib)
                .or_else(|| (is_basinkv || kv == "nvfp4").then_some(256));
            if let Some(host_mib) = kv_host {
                if !extra_args_has_flag(&m.extra_args, &["--kv-host-mib"]) {
                    parts.push(format!("--kv-host-mib {host_mib}"));
                }
            }
            if !extra_args_has_flag(&m.extra_args, &["--n-cpu-moe", "-ncmoe", "-cmoe"]) {
                parts.push("--n-cpu-moe 25".to_string());
            }
            if !extra_args_has_flag(&m.extra_args, &["-ot", "--override-tensor"]) {
                parts.push(
                    "-ot \"blk\\.25\\.ffn_(up|down)_exps\\.weight=CPU,per_layer_token_embd\\.weight=CPU\""
                        .to_string(),
                );
            }
            let moe_cache = opts
                .and_then(|o| o.moe_cache_mib)
                .unwrap_or(plan.moe_cache_mib);
            if moe_cache > 0 && !extra_args_has_flag(&m.extra_args, &["--moe-cache-mib"]) {
                parts.push(format!("--moe-cache-mib {moe_cache}"));
            }
            let cpu_share = opts.and_then(|o| o.moe_cache_cpu_share).unwrap_or(0.0);
            if !extra_args_has_flag(&m.extra_args, &["--moe-cache-cpu-share"]) {
                if cpu_share == 0.0 {
                    parts.push("--moe-cache-cpu-share 0".to_string());
                } else {
                    parts.push(format!("--moe-cache-cpu-share {cpu_share:.2}"));
                }
            }
            if !extra_args_has_flag(&m.extra_args, &["--load-mode", "-lm"]) {
                parts.push("--load-mode none".to_string());
            }
            if !extra_args_has_flag(&m.extra_args, &["--lazy-mode"]) {
                parts.push("--lazy-mode on".to_string());
            }
            if !extra_args_has_flag(&m.extra_args, &["--cache-ram"]) {
                parts.push("--cache-ram 0".to_string());
            }
            if !extra_args_has_flag(&m.extra_args, &["--no-warmup"]) {
                parts.push("--no-warmup".to_string());
            }

            let prefill_min = opts.and_then(|o| o.prefill_min_tokens).unwrap_or(
                if is_basinkv && effective_ctx > 32768 {
                    32768
                } else {
                    4096
                },
            );
            if !extra_args_has_flag(&m.extra_args, &["--prefill-min-tokens"]) {
                parts.push(format!("--prefill-min-tokens {prefill_min}"));
            }
            let prefill_ubatch = opts
                .and_then(|o| o.prefill_ubatch)
                .or_else(|| (!(is_basinkv && effective_ctx > 32768)).then_some(2048));
            if let Some(ub) = prefill_ubatch {
                if !extra_args_has_flag(&m.extra_args, &["--prefill-ubatch"]) {
                    parts.push(format!("--prefill-ubatch {ub}"));
                }
            }

            if !extra_args_has_flag(&m.extra_args, &["--ple"]) {
                if let Some(ple) =
                    resolve_effective_ple(opts.and_then(|o| o.ple_path.as_deref()), &m.file_path)
                {
                    parts.push(format!("--ple \"{}\"", ple));
                }
            }

            if let Some((draft_path, _)) = effective_draft.as_ref() {
                if Path::new(draft_path).is_file()
                    && !extra_args_has_flag(&m.extra_args, &["--spec-type", "-md", "--model-draft"])
                {
                    parts.push(format!(
                        "--spec-type draft-dflash2 -md \"{draft_path}\" -ngld 99 -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive --spec-verify batched"
                    ));
                }
            }
        }
        "glimmer" => {
            let effective_ctx = m.ctx_size.unwrap_or(262144);
            if !extra_args_has_flag(&m.extra_args, &["-c", "--ctx-size"]) {
                parts.push(format!("-c {effective_ctx}"));
            }
            let slots = m.parallel_slots.filter(|&n| n > 0).unwrap_or(1);
            if !extra_args_has_flag(&m.extra_args, &["-np", "--parallel"]) {
                parts.push(format!("--parallel {slots}"));
            }
            let mode = opts
                .and_then(|o| o.glimmer_mode.as_deref())
                .unwrap_or(plan.glimmer_mode);
            if !extra_args_has_flag(&m.extra_args, &["--glimmer-mode"]) {
                parts.push(format!("--glimmer-mode {mode}"));
            }
            if let Some((draft_path, _)) = effective_draft.as_ref() {
                if Path::new(draft_path).is_file() {
                    if mode == "solo" {
                        if !extra_args_has_flag(&m.extra_args, &["--glimmer-solo"]) {
                            parts.push(format!("--glimmer-solo \"{draft_path}\""));
                        }
                    } else if matches!(mode, "agent" | "da2")
                        && !extra_args_has_flag(&m.extra_args, &["--glimmer-draft"])
                    {
                        parts.push(format!("--glimmer-draft \"{draft_path}\""));
                    }
                }
            }
            // Per Betelgeuse glimmer-server docs, --mmproj is incompatible with --glimmer-mode solo
            if mode != "solo" {
                if let Some(mmproj) = crate::inventory::resolve_effective_mmproj(
                    m.mmproj_path.as_deref(),
                    m.detected_mmproj_path.as_deref(),
                ) {
                    if Path::new(mmproj).is_file()
                        && !extra_args_has_flag(&m.extra_args, &["--mmproj"])
                    {
                        parts.push(format!("--mmproj \"{}\"", mmproj));
                    }
                }
            }
        }
        _ => {
            if let Some(slots) = m.parallel_slots.filter(|&n| n > 0) {
                if !extra_args_has_flag(&m.extra_args, &["-np", "--parallel"]) {
                    parts.push(format!("--parallel {slots}"));
                }
            }
            if let Some(ctx) = m.ctx_size {
                if !extra_args_has_flag(&m.extra_args, &["-c", "--ctx-size"]) {
                    parts.push(format!("-c {ctx}"));
                }
            }
            if !extra_args_has_flag(&m.extra_args, &["-t", "--threads"]) {
                parts.push(format!("-t {}", plan.threads));
            }
            let explicit_moe_cache = opts.and_then(|o| o.moe_cache_mib);
            if let Some(ngl) = m.gpu_layers {
                if !extra_args_has_flag(&m.extra_args, &["-ngl", "--gpu-layers", "--n-gpu-layers"])
                {
                    parts.push(format!("-ngl {ngl}"));
                }
            } else if (m.gpu_fit_mode == "off" || explicit_moe_cache.is_some())
                && !extra_args_has_flag(&m.extra_args, &["--fit", "-fit"])
            {
                parts.push("--fit off".to_string());
            }
            if let Some(kv) = m
                .kv_cache_preset
                .as_deref()
                .filter(|v| matches!(*v, "nvfp4" | "q8_0" | "q4_0"))
            {
                if !extra_args_has_flag(&m.extra_args, &["-fa", "--flash-attn"]) {
                    parts.push("-fa on".to_string());
                }
                if !extra_args_has_flag(&m.extra_args, &["-ctk", "--cache-type-k"]) {
                    parts.push(format!("-ctk {kv}"));
                }
                if !extra_args_has_flag(&m.extra_args, &["-ctv", "--cache-type-v"]) {
                    parts.push(format!("-ctv {kv}"));
                }
            }
            if let Some(host_mib) = opts.and_then(|o| o.kv_host_mib) {
                if !extra_args_has_flag(&m.extra_args, &["--kv-host-mib"]) {
                    parts.push(format!("--kv-host-mib {host_mib}"));
                }
            }
            if let Some(moe_cache) = explicit_moe_cache.filter(|&v| v > 0) {
                if !extra_args_has_flag(&m.extra_args, &["--moe-cache-mib"]) {
                    parts.push(format!("--moe-cache-mib {moe_cache}"));
                }
            }
            if let Some(cpu_share) = opts.and_then(|o| o.moe_cache_cpu_share) {
                if !extra_args_has_flag(&m.extra_args, &["--moe-cache-cpu-share"]) {
                    parts.push(format!("--moe-cache-cpu-share {cpu_share:.2}"));
                }
            }
            if let Some(mmproj) = crate::inventory::resolve_effective_mmproj(
                m.mmproj_path.as_deref(),
                m.detected_mmproj_path.as_deref(),
            ) {
                if Path::new(mmproj).is_file() && !extra_args_has_flag(&m.extra_args, &["--mmproj"])
                {
                    parts.push(format!("--mmproj \"{}\"", mmproj));
                }
            }
            if m.task == "embed" && !extra_args_has_flag(&m.extra_args, &["--embedding"]) {
                parts.push("--embedding".to_string());
            }
        }
    }

    if !m.extra_args.trim().is_empty() {
        parts.push(m.extra_args.trim().to_string());
    }
    parts.join(" ")
}

fn build_whisper_server_cmd(bin_path: &str, model_path: &str, extra_args: &str) -> String {
    let mut parts = vec![
        format!("\"{}\"", bin_path),
        "--port ${PORT}".to_string(),
        format!("-m \"{}\"", model_path),
    ];
    let trimmed_extra = extra_args.trim();
    let has_inference_path = trimmed_extra
        .split_whitespace()
        .any(|tok| tok == "--inference-path" || tok.starts_with("--inference-path="));
    if !has_inference_path {
        parts.push("--inference-path /v1/audio/transcriptions".to_string());
    }
    if !trimmed_extra.is_empty() {
        parts.push(trimmed_extra.to_string());
    }
    parts.join(" ")
}

fn quote_cli_arg(value: &str) -> String {
    let escaped = value.replace('"', "\\\"");
    format!("\"{}\"", escaped)
}

fn default_audiocpp_compute_backend(resolved_variant: Option<&str>) -> &'static str {
    let lower = resolved_variant.unwrap_or("").to_ascii_lowercase();
    if lower.starts_with("cuda") {
        "cuda"
    } else if lower.starts_with("vulkan") {
        "vulkan"
    } else if lower.starts_with("rocm") || lower.starts_with("hip") {
        "hip"
    } else {
        "cpu"
    }
}

fn build_audiocpp_server_cmd(
    bin_path: &str,
    resolved_variant: Option<&str>,
    m: &crate::models::LocalModel,
) -> Option<String> {
    let opts = m.audiocpp.as_ref();
    let family = opts
        .and_then(|o| o.family.as_deref())
        .or(m.detected_audio_family.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;

    let audio_task = opts
        .and_then(|o| o.audio_task.as_deref())
        .or(m.detected_audio_task.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(match m.task.as_str() {
            "stt" => "asr",
            _ => "tts",
        });

    let mut parts = vec![format!("\"{}\"", bin_path)];
    if !extra_args_has_flag(&m.extra_args, &["--host"]) {
        parts.push("--host 127.0.0.1".to_string());
    }
    if !extra_args_has_flag(&m.extra_args, &["--port"]) {
        parts.push("--port ${PORT}".to_string());
    }
    if !extra_args_has_flag(&m.extra_args, &["--backend"]) {
        match opts.and_then(|o| o.compute_backend.as_deref()) {
            Some("cpu-optimized") => {
                parts.push("--backend cpu".to_string());
                if !extra_args_has_flag(&m.extra_args, &["--backend-impl"]) {
                    parts.push("--backend-impl optimized_v1".to_string());
                }
            }
            Some(explicit) => {
                parts.push(format!("--backend {explicit}"));
            }
            None => {
                parts.push(format!(
                    "--backend {}",
                    default_audiocpp_compute_backend(resolved_variant)
                ));
            }
        }
    }
    parts.push(format!("--model \"{}\"", m.file_path));
    if !extra_args_has_flag(&m.extra_args, &["--family"]) {
        parts.push(format!("--family {}", quote_cli_arg(family)));
    }
    if !extra_args_has_flag(&m.extra_args, &["--model-id"]) {
        parts.push(format!("--model-id {}", quote_cli_arg(&m.id)));
    }
    if !extra_args_has_flag(&m.extra_args, &["--task"]) {
        parts.push(format!("--task {}", quote_cli_arg(audio_task)));
    }
    if let Some(voice_id) = opts.and_then(|o| o.voice_id.as_deref()) {
        if !extra_args_has_flag(&m.extra_args, &["--voice-id", "--speaker"]) {
            parts.push(format!("--voice-id {}", quote_cli_arg(voice_id)));
        }
    }
    if let Some(instruct) = opts.and_then(|o| o.instruct.as_deref()) {
        if !extra_args_has_flag(&m.extra_args, &["--instruct"]) {
            parts.push(format!("--instruct {}", quote_cli_arg(instruct)));
        }
    }
    if let Some(lang) = opts.and_then(|o| o.language.as_deref()) {
        if !extra_args_has_flag(&m.extra_args, &["--language"]) {
            parts.push(format!("--language {}", quote_cli_arg(lang)));
        }
    }
    if let Some(voice_ref) = opts.and_then(|o| o.voice_ref.as_deref()) {
        if !extra_args_has_flag(&m.extra_args, &["--voice-ref"]) {
            parts.push(format!("--voice-ref \"{}\"", voice_ref));
        }
    }
    if let Some(reference_text) = opts.and_then(|o| o.reference_text.as_deref()) {
        if !extra_args_has_flag(&m.extra_args, &["--reference-text"]) {
            parts.push(format!(
                "--reference-text {}",
                quote_cli_arg(reference_text)
            ));
        }
    }
    if let Some(threads) = opts.and_then(|o| o.threads) {
        if !extra_args_has_flag(&m.extra_args, &["--threads"]) {
            parts.push(format!("--threads {threads}"));
        }
    }
    if !m.extra_args.trim().is_empty() {
        parts.push(m.extra_args.trim().to_string());
    }
    Some(parts.join(" "))
}

/// Partition routable models into llama-swap `groups` based on the global concurrency
/// policy and per-model overrides (`auto` | `coexist` | `exclusive`).
/// Each model belongs to at most one group; ungrouped models fall into llama-swap's
/// implicit single-swap default group.
fn build_groups_map(
    global_mode: &str,
    routable_models: &[(String, String, String)],
) -> BTreeMap<String, SwapGroupEntry> {
    let mut pinned: Vec<String> = Vec::new();
    let mut exclusive: Vec<String> = Vec::new();
    let mut concurrent: Vec<String> = Vec::new();
    let mut task_buckets: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();

    for (id, task, concurrency) in routable_models {
        match concurrency.as_str() {
            "coexist" => pinned.push(id.clone()),
            "exclusive" => exclusive.push(id.clone()),
            _ => match global_mode {
                "concurrent" => concurrent.push(id.clone()),
                "byTask" => {
                    let bucket = match task.as_str() {
                        "chat" | "vision" => "chat",
                        "embed" => "embed",
                        "tts" => "tts",
                        "stt" => "stt",
                        "audio" => "audio",
                        "image" => "image",
                        _ => "other",
                    };
                    task_buckets.entry(bucket).or_default().push(id.clone());
                }
                // "single" (default): leave auto models ungrouped so they use llama-swap's
                // built-in exclusive single-swap default group.
                _ => {}
            },
        }
    }

    let mut groups = BTreeMap::new();

    if !pinned.is_empty() {
        groups.insert(
            "pinned".to_string(),
            SwapGroupEntry {
                swap: false,
                exclusive: false,
                persistent: true,
                members: pinned,
            },
        );
    }

    if !exclusive.is_empty() {
        groups.insert(
            "exclusive".to_string(),
            SwapGroupEntry {
                swap: true,
                exclusive: true,
                persistent: false,
                members: exclusive,
            },
        );
    }

    if !concurrent.is_empty() {
        groups.insert(
            "concurrent".to_string(),
            SwapGroupEntry {
                swap: false,
                exclusive: false,
                persistent: false,
                members: concurrent,
            },
        );
    }

    for (bucket, members) in task_buckets {
        if members.is_empty() {
            continue;
        }
        let swap = bucket != "embed";
        groups.insert(
            bucket.to_string(),
            SwapGroupEntry {
                swap,
                exclusive: false,
                persistent: false,
                members,
            },
        );
    }

    groups
}

fn build_hooks(preload_models: Vec<String>) -> Option<SwapHooks> {
    if preload_models.is_empty() {
        None
    } else {
        Some(SwapHooks {
            on_startup: SwapOnStartupHook {
                preload: preload_models,
            },
        })
    }
}

fn make_config(state: &AppState) -> Result<SwapConfig, String> {
    let (models_map, groups_map, preload_models) = build_models_and_groups(state)?;
    let has_rustingstrata = models_map
        .values()
        .any(|entry| entry.cmd.to_ascii_lowercase().contains("rustingstrata"));
    let cfg = SwapConfig {
        health_check_timeout: if has_rustingstrata { 600 } else { 180 },
        models: models_map,
        groups: groups_map,
        hooks: build_hooks(preload_models),
    };

    Ok(cfg)
}
pub fn build_config_yaml(state: &AppState) -> Result<String, String> {
    render_config(&make_config(state)?)
}
fn render_config(cfg: &SwapConfig) -> Result<String, String> {
    let yaml = serde_yaml::to_string(cfg).map_err(|e| e.to_string())?;
    Ok(format!(
        "# Auto-generated by Tonic — edits are watched live by llama-swap\n{}",
        yaml
    ))
}

pub fn build_model_config_yaml(state: &AppState, model_id: &str) -> Result<String, String> {
    let (mut models_map, groups_map, preload_models) = build_models_and_groups(state)?;
    if let Some(entry) = models_map.remove(model_id) {
        let mut single = BTreeMap::new();
        single.insert(model_id.to_string(), entry);
        let yaml = serde_yaml::to_string(&single).map_err(|e| e.to_string())?;
        let mut out = format!(
            "# llama-swap entry for '{}'\nmodels:\n{}",
            model_id,
            yaml.lines()
                .map(|l| format!("  {}", l))
                .collect::<Vec<_>>()
                .join("\n")
        );

        if let Some((group_name, group_entry)) = groups_map
            .into_iter()
            .find(|(_, g)| g.members.iter().any(|m| m == model_id))
        {
            let mut single_group = BTreeMap::new();
            single_group.insert(group_name, group_entry);
            if let Ok(group_yaml) = serde_yaml::to_string(&single_group) {
                out.push_str("\n\ngroups:\n");
                out.push_str(
                    &group_yaml
                        .lines()
                        .map(|l| format!("  {}", l))
                        .collect::<Vec<_>>()
                        .join("\n"),
                );
            }
        } else {
            out.push_str("\n\n# Group: default (single-model swap)");
        }

        if preload_models.iter().any(|p| p == model_id) {
            if let Some(hooks) = build_hooks(vec![model_id.to_string()]) {
                if let Ok(hooks_yaml) = serde_yaml::to_string(&hooks) {
                    out.push_str("\n\nhooks:\n");
                    out.push_str(
                        &hooks_yaml
                            .lines()
                            .map(|l| format!("  {}", l))
                            .collect::<Vec<_>>()
                            .join("\n"),
                    );
                }
            }
        }

        Ok(out)
    } else {
        Ok(format!(
            "# '{}' is not currently routed by llama-swap.\n# Ensure a routable server backend is installed, or set a Custom Command in Configuration.",
            model_id
        ))
    }
}

fn write_text_if_changed(path: &Path, content: &str) -> Result<bool, String> {
    if let Ok(existing) = fs::read_to_string(path) {
        if existing == content {
            return Ok(false);
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    crate::persistence::atomic_write(path, content.as_bytes())?;
    Ok(true)
}

pub fn write_config_yaml_if_changed(state: &AppState) -> Result<(PathBuf, bool), String> {
    let _writer = state.config_writer.lock().map_err(|e| e.to_string())?;
    let yaml = build_config_yaml(state)?;
    let path = state.config_yaml_path();
    let changed = write_text_if_changed(&path, &yaml)?;
    Ok((path, changed))
}

pub fn write_config_yaml(state: &AppState) -> Result<PathBuf, String> {
    let (path, _) = write_config_yaml_if_changed(state)?;
    Ok(path)
}

pub async fn sync_config(state: &AppState) -> Result<(PathBuf, bool), String> {
    let state = state.clone();
    tokio::task::spawn_blocking(move || write_config_yaml_if_changed(&state))
        .await
        .map_err(|e| e.to_string())?
}
pub async fn ensure_router_running(
    app: &AppHandle,
    state: &AppState,
) -> Result<RouterStatus, String> {
    serialized_start(
        state,
        || async {
            let status = get_router_status(state).await;
            (status.running || status.managed_by_tonic).then_some(status)
        },
        || start_locked(app, state),
    )
    .await.and_then(|status|if status.running{Ok(status)}else{Err("The router process is alive but its API is unavailable. Check Monitor before restarting.".into())})
}
pub(crate) async fn serialized_start<T, Check, Launch>(
    state: &AppState,
    check: impl FnOnce() -> Check,
    launch: impl FnOnce() -> Launch,
) -> Result<T, String>
where
    Check: std::future::Future<Output = Option<T>>,
    Launch: std::future::Future<Output = Result<T, String>>,
{
    let _guard = state.lifecycle.lock().await;
    if let Some(current) = check().await {
        return Ok(current);
    }
    launch().await
}
pub async fn start_router(app: &AppHandle, state: &AppState) -> Result<RouterStatus, String> {
    let _guard = state.lifecycle.lock().await;
    start_locked(app, state).await
}
pub(crate) fn spawn_router(
    binary: &str,
    config_path: &Path,
    listen_addr: &str,
) -> Result<tokio::process::Child, String> {
    let mut cmd = Command::new(binary);
    cmd.args([
        "--config",
        &config_path.to_string_lossy(),
        "--watch-config",
        "--listen",
        listen_addr,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.kill_on_drop(false);
    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start llama-swap: {}", e))?;

    Ok(child)
}
async fn start_locked(app: &AppHandle, state: &AppState) -> Result<RouterStatus, String> {
    let binary = detect_llama_swap_binary(state)
        .ok_or_else(|| "llama-swap binary not found. Install it from the Backends tab or set its path in Settings.".to_string())?;

    let (config_path, _) = sync_config(state).await?;
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };

    // Stop any existing managed instance or external log stream first
    stop_external_log_stream(state).await;
    stop_managed_router(state).await?;

    let listen_addr = format!("{}:{}", host, port);
    let mut guard = state.router_child.lock().await;
    *guard = Some(spawn_router(&binary, &config_path, &listen_addr)?);
    drop(guard);
    let line = state.push_log(
        "info",
        format!("Started llama-swap on http://{}", listen_addr),
    );
    let _ = app.emit("router-log", line);

    if let Ok(mut started) = state.router_started_at.lock() {
        *started = Some(chrono::Utc::now());
    }

    let mut delay = 25;
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        loop {
            let status = get_router_status(state).await;
            if !status.managed_by_tonic {
                return Err(
                    "llama-swap exited before becoming ready. Check the port and configuration."
                        .into(),
                );
            }
            if status.running {
                sync_external_log_stream(app, state, &status).await;
                return Ok(status);
            }
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            delay = (delay * 2).min(500);
        }
    })
    .await
    .map_err(|_| {
        "Router process started but its API did not become ready in 15 seconds".to_string()
    })?
}
pub async fn stop_session_router(state: &AppState) {
    if !state.settings.lock().is_ok_and(|s| s.session_only) {
        return;
    }
    let _guard = state.lifecycle.lock().await;
    if let Err(err) = stop_managed_router(state).await {
        state.push_log("error", err);
    }
}

async fn stop_managed_router(state: &AppState) -> Result<bool, String> {
    let mut guard = state.router_child.lock().await;
    if let Some(child) = guard.as_mut() {
        if child.try_wait().map_err(|e| e.to_string())?.is_none() {
            child
                .kill()
                .await
                .map_err(|e| format!("Failed to stop llama-swap: {e}"))?;
        }
        *guard = None;
        state.model_capabilities_cache.lock().unwrap().clear();
        if let Ok(mut started) = state.router_started_at.lock() {
            *started = None;
        }
        state.push_log("info", "Stopped llama-swap router");
        Ok(true)
    } else {
        Ok(false)
    }
}

pub async fn stop_router(state: &AppState) -> Result<(), String> {
    let _guard = state.lifecycle.lock().await;
    if stop_managed_router(state).await? {
        return Ok(());
    }
    let status = get_router_status(state).await;
    if status.running {
        return Err(
            "llama-swap is running externally (not started by Tonic). Stop it from Monitor -> Processes or its own terminal."
                .to_string(),
        );
    }
    Ok(())
}

fn build_windows_startup_command(exe_path: &Path) -> String {
    let raw = exe_path.to_string_lossy();
    let cleaned = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    format!("\"{}\" --start-router", cleaned)
}

#[cfg(target_os = "windows")]
fn is_windows_startup_registered() -> bool {
    use std::os::windows::process::CommandExt;
    std::process::Command::new("reg")
        .args(["query", WINDOWS_RUN_KEY, "/v", WINDOWS_STARTUP_VALUE_NAME])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(target_os = "windows")]
pub fn sync_windows_startup(enabled: bool) -> Result<(), String> {
    use std::os::windows::process::CommandExt;

    if enabled {
        let exe = std::env::current_exe()
            .map_err(|e| format!("Failed to locate Tonic executable: {}", e))?;
        let command_value = build_windows_startup_command(&exe);
        let output = std::process::Command::new("reg")
            .args([
                "add",
                WINDOWS_RUN_KEY,
                "/v",
                WINDOWS_STARTUP_VALUE_NAME,
                "/t",
                "REG_SZ",
                "/d",
                &command_value,
                "/f",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("Failed to register Windows startup entry: {}", e))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(format!(
                "Failed to register Windows startup entry: {}",
                if stderr.is_empty() {
                    format!("reg.exe exited with {}", output.status)
                } else {
                    stderr
                }
            ));
        }
    } else if is_windows_startup_registered() {
        let output = std::process::Command::new("reg")
            .args([
                "delete",
                WINDOWS_RUN_KEY,
                "/v",
                WINDOWS_STARTUP_VALUE_NAME,
                "/f",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("Failed to remove Windows startup entry: {}", e))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(format!(
                "Failed to remove Windows startup entry: {}",
                if stderr.is_empty() {
                    format!("reg.exe exited with {}", output.status)
                } else {
                    stderr
                }
            ));
        }
    }

    Ok(())
}

#[cfg(not(target_os = "windows"))]
pub fn sync_windows_startup(_enabled: bool) -> Result<(), String> {
    Ok(())
}

/// Headless launcher invoked via `tonic.exe --start-router` from Windows Startup apps.
/// Generates `llama-swap-config.yaml` and spawns `llama-swap` without opening Tonic's UI.
pub fn run_start_router_detached() -> Result<(), String> {
    let state = AppState::new();
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };

    let connect_host = local_connect_host(&host);
    let running_url = format!("http://{}:{}/running", connect_host, port);
    let already_running = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed to initialize runtime: {}", e))?
        .block_on(async {
            state
                .http_client
                .get(&running_url)
                .timeout(std::time::Duration::from_millis(900))
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
        });

    if already_running {
        return Ok(());
    }

    let binary = detect_llama_swap_binary(&state).ok_or_else(|| {
        "llama-swap binary not found. Install it from Tonic's Backends tab or set its path in Settings."
            .to_string()
    })?;

    let config_path = write_config_yaml(&state)?;

    let listen_addr = format!("{}:{}", host, port);
    let mut cmd = std::process::Command::new(&binary);
    cmd.args([
        "--config",
        &config_path.to_string_lossy(),
        "--watch-config",
        "--listen",
        &listen_addr,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // Use CREATE_NO_WINDOW alone (never combined with DETACHED_PROCESS):
        // Windows ignores CREATE_NO_WINDOW when DETACHED_PROCESS is set, leaving llama-swap
        // with no console session so child console tools (like llama-swap's nvidia-smi GPU
        // monitor) pop up visible Windows Terminal windows. CREATE_NO_WINDOW attaches a hidden
        // console that children silently inherit, while llama-swap still outlives this launcher.
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
        .map_err(|e| format!("Failed to spawn llama-swap: {}", e))?;

    Ok(())
}

pub async fn get_router_status(state: &AppState) -> RouterStatus {
    let (host, port) = state
        .settings
        .lock()
        .map(|s| (s.listen_host.clone(), s.listen_port))
        .unwrap_or_else(|_| ("127.0.0.1".to_string(), 8080));

    let connect_host = local_connect_host(&host);
    let base_url = format!("http://{}:{}", connect_host, port);
    let endpoint_url = format!("{}/v1", base_url);
    let ui_url = format!("{}/ui/", base_url);
    let owned = state.clone();
    let (binary_path, version) = tokio::task::spawn_blocking(move || {
        let path = detect_llama_swap_binary(&owned);
        let version = path.as_deref().and_then(probe_llama_swap_version);
        (path, version)
    })
    .await
    .unwrap_or_default();
    let config_path = state.config_yaml_path().to_string_lossy().to_string();

    let managed_by_tonic = {
        let mut guard = state.router_child.lock().await;
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => true,
                _ => {
                    *guard = None;
                    if let Ok(mut started) = state.router_started_at.lock() {
                        *started = None;
                    }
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
    let mut running_model_states = Vec::new();

    if let Ok(resp) = state
        .http_client
        .get(format!("{}/running", base_url))
        .timeout(std::time::Duration::from_millis(900))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                if let Some(arr) = val.get("running").and_then(|v| v.as_array()) {
                    running = true;
                    for item in arr {
                        if let Some(m) = item.get("model").and_then(|v| v.as_str()) {
                            let state_str = item
                                .get("state")
                                .and_then(|v| v.as_str())
                                .unwrap_or("ready")
                                .to_string();
                            running_models.push(m.to_string());
                            running_model_states.push(RunningModelInfo {
                                id: m.to_string(),
                                state: state_str,
                            });
                        } else if let Some(s) = item.as_str() {
                            running_models.push(s.to_string());
                            running_model_states.push(RunningModelInfo {
                                id: s.to_string(),
                                state: "ready".to_string(),
                            });
                        }
                    }
                }
            }
        }
    }

    let uptime_secs = if running && managed_by_tonic {
        state
            .router_started_at
            .lock()
            .ok()
            .and_then(|g| *g)
            .map(|started| (chrono::Utc::now() - started).num_seconds().max(0) as u64)
    } else {
        None
    };

    RouterStatus {
        running,
        managed_by_tonic,
        endpoint_url,
        ui_url,
        listen_host: host,
        listen_port: port,
        uptime_secs,
        binary_path,
        version,
        running_models,
        running_model_states,
        config_path,
    }
}

fn is_upstream_ready_status(status: u16, flexible: bool, ready: bool) -> bool {
    ready && ((200..300).contains(&status) || flexible && matches!(status, 404 | 426))
}

fn is_transient_reload_error(status: u16, body: &str) -> bool {
    if status < 500 {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("group is shutting down") || lower.contains("reloading")
}

pub async fn load_model(state: &AppState, id: &str) -> Result<String, String> {
    let token = tokio_util::sync::CancellationToken::new();
    {
        let mut loads = state.pending_loads.lock().map_err(|e| e.to_string())?;
        if loads.contains_key(id) {
            return Err("Already loading this model".into());
        }
        loads.insert(id.to_owned(), token.clone());
    }
    let result = tokio::select! {
    _=token.cancelled()=>Err("Stopped waiting for model. llama-swap may finish loading it.".into()),
    r=wait_for_model(state,id)=>r
    };
    state.pending_loads.lock().unwrap().remove(id);
    result
}
async fn wait_for_model(state: &AppState, id: &str) -> Result<String, String> {
    let owned = state.clone();
    let key = id.to_owned();
    let (endpoint, changed, health_check_timeout) = tokio::task::spawn_blocking(move || {
        let _writer = owned.config_writer.lock().map_err(|e| e.to_string())?;
        let config = make_config(&owned)?;
        let entry = config.models.get(&key).ok_or_else(|| {
            format!("{key} has no route. Check the installed backend and selected variant.")
        })?;
        let yaml = render_config(&config)?;
        let changed = write_text_if_changed(&owned.config_yaml_path(), &yaml)?;
        Ok::<_, String>((
            entry.check_endpoint.clone(),
            changed,
            config.health_check_timeout,
        ))
    })
    .await
    .map_err(|e| e.to_string())??;
    let timeout_secs = u64::from(health_check_timeout) + 15;
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };
    let flexible = matches!(endpoint.as_deref(), None | Some("none"));
    let path = endpoint
        .as_deref()
        .filter(|s| s.starts_with('/'))
        .unwrap_or("/health");
    let base = format!("http://{}:{port}", local_connect_host(&host));
    let url = format!("{base}/upstream/{id}{path}");
    let started = std::time::Instant::now();
    let mut delay = 50;
    let mut seen = false;
    tokio::time::timeout(std::time::Duration::from_secs(timeout_secs), async {
        loop {
            let resp = state
                .http_client
                .get(&url)
                .send()
                .await
                .map_err(|e| e.to_string())?;
            let code = resp.status().as_u16();
            let body = if code >= 400 {
                resp.text().await.unwrap_or_default()
            } else {
                String::new()
            };
            let router = get_router_status(state).await;
            let entry = router.running_model_states.iter().find(|m| m.id == id);
            let ready = entry.is_some_and(|m| m.state.eq_ignore_ascii_case("ready"));
            if is_upstream_ready_status(code, flexible, ready) {
                return Ok(format!(
                    "{id} ready in {} ms",
                    started.elapsed().as_millis()
                ));
            }
            if router.running && seen && entry.is_none() {
                return Err(format!("{id} exited before becoming ready"));
            }
            seen |= entry.is_some();
            let reloading = started.elapsed().as_secs() < 6
                && (is_transient_reload_error(code, &body) || code == 404 && changed);
            if !reloading
                && !matches!(code, 502 | 503)
                && (code >= 400 && !(flexible && matches!(code, 404 | 426) && entry.is_some()))
            {
                return Err(format!(
                    "Failed to load {id} (HTTP {code}): {}",
                    body.chars().take(300).collect::<String>()
                ));
            }
            if !seen && started.elapsed().as_secs() > 6 && router.running {
                return Err(format!(
                    "{id} is missing from llama-swap. Check the active configuration."
                ));
            }
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            delay = (delay * 2).min(500);
        }
    })
    .await
    .unwrap_or_else(|_| {
        Err(format!(
            "Timed out waiting for {id} after {timeout_secs} seconds"
        ))
    })
}
pub async fn unload_model(state: &AppState, model_id: &str) -> Result<(), String> {
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };
    let url = format!(
        "http://{}:{}/api/models/unload/{}",
        local_connect_host(&host),
        port,
        model_id
    );
    let resp = state
        .http_client
        .post(&url)
        .timeout(std::time::Duration::from_secs(30))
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
    let url = format!(
        "http://{}:{}/api/models/unload",
        local_connect_host(&host),
        port
    );
    let resp = state
        .http_client
        .post(&url)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("Failed to unload all models: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("llama-swap returned {}", resp.status()));
    }
    Ok(())
}

pub async fn test_model_inference(
    state: &AppState,
    model_id: &str,
    prompt: &str,
) -> Result<ModelTestResult, String> {
    let (host, port) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.listen_host.clone(), s.listen_port)
    };
    let connect_host = local_connect_host(&host);
    let owned = state.clone();
    let model_task = tokio::task::spawn_blocking(move || scan_local_models(&owned))
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|m| m.id == model_id)
        .map(|m| m.task)
        .unwrap_or_else(|| "chat".to_string());

    if model_task == "embed" {
        let url = format!("http://{}:{}/v1/embeddings", connect_host, port);
        let body = serde_json::json!({
            "model": model_id,
            "input": prompt
        });
        let started = std::time::Instant::now();
        let resp = state
            .http_client
            .post(&url)
            .json(&body)
            .timeout(std::time::Duration::from_secs(195))
            .send()
            .await
            .map_err(|e| format!("Failed to reach llama-swap: {}", e))?;

        let status_code = resp.status().as_u16();
        let text = resp.text().await.map_err(|e| e.to_string())?;
        let latency_ms = started.elapsed().as_millis() as u64;
        if status_code >= 400 {
            return Err(format!("HTTP {}: {}", status_code, text));
        }
        let parsed = serde_json::from_str::<serde_json::Value>(&text).ok();
        let dims = parsed
            .as_ref()
            .and_then(|v| v.get("data")?.get(0)?.get("embedding")?.as_array())
            .map(|a| a.len());
        let prompt_tokens = parsed
            .as_ref()
            .and_then(|v| v.get("usage")?.get("prompt_tokens")?.as_u64());
        let reply = match dims {
            Some(d) => format!("Embedding vector generated ({} dimensions).", d),
            None => text.chars().take(400).collect(),
        };
        return Ok(ModelTestResult {
            model_id: model_id.to_string(),
            latency_ms,
            prompt_ms: None,
            generation_ms: None,
            status_code,
            reply,
            prompt_tokens,
            completion_tokens: None,
            tokens_per_sec: None,
        });
    }

    let url = format!("http://{}:{}/v1/chat/completions", connect_host, port);
    let body = serde_json::json!({
        "model": model_id,
        "messages": [
            { "role": "user", "content": prompt }
        ],
        "max_tokens": 64,
        "temperature": 0.2
    });

    let started = std::time::Instant::now();
    let resp = state
        .http_client
        .post(&url)
        .json(&body)
        .timeout(std::time::Duration::from_secs(195))
        .send()
        .await
        .map_err(|e| format!("Failed to reach llama-swap: {}", e))?;

    let status_code = resp.status().as_u16();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    let latency_ms = started.elapsed().as_millis() as u64;

    if status_code >= 400 {
        return Err(format!("HTTP {}: {}", status_code, text));
    }

    let parsed = serde_json::from_str::<serde_json::Value>(&text).ok();
    let reply = parsed
        .as_ref()
        .and_then(|v| {
            v.get("choices")?
                .get(0)?
                .get("message")?
                .get("content")?
                .as_str()
                .map(|s| s.trim().to_string())
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| text.chars().take(400).collect());

    let prompt_tokens = parsed
        .as_ref()
        .and_then(|v| v.get("usage")?.get("prompt_tokens")?.as_u64());
    let completion_tokens = parsed
        .as_ref()
        .and_then(|v| v.get("usage")?.get("completion_tokens")?.as_u64());
    let tokens_per_sec = parsed
        .as_ref()
        .and_then(|v| v.get("timings")?.get("predicted_per_second")?.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0);

    Ok(ModelTestResult {
        model_id: model_id.to_string(),
        latency_ms,
        prompt_ms: parsed
            .as_ref()
            .and_then(|v| v.pointer("/timings/prompt_ms")?.as_f64()),
        generation_ms: parsed
            .as_ref()
            .and_then(|v| v.pointer("/timings/predicted_ms")?.as_f64()),
        status_code,
        reply,
        prompt_tokens,
        completion_tokens,
        tokens_per_sec,
    })
}

fn pick_onnx_file(files: &[PathBuf], prefix: &str) -> Option<PathBuf> {
    let mut matches: Vec<&PathBuf> = files
        .iter()
        .filter(|p| {
            p.file_name()
                .map(|s| {
                    let lower = s.to_string_lossy().to_ascii_lowercase();
                    lower.ends_with(".onnx") && lower.starts_with(prefix)
                })
                .unwrap_or(false)
        })
        .collect();
    if matches.is_empty() {
        return None;
    }
    matches.sort_by(|a, b| {
        let a_int8 = a
            .file_name()
            .map(|s| s.to_string_lossy().to_ascii_lowercase().contains(".int8."))
            .unwrap_or(false);
        let b_int8 = b
            .file_name()
            .map(|s| s.to_string_lossy().to_ascii_lowercase().contains(".int8."))
            .unwrap_or(false);
        b_int8.cmp(&a_int8).then_with(|| a.cmp(b))
    });
    Some(matches[0].clone())
}

/// Auto-detect CLI model flags for `sherpa-onnx-offline-websocket-server`
/// from a local Sherpa-ONNX model directory. Skipped if the user already
/// provided `--tokens` in `extra_args`.
fn build_sherpa_onnx_model_args(model_dir: &Path, extra_args: &str) -> Vec<String> {
    if extra_args.contains("--tokens") || !model_dir.is_dir() {
        return Vec::new();
    }

    let entries: Vec<PathBuf> = fs::read_dir(model_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();

    let mut args = Vec::new();
    let tokens_path = model_dir.join("tokens.txt");
    if tokens_path.is_file() {
        args.push(format!("--tokens=\"{}\"", tokens_path.to_string_lossy()));
    }

    let dir_lower = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    let encoder = pick_onnx_file(&entries, "encoder").or_else(|| {
        entries
            .iter()
            .find(|p| {
                let lower = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                lower.ends_with(".onnx") && lower.contains("encoder")
            })
            .cloned()
    });
    let decoder = pick_onnx_file(&entries, "decoder").or_else(|| {
        entries
            .iter()
            .find(|p| {
                let lower = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                lower.ends_with(".onnx") && lower.contains("decoder")
            })
            .cloned()
    });
    let joiner = pick_onnx_file(&entries, "joiner").or_else(|| {
        entries
            .iter()
            .find(|p| {
                let lower = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                lower.ends_with(".onnx") && lower.contains("joiner")
            })
            .cloned()
    });

    if let (Some(enc), Some(dec), Some(joi)) = (encoder.as_ref(), decoder.as_ref(), joiner.as_ref())
    {
        args.push(format!("--encoder=\"{}\"", enc.to_string_lossy()));
        args.push(format!("--decoder=\"{}\"", dec.to_string_lossy()));
        args.push(format!("--joiner=\"{}\"", joi.to_string_lossy()));

        let is_nemo_transducer = dir_lower.contains("parakeet")
            || dir_lower.contains("ribbon")
            || dir_lower.contains("nemo")
            || dir_lower.contains("tdt")
            || model_dir.join("bpe.vocab").is_file();
        if is_nemo_transducer && !extra_args.contains("--model-type") {
            args.push("--model-type=nemo_transducer".to_string());
        }
    } else if let (Some(enc), Some(dec)) = (encoder.as_ref(), decoder.as_ref()) {
        args.push(format!("--whisper-encoder=\"{}\"", enc.to_string_lossy()));
        args.push(format!("--whisper-decoder=\"{}\"", dec.to_string_lossy()));
    } else if let Some(model) = pick_onnx_file(&entries, "model") {
        if dir_lower.contains("sense-voice") || dir_lower.contains("sensevoice") {
            args.push(format!(
                "--sense-voice-model=\"{}\"",
                model.to_string_lossy()
            ));
        } else if dir_lower.contains("paraformer") {
            args.push(format!("--paraformer=\"{}\"", model.to_string_lossy()));
        } else if dir_lower.contains("nemo") {
            args.push(format!("--nemo-ctc-model=\"{}\"", model.to_string_lossy()));
        }
    }

    args
}

fn has_cli_flag(extra_args: &str, flag: &str) -> bool {
    let prefix = format!("{}=", flag);
    extra_args
        .split_whitespace()
        .any(|tok| tok == flag || tok.starts_with(&prefix))
}

fn default_sherpa_num_threads_for_cpus(logical_cpus: usize) -> usize {
    if logical_cpus >= 8 {
        4
    } else if logical_cpus >= 4 {
        3
    } else {
        2
    }
}

fn default_sherpa_num_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    default_sherpa_num_threads_for_cpus(logical)
}

fn extract_cuda_major_from_variant(variant_id: Option<&str>) -> Option<&'static str> {
    let v = variant_id?.to_ascii_lowercase();
    if v.starts_with("cuda-13") || v.starts_with("cuda13") {
        Some("13")
    } else if v.starts_with("cuda-12") || v.starts_with("cuda12") {
        Some("12")
    } else {
        None
    }
}

fn find_dll_in_dirs(dirs: &[PathBuf], dll_name: &str) -> Option<PathBuf> {
    for dir in dirs {
        if dir.join(dll_name).is_file() {
            return Some(dir.clone());
        }
    }
    None
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    #[cfg(target_os = "windows")]
    {
        a.to_string_lossy()
            .trim_end_matches(['\\', '/'])
            .eq_ignore_ascii_case(b.to_string_lossy().trim_end_matches(['\\', '/']))
    }
    #[cfg(not(target_os = "windows"))]
    {
        a == b
    }
}

fn collect_standard_windows_cuda_dirs(cuda_major: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let bin = PathBuf::from(cuda_path).join("bin");
        if bin.is_dir() {
            dirs.push(bin);
        }
    }
    #[cfg(target_os = "windows")]
    {
        // Standard NVIDIA CUDA Toolkit and cuDNN v9 install locations
        let cuda_root = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = fs::read_dir(&cuda_root) {
            let prefix = format!("v{}.", cuda_major);
            let mut matched: Vec<(u32, PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if let Some(rest) = name.strip_prefix(&prefix) {
                    let minor = rest
                        .chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect::<String>()
                        .parse::<u32>()
                        .unwrap_or(0);
                    let bin = entry.path().join("bin");
                    if bin.is_dir() {
                        matched.push((minor, bin));
                    }
                }
            }
            // Prefer newer CUDA minor versions (e.g. v12.9 / v12.8 before v12.4)
            matched.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, bin) in matched {
                dirs.push(bin);
            }
        }
        let cudnn_root = PathBuf::from(r"C:\Program Files\NVIDIA\CUDNN");
        if let Ok(entries) = fs::read_dir(&cudnn_root) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("v9") {
                    let bin_root = entry.path().join("bin");
                    if bin_root.join("cudnn64_9.dll").is_file() {
                        dirs.push(bin_root.clone());
                    }
                    if let Ok(sub_entries) = fs::read_dir(&bin_root) {
                        for sub in sub_entries.flatten() {
                            let sub_path = sub.path();
                            if sub_path.is_dir() {
                                if sub_path.join("cudnn64_9.dll").is_file() {
                                    dirs.push(sub_path.clone());
                                }
                                let x64 = sub_path.join("x64");
                                if x64.join("cudnn64_9.dll").is_file() {
                                    dirs.push(x64);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cuda_major;

    dirs
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SherpaCudaDllStatus {
    pub cuda_major: &'static str,
    pub has_cublas: bool,
    pub has_cudnn: bool,
    pub extra_dll_dirs: Vec<PathBuf>,
}

impl SherpaCudaDllStatus {
    pub fn is_gpu_ready(&self) -> bool {
        self.has_cublas && self.has_cudnn
    }
}

fn inspect_sherpa_cuda_dlls_in_dirs(
    bin_dir: Option<&Path>,
    tonic_cuda_dirs: &[PathBuf],
    system_path_dirs: &[PathBuf],
    standard_cuda_dirs: &[PathBuf],
    cuda_major: &'static str,
) -> SherpaCudaDllStatus {
    let cublas_dll = format!("cublasLt64_{}.dll", cuda_major);
    let cudnn_dll = "cudnn64_9.dll";

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(bd) = bin_dir {
        search_dirs.push(bd.to_path_buf());
    }
    search_dirs.extend_from_slice(tonic_cuda_dirs);
    search_dirs.extend_from_slice(system_path_dirs);
    search_dirs.extend_from_slice(standard_cuda_dirs);

    let cublas_dir = find_dll_in_dirs(&search_dirs, &cublas_dll);
    let cudnn_dir = find_dll_in_dirs(&search_dirs, cudnn_dll);

    let mut extra_dll_dirs = Vec::new();
    if let (Some(c_dir), Some(d_dir)) = (&cublas_dir, &cudnn_dir) {
        for dir in [c_dir, d_dir] {
            let is_bin_dir = bin_dir.map(|b| paths_equal(b, dir)).unwrap_or(false);
            let already_on_path = system_path_dirs.iter().any(|p| paths_equal(p, dir));
            if !is_bin_dir
                && !already_on_path
                && !extra_dll_dirs.iter().any(|e: &PathBuf| paths_equal(e, dir))
            {
                extra_dll_dirs.push(dir.clone());
            }
        }
    }

    SherpaCudaDllStatus {
        cuda_major,
        has_cublas: cublas_dir.is_some(),
        has_cudnn: cudnn_dir.is_some(),
        extra_dll_dirs,
    }
}

/// Inspect whether CUDA + cuDNN 9 runtime DLLs are available for a Sherpa-ONNX CUDA variant.
/// Returns `None` for non-CUDA variants (e.g. `cpu`).
pub fn inspect_sherpa_cuda_dlls(
    state: &AppState,
    bin_dir: Option<&Path>,
    variant_id: Option<&str>,
) -> Option<SherpaCudaDllStatus> {
    let cuda_major = extract_cuda_major_from_variant(variant_id)?;
    let tonic_cuda_dirs = find_installed_cuda_runtime_dirs(state, cuda_major);
    let system_path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    let standard_cuda_dirs = collect_standard_windows_cuda_dirs(cuda_major);

    Some(inspect_sherpa_cuda_dlls_in_dirs(
        bin_dir,
        &tonic_cuda_dirs,
        &system_path_dirs,
        &standard_cuda_dirs,
        cuda_major,
    ))
}

/// Resolve whether CUDA + cuDNN 9 runtime DLLs are available for a Sherpa-ONNX CUDA build,
/// returning any extra directories that need to be prepended to `PATH` when launching it.
#[cfg(test)]
fn resolve_sherpa_cuda_dll_dirs(
    bin_dir: Option<&Path>,
    tonic_cuda_dirs: &[PathBuf],
    system_path_dirs: &[PathBuf],
    standard_cuda_dirs: &[PathBuf],
    cuda_major: &'static str,
) -> Option<Vec<PathBuf>> {
    let status = inspect_sherpa_cuda_dlls_in_dirs(
        bin_dir,
        tonic_cuda_dirs,
        system_path_dirs,
        standard_cuda_dirs,
        cuda_major,
    );
    if status.is_gpu_ready() {
        Some(status.extra_dll_dirs)
    } else {
        None
    }
}

/// Build runtime performance & execution-provider arguments for `sherpa-onnx-offline-websocket-server`,
/// plus any extra DLL directories to prepend to `PATH` inside `tonic-sherpa`.
fn build_sherpa_onnx_runtime_args(
    state: &AppState,
    bin_path: &Path,
    variant_id: Option<&str>,
    extra_args: &str,
) -> (Vec<String>, Vec<PathBuf>) {
    let mut args = Vec::new();
    let mut extra_dll_dirs = Vec::new();

    if !has_cli_flag(extra_args, "--num-threads") {
        args.push(format!("--num-threads={}", default_sherpa_num_threads()));
    }
    if !has_cli_flag(extra_args, "--num-work-threads") {
        args.push("--num-work-threads=1".to_string());
    }

    let user_set_provider = has_cli_flag(extra_args, "--provider");
    if let Some(status) = inspect_sherpa_cuda_dlls(state, bin_path.parent(), variant_id) {
        if status.is_gpu_ready() {
            if !user_set_provider {
                args.push("--provider=cuda".to_string());
            }
            extra_dll_dirs = status.extra_dll_dirs;
        } else if !user_set_provider {
            // Avoid wasting startup time attempting to load onnxruntime_providers_cuda.dll
            // when CUDA / cuDNN 9 DLLs are unavailable.
            args.push("--provider=cpu".to_string());
        }
    }

    (args, extra_dll_dirs)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompatibleNvrtc {
    pub version: (i32, i32),
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RustingStrataRuntimeStatus {
    pub has_nvidia_gpu: bool,
    pub has_any_gpu: bool,
    pub compute_capability: Option<(i32, i32)>,
    pub nvrtc_path: Option<PathBuf>,
    pub nvrtc_version: Option<(i32, i32)>,
    pub nvrtc_source: Option<String>,
    pub needs_env_override: bool,
    pub incompatible_nvrtc: Option<IncompatibleNvrtc>,
}

impl RustingStrataRuntimeStatus {
    /// When an NVIDIA GPU is present, no compatible NVRTC was found, and an
    /// incompatible NVRTC exists (e.g. NVRTC 12.4 on a Blackwell `sm_120` GPU),
    /// explicitly selecting `--backend vulkan` in Auto mode prevents
    /// `rustingstrata.exe` from loading the incompatible NVRTC from `PATH` and
    /// failing with `NVRTC error 5`.
    pub fn should_fallback_to_vulkan(&self) -> bool {
        self.has_nvidia_gpu && self.nvrtc_path.is_none() && self.incompatible_nvrtc.is_some()
    }

    fn incompatible_nvrtc_detail(&self, incompat: &IncompatibleNvrtc) -> String {
        let (nv_maj, nv_min) = incompat.version;
        let arch = self
            .compute_capability
            .map(|(m, n)| format!("sm_{m}{n}"))
            .unwrap_or_else(|| "this GPU".to_string());
        if self.compute_capability.is_some_and(|(m, _)| m >= 10) {
            format!(
                "found NVRTC {nv_maj}.{nv_min} ({}) which does not support {arch} (requires CUDA 12.8+ / 13.x NVRTC)",
                incompat.source
            )
        } else if nv_maj >= 13
            && self
                .compute_capability
                .is_some_and(|(m, n)| m < 7 || (m == 7 && n < 5))
        {
            format!(
                "found NVRTC {nv_maj}.{nv_min} ({}) which dropped {arch} support (requires CUDA 12.x NVRTC)",
                incompat.source
            )
        } else {
            format!(
                "found incompatible NVRTC {nv_maj}.{nv_min} ({}) for {arch}",
                incompat.source
            )
        }
    }

    pub fn to_variant_runtime_status(&self) -> crate::backends::VariantRuntimeStatus {
        if self.has_nvidia_gpu {
            if let Some(src) = &self.nvrtc_source {
                let ver = self
                    .nvrtc_version
                    .map(|(maj, min)| format!(" {maj}.{min}"))
                    .unwrap_or_default();
                let message = if self.needs_env_override {
                    format!("CUDA ready — NVRTC{ver} auto-detected from {src}.")
                } else {
                    format!("CUDA ready — NVRTC{ver} detected ({src}).")
                };
                crate::backends::VariantRuntimeStatus {
                    level: "ready".into(),
                    message,
                }
            } else if let Some(incompat) = &self.incompatible_nvrtc {
                crate::backends::VariantRuntimeStatus {
                    level: "ready".into(),
                    message: format!(
                        "Vulkan ready — {}; auto-falling back to Vulkan.",
                        self.incompatible_nvrtc_detail(incompat)
                    ),
                }
            } else {
                crate::backends::VariantRuntimeStatus {
                    level: "ready".into(),
                    message: "Vulkan ready — no CUDA NVRTC found; will run on GPU via Vulkan."
                        .into(),
                }
            }
        } else if self.has_any_gpu {
            crate::backends::VariantRuntimeStatus {
                level: "ready".into(),
                message: "GPU ready — runs via Vulkan (or HIP on AMD ROCm).".into(),
            }
        } else {
            crate::backends::VariantRuntimeStatus {
                level: "ready".into(),
                message: "Ready — runs via Vulkan if supported, or fast CPU.".into(),
            }
        }
    }

    pub fn probe_summary(&self) -> String {
        if self.has_nvidia_gpu {
            if let Some(src) = &self.nvrtc_source {
                let ver = self
                    .nvrtc_version
                    .map(|(maj, min)| format!(" {maj}.{min}"))
                    .unwrap_or_default();
                if self.needs_env_override {
                    format!("CUDA ready (NVRTC{ver} auto-detected from {src}).")
                } else {
                    format!("CUDA ready (NVRTC{ver} detected via {src}).")
                }
            } else if let Some(incompat) = &self.incompatible_nvrtc {
                format!(
                    "Vulkan fallback ({}).",
                    self.incompatible_nvrtc_detail(incompat)
                )
            } else {
                "No CUDA NVRTC found — will run on GPU via Vulkan.".to_string()
            }
        } else if self.has_any_gpu {
            "GPU ready via Vulkan / HIP.".to_string()
        } else {
            "Ready via Vulkan / fast CPU.".to_string()
        }
    }
}

/// Returns whether an NVRTC `(major, minor)` version can compile PTX/SASS for
/// a GPU with CUDA compute capability `(cc_major, cc_minor)`.
pub(crate) fn nvrtc_supports_compute_capability(nvrtc: (i32, i32), cc: (i32, i32)) -> bool {
    let (nv_maj, nv_min) = nvrtc;
    let (cc_maj, cc_min) = cc;
    if cc_maj >= 10 {
        // Blackwell (sm_100 / sm_120 / sm_121) requires CUDA / NVRTC 12.8+
        return nv_maj > 12 || (nv_maj == 12 && nv_min >= 8);
    }
    if cc_maj < 7 || (cc_maj == 7 && cc_min < 5) {
        // CUDA 13.0+ dropped Maxwell / Pascal / Volta (< sm_75)
        return nv_maj < 13;
    }
    if cc_maj == 9 || (cc_maj == 8 && cc_min >= 9) {
        // Hopper (sm_90) / Ada (sm_89) require CUDA / NVRTC 11.8+
        return nv_maj > 11 || (nv_maj == 11 && nv_min >= 8);
    }
    true
}

#[cfg(target_os = "windows")]
fn probe_nvrtc_dll_version_uncached(path: &Path) -> Option<(i32, i32)> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::{PCSTR, PCWSTR};
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LoadLibraryW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `wide` is NUL-terminated; handle is freed before returning;
    // `nvrtcVersion` is a standard C ABI function writing two `i32`s.
    unsafe {
        let handle = LoadLibraryExW(
            PCWSTR(wide.as_ptr()),
            None,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
        .or_else(|_| LoadLibraryW(PCWSTR(wide.as_ptr())))
        .ok()?;
        let result =
            GetProcAddress(handle, PCSTR(c"nvrtcVersion".as_ptr().cast())).and_then(|proc_addr| {
                let func: unsafe extern "C" fn(*mut i32, *mut i32) -> i32 =
                    std::mem::transmute(proc_addr);
                let mut major = 0i32;
                let mut minor = 0i32;
                let rc = func(&mut major, &mut minor);
                if rc == 0 && major > 0 {
                    Some((major, minor))
                } else {
                    None
                }
            });
        let _ = FreeLibrary(handle);
        result
    }
}

#[cfg(not(target_os = "windows"))]
fn probe_nvrtc_dll_version_uncached(_path: &Path) -> Option<(i32, i32)> {
    None
}

fn probe_nvrtc_dll_version(path: &Path) -> Option<(i32, i32)> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type CacheKey = (PathBuf, u64, u128);
    type NvrtcVersionCache = Mutex<HashMap<CacheKey, Option<(i32, i32)>>>;
    static CACHE: OnceLock<NvrtcVersionCache> = OnceLock::new();

    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let key = (path.to_path_buf(), meta.len(), mtime);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&cached) = guard.get(&key) {
            return cached;
        }
    }
    let version = probe_nvrtc_dll_version_uncached(path);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, version);
    }
    version
}

#[allow(clippy::too_many_arguments)]
fn inspect_rustingstrata_nvrtc_in_dirs<F>(
    has_nvidia_gpu: bool,
    has_any_gpu: bool,
    prefer_cuda_13: bool,
    compute_capability: Option<(i32, i32)>,
    env_nvrtc: Option<&Path>,
    bundled_dirs: &[PathBuf],
    system_dirs: &[PathBuf],
    standard_cuda_dirs: &[PathBuf],
    tonic_cuda_dirs: &[(String, PathBuf)],
    probe_version: F,
) -> RustingStrataRuntimeStatus
where
    F: Fn(&Path) -> Option<(i32, i32)>,
{
    if !has_nvidia_gpu {
        return RustingStrataRuntimeStatus {
            has_nvidia_gpu,
            has_any_gpu,
            compute_capability,
            nvrtc_path: None,
            nvrtc_version: None,
            nvrtc_source: None,
            needs_env_override: false,
            incompatible_nvrtc: None,
        };
    }

    let mut first_incompatible: Option<IncompatibleNvrtc> = None;
    let mut check_candidate = |candidate: PathBuf,
                               source: String,
                               needs_env_override: bool|
     -> Option<RustingStrataRuntimeStatus> {
        let ver = probe_version(&candidate);
        if let (Some(cc), Some(v)) = (compute_capability, ver) {
            if !nvrtc_supports_compute_capability(v, cc) {
                if first_incompatible.is_none() {
                    first_incompatible = Some(IncompatibleNvrtc { version: v, source });
                }
                return None;
            }
        }
        Some(RustingStrataRuntimeStatus {
            has_nvidia_gpu,
            has_any_gpu,
            compute_capability,
            nvrtc_path: Some(candidate),
            nvrtc_version: ver,
            nvrtc_source: Some(source),
            needs_env_override,
            incompatible_nvrtc: None,
        })
    };

    if let Some(p) = env_nvrtc.filter(|p| p.is_file()) {
        if let Some(status) = check_candidate(p.to_path_buf(), "STRATA_NVRTC".to_string(), false) {
            return status;
        }
    }

    let dll_names: [&str; 2] = if prefer_cuda_13 {
        ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"]
    } else {
        ["nvrtc64_120_0.dll", "nvrtc64_130_0.dll"]
    };

    for dll in dll_names {
        for dir in bundled_dirs {
            let candidate = dir.join(dll);
            if candidate.is_file() {
                if let Some(status) =
                    check_candidate(candidate, "RustingStrata (bundled)".to_string(), true)
                {
                    return status;
                }
            }
        }
    }

    for dll in dll_names {
        for dir in system_dirs {
            let candidate = dir.join(dll);
            if candidate.is_file() {
                if let Some(status) =
                    check_candidate(candidate, "system PATH / CUDA_PATH".to_string(), false)
                {
                    return status;
                }
            }
        }
    }

    for dll in dll_names {
        for dir in standard_cuda_dirs {
            let candidate = dir.join(dll);
            if candidate.is_file() {
                if let Some(status) = check_candidate(candidate, "CUDA Toolkit".to_string(), true) {
                    return status;
                }
            }
        }
    }

    for dll in dll_names {
        for (label, dir) in tonic_cuda_dirs {
            let candidate = dir.join(dll);
            if candidate.is_file() {
                if let Some(status) = check_candidate(candidate, label.clone(), true) {
                    return status;
                }
            }
        }
    }

    RustingStrataRuntimeStatus {
        has_nvidia_gpu,
        has_any_gpu,
        compute_capability,
        nvrtc_path: None,
        nvrtc_version: None,
        nvrtc_source: None,
        needs_env_override: false,
        incompatible_nvrtc: first_incompatible,
    }
}

pub fn inspect_rustingstrata_runtime(state: &AppState) -> RustingStrataRuntimeStatus {
    let cuda_ver = crate::nvidia::cuda_version();
    let compute_capability = crate::nvidia::compute_capability();
    let has_nvidia_gpu = cuda_ver.is_some();
    let has_any_gpu = has_nvidia_gpu
        || state
            .cached_static_gpus
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|gpus| !gpus.is_empty()))
            .unwrap_or(false);
    let prefer_cuda_13 = cuda_ver.is_some_and(|v| v >= 13000);

    let env_nvrtc = std::env::var_os("STRATA_NVRTC")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let mut bundled_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(installed) = state.installed_backends.lock() {
        for rec in installed.values() {
            if rec.backend_id != "rustingstrata" {
                continue;
            }
            if let Some(parent) = Path::new(&rec.executable_path).parent() {
                if parent.is_dir() && !bundled_dirs.iter().any(|d| paths_equal(d, parent)) {
                    bundled_dirs.push(parent.to_path_buf());
                }
            }
            let install_dir = PathBuf::from(&rec.install_dir);
            if install_dir.is_dir() && !bundled_dirs.iter().any(|d| paths_equal(d, &install_dir)) {
                bundled_dirs.push(install_dir);
            }
        }
    }

    let mut system_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let bin = PathBuf::from(&cuda_path).join("bin");
        if bin.is_dir() {
            system_dirs.push(bin.clone());
            let x64 = bin.join("x64");
            if x64.is_dir() {
                system_dirs.push(x64);
            }
        }
    }

    let mut standard_cuda_dirs: Vec<PathBuf> = Vec::new();
    let majors: [&str; 2] = if prefer_cuda_13 {
        ["13", "12"]
    } else {
        ["12", "13"]
    };
    for major in majors {
        for dir in collect_standard_windows_cuda_dirs(major) {
            let x64 = dir.join("x64");
            if !standard_cuda_dirs.iter().any(|d| paths_equal(d, &dir)) {
                standard_cuda_dirs.push(dir);
            }
            if x64.is_dir() && !standard_cuda_dirs.iter().any(|d| paths_equal(d, &x64)) {
                standard_cuda_dirs.push(x64);
            }
        }
    }

    let mut tonic_cuda_dirs = Vec::new();
    for major in majors {
        tonic_cuda_dirs.extend(find_installed_cuda_runtime_dirs_with_labels(state, major));
    }

    inspect_rustingstrata_nvrtc_in_dirs(
        has_nvidia_gpu,
        has_any_gpu,
        prefer_cuda_13,
        compute_capability,
        env_nvrtc.as_deref(),
        &bundled_dirs,
        &system_dirs,
        &standard_cuda_dirs,
        &tonic_cuda_dirs,
        probe_nvrtc_dll_version,
    )
}

pub(crate) fn build_rustingstrata_env_from_status(
    status: &RustingStrataRuntimeStatus,
) -> Vec<String> {
    if status.needs_env_override {
        if let Some(path) = &status.nvrtc_path {
            let mut env = vec![format!("STRATA_NVRTC={}", path.to_string_lossy())];
            if let Some(dir) = path.parent() {
                let dir_str = dir.to_string_lossy();
                if let Ok(current_path) = std::env::var("PATH") {
                    if !current_path.is_empty() {
                        #[cfg(windows)]
                        let sep = ';';
                        #[cfg(not(windows))]
                        let sep = ':';
                        env.push(format!("PATH={dir_str}{sep}{current_path}"));
                    }
                }
            }
            return env;
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_models() -> Vec<(String, String, String)> {
        vec![
            ("qwen-7b".into(), "chat".into(), "auto".into()),
            ("llava-7b".into(), "vision".into(), "auto".into()),
            ("bge-embed".into(), "embed".into(), "auto".into()),
            ("whisper-base".into(), "audio".into(), "auto".into()),
            ("flux-dev".into(), "image".into(), "auto".into()),
        ]
    }

    #[test]
    fn single_mode_all_auto_produces_empty_groups() {
        let groups = build_groups_map("single", &sample_models());
        assert!(groups.is_empty());
    }

    #[test]
    fn single_mode_honors_coexist_and_exclusive_overrides() {
        let models = vec![
            ("qwen-7b".into(), "chat".into(), "auto".into()),
            ("bge-embed".into(), "embed".into(), "coexist".into()),
            ("llama-70b".into(), "chat".into(), "exclusive".into()),
        ];
        let groups = build_groups_map("single", &models);
        assert_eq!(groups.len(), 2);
        assert_eq!(
            groups.get("pinned"),
            Some(&SwapGroupEntry {
                swap: false,
                exclusive: false,
                persistent: true,
                members: vec!["bge-embed".into()],
            })
        );
        assert_eq!(
            groups.get("exclusive"),
            Some(&SwapGroupEntry {
                swap: true,
                exclusive: true,
                persistent: false,
                members: vec!["llama-70b".into()],
            })
        );
    }

    #[test]
    fn by_task_mode_partitions_non_exclusive_categories() {
        let groups = build_groups_map("byTask", &sample_models());
        assert_eq!(groups.len(), 4);
        assert_eq!(groups["chat"].members, vec!["qwen-7b", "llava-7b"]);
        assert!(groups["chat"].swap);
        assert!(!groups["chat"].exclusive);
        assert!(!groups["embed"].swap);
        assert!(!groups["embed"].exclusive);
        assert!(groups["audio"].swap);
        assert!(!groups["audio"].exclusive);
        assert!(groups["image"].swap);
        assert!(!groups["image"].exclusive);
    }

    #[test]
    fn concurrent_mode_groups_auto_together_and_respects_overrides() {
        let models = vec![
            ("qwen-7b".into(), "chat".into(), "auto".into()),
            ("whisper-base".into(), "audio".into(), "auto".into()),
            ("bge-embed".into(), "embed".into(), "coexist".into()),
            ("llama-70b".into(), "chat".into(), "exclusive".into()),
        ];
        let groups = build_groups_map("concurrent", &models);
        assert_eq!(groups.len(), 3);
        assert_eq!(
            groups["concurrent"],
            SwapGroupEntry {
                swap: false,
                exclusive: false,
                persistent: false,
                members: vec!["qwen-7b".into(), "whisper-base".into()],
            }
        );
        assert!(groups["pinned"].persistent);
        assert!(groups["exclusive"].exclusive);
    }

    #[test]
    fn write_text_if_changed_skips_identical_writes() {
        let dir =
            std::env::temp_dir().join(format!("tonic-llama-swap-test-{}", std::process::id()));
        let path = dir.join("llama-swap-config.yaml");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(write_text_if_changed(&path, "models: {}\n"), Ok(true));
        assert_eq!(write_text_if_changed(&path, "models: {}\n"), Ok(false));
        assert_eq!(
            write_text_if_changed(&path, "models:\n  a:\n    cmd: echo\n"),
            Ok(true)
        );
        assert_eq!(
            write_text_if_changed(&path, "models:\n  a:\n    cmd: echo\n"),
            Ok(false)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_transient_group_shutdown_error() {
        let payload = r#"{"src":"llama-swap","error":{"message":"unspecific error: group is shutting down","type":"server_error","param":null,"code":"internal_error"}}"#;
        assert!(is_transient_reload_error(500, payload));
        assert!(!is_transient_reload_error(400, payload));
        assert!(!is_transient_reload_error(
            500,
            r#"{"error":{"message":"model file not found"}}"#
        ));
    }

    #[test]
    fn upstream_ready_status_accepts_2xx_404_and_426() {
        assert!(!is_upstream_ready_status(404, false, true));
        assert!(!is_upstream_ready_status(200, true, false));
        assert!(is_upstream_ready_status(200, true, true));
        assert!(is_upstream_ready_status(204, true, true));
        assert!(is_upstream_ready_status(404, true, true));
        assert!(is_upstream_ready_status(426, true, true));
        assert!(!is_upstream_ready_status(500, true, true));
        assert!(!is_upstream_ready_status(502, true, true));
        assert!(!is_upstream_ready_status(503, true, true));
    }

    #[test]
    fn builds_sherpa_onnx_nemo_transducer_args_for_ribbon_dir() {
        let dir = std::env::temp_dir()
            .join(format!("tonic-sherpa-test-{}", std::process::id()))
            .join("sherpa-onnx-ribbon-1-int8");
        let _ = fs::remove_dir_all(dir.parent().unwrap());
        fs::create_dir_all(&dir).unwrap();
        for f in [
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
            "bpe.vocab",
        ] {
            fs::write(dir.join(f), b"stub").unwrap();
        }

        let args = build_sherpa_onnx_model_args(&dir, "");
        assert!(args
            .iter()
            .any(|a| a.starts_with("--tokens=\"") && a.ends_with("tokens.txt\"")));
        assert!(args
            .iter()
            .any(|a| a.starts_with("--encoder=\"") && a.ends_with("encoder.int8.onnx\"")));
        assert!(args
            .iter()
            .any(|a| a.starts_with("--decoder=\"") && a.ends_with("decoder.int8.onnx\"")));
        assert!(args
            .iter()
            .any(|a| a.starts_with("--joiner=\"") && a.ends_with("joiner.int8.onnx\"")));
        assert!(args.iter().any(|a| a == "--model-type=nemo_transducer"));

        // Respect manual --tokens override in extra_args
        assert!(build_sherpa_onnx_model_args(&dir, "--tokens=custom.txt").is_empty());

        let _ = fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn builds_whisper_server_cmd_with_openai_inference_path() {
        let cmd = build_whisper_server_cmd("whisper-server.exe", "model.bin", "");
        assert_eq!(
            cmd,
            "\"whisper-server.exe\" --port ${PORT} -m \"model.bin\" --inference-path /v1/audio/transcriptions"
        );

        let custom = build_whisper_server_cmd(
            "whisper-server.exe",
            "model.bin",
            "--inference-path /inference --convert",
        );
        assert_eq!(
            custom,
            "\"whisper-server.exe\" --port ${PORT} -m \"model.bin\" --inference-path /inference --convert"
        );
    }

    #[test]
    fn builds_windows_startup_command_without_unc_prefix() {
        assert_eq!(
            build_windows_startup_command(Path::new(r"C:\Program Files\Tonic\tonic.exe")),
            "\"C:\\Program Files\\Tonic\\tonic.exe\" --start-router"
        );
        assert_eq!(
            build_windows_startup_command(Path::new(
                r"\\?\C:\Users\me\AppData\Local\Tonic\tonic.exe"
            )),
            "\"C:\\Users\\me\\AppData\\Local\\Tonic\\tonic.exe\" --start-router"
        );
    }

    #[test]
    fn builds_hooks_only_when_preload_models_exist() {
        assert_eq!(build_hooks(vec![]), None);
        let hooks = build_hooks(vec!["sherpa-onnx-ribbon-1-int8".into()]).unwrap();
        let yaml = serde_yaml::to_string(&hooks).unwrap();
        assert!(yaml.contains("on_startup:"));
        assert!(yaml.contains("preload:"));
        assert!(yaml.contains("- sherpa-onnx-ribbon-1-int8"));
    }

    #[test]
    fn resolves_sherpa_cuda_dll_dirs_only_when_both_cublas_and_cudnn_exist() {
        let base =
            std::env::temp_dir().join(format!("tonic-sherpa-cuda-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let bin_dir = base.join("sherpa");
        let llama_cuda_dir = base.join("llama-cuda13");
        let cudnn_dir = base.join("cudnn9");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&llama_cuda_dir).unwrap();
        fs::create_dir_all(&cudnn_dir).unwrap();

        // Missing both -> None
        assert!(resolve_sherpa_cuda_dll_dirs(
            Some(&bin_dir),
            std::slice::from_ref(&llama_cuda_dir),
            &[],
            std::slice::from_ref(&cudnn_dir),
            "13"
        )
        .is_none());

        // Only cublasLt64_13.dll without cudnn64_9.dll -> None
        fs::write(llama_cuda_dir.join("cublasLt64_13.dll"), b"stub").unwrap();
        assert!(resolve_sherpa_cuda_dll_dirs(
            Some(&bin_dir),
            std::slice::from_ref(&llama_cuda_dir),
            &[],
            std::slice::from_ref(&cudnn_dir),
            "13"
        )
        .is_none());

        // Both present -> returns both extra dirs (excluding bin_dir and system PATH dirs)
        fs::write(cudnn_dir.join("cudnn64_9.dll"), b"stub").unwrap();
        let dirs = resolve_sherpa_cuda_dll_dirs(
            Some(&bin_dir),
            std::slice::from_ref(&llama_cuda_dir),
            std::slice::from_ref(&cudnn_dir),
            &[],
            "13",
        )
        .unwrap();
        assert_eq!(dirs, vec![llama_cuda_dir.clone()]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sherpa_cli_flag_and_thread_defaults_work() {
        assert!(has_cli_flag(
            "--num-threads=6 --debug=true",
            "--num-threads"
        ));
        assert!(has_cli_flag("--provider cuda", "--provider"));
        assert!(!has_cli_flag("--num-work-threads=2", "--num-threads"));
        assert_eq!(default_sherpa_num_threads_for_cpus(2), 2);
        assert_eq!(default_sherpa_num_threads_for_cpus(6), 3);
        assert_eq!(default_sherpa_num_threads_for_cpus(14), 4);
        assert_eq!(extract_cuda_major_from_variant(Some("cuda-13")), Some("13"));
        assert_eq!(extract_cuda_major_from_variant(Some("cuda-12")), Some("12"));
        assert_eq!(extract_cuda_major_from_variant(Some("cpu")), None);
    }

    #[test]
    fn classifies_http_log_levels_and_drains_chunked_lines() {
        assert_eq!(classify_log_level("[INFO] llama-swap listening"), "info");
        assert_eq!(
            classify_log_level("llm_load_tensors: offloading 32 layers"),
            "info"
        );
        assert_eq!(classify_log_level("[WARN] metrics: missing json"), "warn");
        assert_eq!(classify_log_level("[ERROR] failed to start"), "error");
        assert_eq!(
            classify_log_level("CUDA out of memory while allocating"),
            "error"
        );
        assert_eq!(classify_log_level("0.00.002.907 I srv ready"), "info");
        assert_eq!(classify_log_level("0.00.002.907 W srv slow"), "warn");
        assert_eq!(classify_log_level("0.00.002.907 E srv crash"), "error");
        assert_eq!(local_connect_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(local_connect_host("::"), "127.0.0.1");
        assert_eq!(local_connect_host("127.0.0.1"), "127.0.0.1");

        let mut buf = b"[INFO] line one\r\n\n[WARN] par".to_vec();
        assert_eq!(
            drain_complete_log_lines(&mut buf),
            vec!["[INFO] line one".to_string()]
        );
        buf.extend_from_slice(b"tial line\n");
        assert_eq!(
            drain_complete_log_lines(&mut buf),
            vec!["[WARN] partial line".to_string()]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn builds_llama_server_cmd_with_fit_kv_and_mmproj() {
        let tmp =
            std::env::temp_dir().join(format!("tonic-mmproj-test-{}.gguf", std::process::id()));
        fs::write(&tmp, b"stub").unwrap();

        let base_model = crate::models::LocalModel {
            id: "demo-vl".into(),
            name: "demo-vl".into(),
            file_path: "C:\\models\\demo-vl.gguf".into(),
            size_bytes: 1_000_000,
            backend_id: "llama.cpp".into(),
            task: "vision".into(),
            quantization: Some("Q4_K_M".into()),
            format: "GGUF".into(),
            source_dir: "C:\\models".into(),
            favorite: false,
            variant_id: None,
            parallel_slots: Some(2),
            ctx_size: Some(16384),
            gpu_layers: None,
            gpu_fit_mode: "auto".into(),
            kv_cache_preset: Some("q8_0".into()),
            mmproj_path: None,
            rustingstrata: None,
            betelgeuse: None,
            audiocpp: None,
            detected_audio_family: None,
            detected_audio_task: None,
            detected_audio_variant: None,
            detected_mmproj_path: Some(tmp.to_string_lossy().into_owned()),
            detected_mmproj_size_bytes: 4,
            available_mmproj_files: Vec::new(),
            detected_draft_path: None,
            detected_draft_kind: None,
            available_draft_files: Vec::new(),
            gguf_meta: None,
            extra_args: String::new(),
            ttl_secs: None,
            custom_cmd: None,
            concurrency: "auto".into(),
            preload_on_start: false,
            has_installed_backend: true,
            routable: true,
            backend_note: None,
        };

        let modern_caps = crate::backends::BackendCliCaps {
            supports_fit: true,
            supports_fa_value: true,
            supports_kv_quant: true,
            supports_mmproj: true,
            tuning: 0,
        };
        let cmd = build_llama_server_cmd("C:\\bin\\llama-server.exe", &base_model, modern_caps);
        assert!(cmd.contains("--fit on"));
        assert!(cmd.contains("-fa on"));
        assert!(cmd.contains("-ctk q8_0"));
        assert!(cmd.contains("-ctv q8_0"));
        assert!(cmd.contains(&format!("--mmproj \"{}\"", tmp.to_string_lossy())));

        // Legacy binary without --fit and with boolean -fa
        let legacy_caps = crate::backends::BackendCliCaps {
            supports_fit: false,
            supports_fa_value: false,
            supports_kv_quant: true,
            supports_mmproj: true,
            tuning: 0,
        };
        let legacy_cmd =
            build_llama_server_cmd("C:\\bin\\llama-server.exe", &base_model, legacy_caps);
        assert!(!legacy_cmd.contains("--fit"));
        assert!(legacy_cmd.contains(" -fa "));
        assert!(!legacy_cmd.contains("-fa on"));

        // Manual gpu_layers disables --fit, and duplicate extra_args skip emitted flags
        let mut manual = base_model.clone();
        manual.gpu_layers = Some(32);
        manual.extra_args = "-ctk q4_0 --mmproj \"C:\\other.gguf\"".into();
        let manual_cmd = build_llama_server_cmd("C:\\bin\\llama-server.exe", &manual, modern_caps);
        assert!(!manual_cmd.contains("--fit"));
        assert!(manual_cmd.contains("-ngl 32"));
        assert!(!manual_cmd.contains("-ctk q8_0"));
        assert!(manual_cmd.contains("-ctv q8_0"));
        assert!(!manual_cmd.contains(&tmp.to_string_lossy().to_string()));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn builds_rustingstrata_server_cmd_with_spaces_kv_mmproj_and_cpu_mode() {
        let tmp = std::env::temp_dir().join(format!(
            "tonic strata mmproj test {}.gguf",
            std::process::id()
        ));
        fs::write(&tmp, b"stub").unwrap();

        let base_model = crate::models::LocalModel {
            id: "qwen3.6-35b".into(),
            name: "qwen3.6-35b".into(),
            file_path: "C:\\My Models\\Qwen 3.6\\Qwen3.6-35B-A3B.gguf".into(),
            size_bytes: 1_000_000,
            backend_id: "rustingstrata".into(),
            task: "vision".into(),
            quantization: Some("Q5_K_M".into()),
            format: "GGUF".into(),
            source_dir: "C:\\My Models".into(),
            favorite: false,
            variant_id: None,
            parallel_slots: Some(4),
            ctx_size: Some(32768),
            gpu_layers: None,
            gpu_fit_mode: "auto".into(),
            kv_cache_preset: Some("q8_0".into()),
            mmproj_path: None,
            rustingstrata: None,
            betelgeuse: None,
            audiocpp: None,
            detected_audio_family: None,
            detected_audio_task: None,
            detected_audio_variant: None,
            detected_mmproj_path: Some(tmp.to_string_lossy().into_owned()),
            detected_mmproj_size_bytes: 4,
            available_mmproj_files: Vec::new(),
            detected_draft_path: None,
            detected_draft_kind: None,
            available_draft_files: Vec::new(),
            gguf_meta: None,
            extra_args: String::new(),
            ttl_secs: None,
            custom_cmd: None,
            concurrency: "auto".into(),
            preload_on_start: false,
            has_installed_backend: true,
            routable: true,
            backend_note: None,
        };

        let bin = "C:\\Program Files\\Tonic\\backends\\rustingstrata\\win-x64\\rustingstrata.exe";
        let cmd = build_rustingstrata_server_cmd(bin, &base_model, None);
        assert!(cmd.starts_with(&format!("\"{}\" serve ", bin)));
        assert!(cmd.contains("--addr 127.0.0.1:${PORT}"));
        assert!(cmd.contains("--model \"C:\\My Models\\Qwen 3.6\\Qwen3.6-35B-A3B.gguf\""));
        assert!(cmd.contains("--no-webui"));
        assert!(cmd.contains("--gpu"));
        assert!(!cmd.contains("--fast-cpu"));
        assert!(cmd.contains("--parallel 4"));
        assert!(cmd.contains("--ctx 32768"));
        assert!(cmd.contains("--kv q8"));
        assert!(cmd.contains(&format!("--mmproj \"{}\"", tmp.to_string_lossy())));

        // Fallback GPU backend applies only when model is on Auto (no explicit gpu_backend)
        let fallback_cmd = build_rustingstrata_server_cmd(bin, &base_model, Some("vulkan"));
        assert!(fallback_cmd.contains("--backend vulkan"));

        // CPU-only mode uses --fast-cpu, q4_0 maps to --kv q4, and disabled mmproj emits --mmproj none
        let mut cpu_model = base_model.clone();
        cpu_model.gpu_layers = Some(0);
        cpu_model.kv_cache_preset = Some("q4_0".into());
        cpu_model.mmproj_path = Some(String::new());
        let cpu_cmd = build_rustingstrata_server_cmd(bin, &cpu_model, Some("vulkan"));
        assert!(cpu_cmd.contains("--fast-cpu"));
        assert!(!cpu_cmd.contains("--gpu"));
        assert!(!cpu_cmd.contains("--backend vulkan"));
        assert!(cpu_cmd.contains("--kv q4"));
        assert!(cpu_cmd.contains("--mmproj none"));

        // Structured RustingStrata tuning options + q2 KV cache
        let mut tuned = base_model.clone();
        tuned.kv_cache_preset = Some("q2".into());
        tuned.rustingstrata = Some(crate::state::RustingStrataOptions {
            gpu_backend: Some("vulkan".into()),
            kv_host: Some(true),
            vram_margin_mb: Some(768),
            mtp_drafts: Some(2),
            ple_rows: Some("ram".into()),
            arena: Some(true),
            enable_webui: Some(true),
        });
        let tuned_cmd = build_rustingstrata_server_cmd(bin, &tuned, None);
        assert!(tuned_cmd.contains("--gpu"));
        assert!(!tuned_cmd.contains("--no-webui"));
        assert!(tuned_cmd.contains("--backend vulkan"));
        assert!(tuned_cmd.contains("--kv q2"));
        assert!(tuned_cmd.contains("--kv-host all"));
        assert!(tuned_cmd.contains("--vram-margin 768"));
        assert!(tuned_cmd.contains("--mtp 2"));
        assert!(tuned_cmd.contains("--ple-rows ram"));
        assert!(tuned_cmd.contains("--arena"));

        // Explicit extra_args flags suppress duplicate generated flags
        let mut custom = tuned.clone();
        custom.extra_args =
            "--backend cuda --kv turbo4 --ctx 8192 --mmproj none --kv-host 16 --vram-margin 256 --mtp 0 --ple-rows disk"
                .into();
        let custom_cmd = build_rustingstrata_server_cmd(bin, &custom, Some("vulkan"));
        assert!(custom_cmd.contains("--backend cuda"));
        assert!(!custom_cmd.contains("--backend vulkan"));
        assert!(custom_cmd.contains("--kv turbo4"));
        assert!(!custom_cmd.contains("--kv q2"));
        assert!(!custom_cmd.contains("--ctx 32768"));
        assert!(!custom_cmd.contains("--kv-host all"));
        assert!(!custom_cmd.contains("--vram-margin 768"));
        assert!(!custom_cmd.contains("--mtp 2"));
        assert!(!custom_cmd.contains("--ple-rows ram"));
        assert!(!custom_cmd.contains(&tmp.to_string_lossy().to_string()));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn builds_audiocpp_server_cmd_with_spaces_defaults_and_overrides() {
        let base_model = crate::models::LocalModel {
            id: "Qwen3-TTS-12Hz-1.7B-CustomVoice".into(),
            name: "Qwen3-TTS-12Hz-1.7B-CustomVoice".into(),
            file_path: "C:\\My Models\\Qwen3-TTS-12Hz-1.7B-CustomVoice".into(),
            size_bytes: 4_500_000_000,
            backend_id: "audio.cpp".into(),
            task: "tts".into(),
            quantization: Some("Safetensors".into()),
            format: "Safetensors (audio.cpp)".into(),
            source_dir: "C:\\My Models".into(),
            favorite: false,
            variant_id: None,
            parallel_slots: None,
            ctx_size: None,
            gpu_layers: None,
            gpu_fit_mode: "auto".into(),
            kv_cache_preset: None,
            mmproj_path: None,
            rustingstrata: None,
            betelgeuse: None,
            audiocpp: Some(crate::state::AudioCppOptions {
                family: None,
                audio_task: None,
                compute_backend: None,
                voice_id: Some("Vivian".into()),
                instruct: Some("Speak warmly and clearly".into()),
                language: Some("English".into()),
                voice_ref: None,
                reference_text: None,
                threads: Some(6),
            }),
            detected_audio_family: Some("qwen3_tts".into()),
            detected_audio_task: Some("tts".into()),
            detected_audio_variant: Some("custom_voice".into()),
            detected_mmproj_path: None,
            detected_mmproj_size_bytes: 0,
            available_mmproj_files: Vec::new(),
            detected_draft_path: None,
            detected_draft_kind: None,
            available_draft_files: Vec::new(),
            gguf_meta: None,
            extra_args: String::new(),
            ttl_secs: None,
            custom_cmd: None,
            concurrency: "auto".into(),
            preload_on_start: false,
            has_installed_backend: true,
            routable: true,
            backend_note: None,
        };

        let bin = "C:\\Program Files\\Tonic\\backends\\audio.cpp\\cuda-12\\audiocpp_server.exe";
        let cmd = build_audiocpp_server_cmd(bin, Some("cuda-12"), &base_model)
            .expect("should build audio.cpp command");
        assert!(cmd.starts_with(&format!("\"{bin}\"")));
        assert!(cmd.contains("--host 127.0.0.1"));
        assert!(cmd.contains("--port ${PORT}"));
        assert!(cmd.contains("--backend cuda"));
        assert!(cmd.contains("--model \"C:\\My Models\\Qwen3-TTS-12Hz-1.7B-CustomVoice\""));
        assert!(cmd.contains("--family \"qwen3_tts\""));
        assert!(cmd.contains("--model-id \"Qwen3-TTS-12Hz-1.7B-CustomVoice\""));
        assert!(cmd.contains("--task \"tts\""));
        assert!(cmd.contains("--voice-id \"Vivian\""));
        assert!(cmd.contains("--instruct \"Speak warmly and clearly\""));
        assert!(cmd.contains("--language \"English\""));
        assert!(cmd.contains("--threads 6"));

        let mut cpu_opt = base_model.clone();
        cpu_opt.audiocpp.as_mut().unwrap().compute_backend = Some("cpu-optimized".into());
        let cpu_cmd = build_audiocpp_server_cmd(bin, Some("cpu"), &cpu_opt).unwrap();
        assert!(cpu_cmd.contains("--backend cpu"));
        assert!(cpu_cmd.contains("--backend-impl optimized_v1"));

        let mut missing_family = base_model.clone();
        missing_family.detected_audio_family = None;
        assert!(build_audiocpp_server_cmd(bin, Some("cuda-12"), &missing_family).is_none());
    }

    #[test]
    fn by_task_splits_tts_and_stt_into_separate_groups() {
        let models = vec![
            ("qwen-chat".into(), "chat".into(), "auto".into()),
            ("whisper-turbo".into(), "stt".into(), "auto".into()),
            ("qwen3-tts".into(), "tts".into(), "auto".into()),
            ("bge-embed".into(), "embed".into(), "auto".into()),
        ];
        let groups = build_groups_map("byTask", &models);
        assert_eq!(groups.get("chat").unwrap().members, vec!["qwen-chat"]);
        assert_eq!(groups.get("stt").unwrap().members, vec!["whisper-turbo"]);
        assert_eq!(groups.get("tts").unwrap().members, vec!["qwen3-tts"]);
        assert!(groups.get("tts").unwrap().swap);
        assert!(groups.get("stt").unwrap().swap);
        assert!(!groups.get("embed").unwrap().swap);
    }

    #[test]
    fn detects_rustingstrata_nvrtc_from_tonic_cuda_backend() {
        let root =
            std::env::temp_dir().join(format!("tonic-strata-nvrtc-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let whisper_dir = root.join("whisper-cuda");
        let cuda128_dir = root.join("cuda-12.8");
        fs::create_dir_all(&whisper_dir).unwrap();
        fs::create_dir_all(&cuda128_dir).unwrap();
        let nvrtc_124 = whisper_dir.join("nvrtc64_120_0.dll");
        let nvrtc_128 = cuda128_dir.join("nvrtc64_120_0.dll");
        fs::write(&nvrtc_124, b"stub").unwrap();
        fs::write(&nvrtc_128, b"stub").unwrap();

        let probe_124 = |p: &Path| {
            if p == nvrtc_128 {
                Some((12, 8))
            } else {
                Some((12, 4))
            }
        };

        // On Ada (sm_89), NVRTC 12.4 is compatible
        let status = inspect_rustingstrata_nvrtc_in_dirs(
            true,
            true,
            true,
            Some((8, 9)),
            None,
            &[],
            &[],
            &[],
            &[("whisper.cpp".to_string(), whisper_dir.clone())],
            probe_124,
        );
        assert_eq!(status.nvrtc_path.as_deref(), Some(nvrtc_124.as_path()));
        assert_eq!(status.nvrtc_version, Some((12, 4)));
        assert_eq!(status.nvrtc_source.as_deref(), Some("whisper.cpp"));
        assert!(status.needs_env_override);
        assert!(!status.should_fallback_to_vulkan());
        assert!(status
            .to_variant_runtime_status()
            .message
            .contains("whisper.cpp"));

        // On Blackwell (sm_120), NVRTC 12.4 is rejected and falls back to Vulkan
        let blackwell_incompat = inspect_rustingstrata_nvrtc_in_dirs(
            true,
            true,
            true,
            Some((12, 0)),
            None,
            &[],
            &[],
            &[],
            &[("whisper.cpp".to_string(), whisper_dir.clone())],
            probe_124,
        );
        assert!(blackwell_incompat.nvrtc_path.is_none());
        assert!(blackwell_incompat.should_fallback_to_vulkan());
        assert_eq!(
            blackwell_incompat
                .incompatible_nvrtc
                .as_ref()
                .map(|i| i.version),
            Some((12, 4))
        );
        let msg = blackwell_incompat.to_variant_runtime_status().message;
        assert!(msg.contains("sm_120"));
        assert!(msg.contains("12.8+"));
        assert!(msg.contains("Vulkan"));

        // Bundled NVRTC 12.8 takes precedence over system PATH NVRTC 12.4 with env override
        let bundled_status = inspect_rustingstrata_nvrtc_in_dirs(
            true,
            true,
            true,
            Some((12, 0)),
            None,
            std::slice::from_ref(&cuda128_dir),
            std::slice::from_ref(&whisper_dir),
            &[],
            &[],
            probe_124,
        );
        assert_eq!(
            bundled_status.nvrtc_path.as_deref(),
            Some(nvrtc_128.as_path())
        );
        assert_eq!(
            bundled_status.nvrtc_source.as_deref(),
            Some("RustingStrata (bundled)")
        );
        assert!(bundled_status.needs_env_override);
        assert!(!bundled_status.should_fallback_to_vulkan());

        // On Blackwell (sm_120), skips incompatible 12.4 in PATH and picks 12.8 from CUDA Toolkit
        let blackwell_upgrade = inspect_rustingstrata_nvrtc_in_dirs(
            true,
            true,
            true,
            Some((12, 0)),
            None,
            &[],
            std::slice::from_ref(&whisper_dir),
            std::slice::from_ref(&cuda128_dir),
            &[],
            probe_124,
        );
        assert_eq!(
            blackwell_upgrade.nvrtc_path.as_deref(),
            Some(nvrtc_128.as_path())
        );
        assert_eq!(blackwell_upgrade.nvrtc_version, Some((12, 8)));
        assert!(blackwell_upgrade.needs_env_override);
        assert!(!blackwell_upgrade.should_fallback_to_vulkan());

        // When on system PATH and compatible, no env override is needed
        let sys_status = inspect_rustingstrata_nvrtc_in_dirs(
            true,
            true,
            false,
            Some((8, 9)),
            None,
            &[],
            std::slice::from_ref(&whisper_dir),
            &[],
            &[],
            probe_124,
        );
        assert!(!sys_status.needs_env_override);
        assert_eq!(
            sys_status.nvrtc_source.as_deref(),
            Some("system PATH / CUDA_PATH")
        );

        // When missing on NVIDIA, falls back cleanly to Vulkan
        let fallback = inspect_rustingstrata_nvrtc_in_dirs(
            true,
            true,
            true,
            Some((12, 0)),
            None,
            &[],
            &[],
            &[],
            &[],
            |_| None,
        );
        assert!(fallback.nvrtc_path.is_none());
        assert!(!fallback.needs_env_override);
        assert!(!fallback.should_fallback_to_vulkan());
        assert!(fallback
            .to_variant_runtime_status()
            .message
            .contains("Vulkan"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn builds_betelgeuse_server_cmd_for_qwen4_basinkv_glimmer_and_generic() {
        let dir = tempfile::tempdir().unwrap();
        let shard1 = dir
            .path()
            .join("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        let shard2 = dir
            .path()
            .join("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf");
        let draft = dir.path().join("Qwen4-35B-A3B-DFlash2-MXFP4.gguf");
        let glimmer_target = dir.path().join("Muse-Glimmer-1.5-30B-FQ4-G256.gguf");
        let glimmer_draft = dir.path().join("Muse-Glimmer-DFlash-mix.gguf");
        let glimmer_solo = dir.path().join("Muse-Glimmer-SoloSpec-F16.gguf");
        let mmproj = dir.path().join("mmproj-f16.gguf");
        for p in [
            &shard1,
            &shard2,
            &draft,
            &glimmer_target,
            &glimmer_draft,
            &glimmer_solo,
            &mmproj,
        ] {
            fs::write(p, b"stub").unwrap();
        }

        let bin = "C:\\Program Files\\Tonic\\backends\\betelgeuse\\cuda-12\\bel-server.exe";

        // 1. Qwen4 Auto on 12 GiB SM86 (12288 MiB) & 6 physical cores -> FAST profile, --fit off, auto moe-cache 2560
        let qwen4 = crate::models::LocalModel {
            id: "Qwen4-35B-A3B-UD-IQ4_XS".into(),
            name: "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002".into(),
            file_path: shard1.to_string_lossy().into_owned(),
            size_bytes: 20_000_000_000,
            backend_id: "betelgeuse".into(),
            task: "chat".into(),
            quantization: Some("IQ4_XS".into()),
            format: "GGUF".into(),
            source_dir: dir.path().to_string_lossy().into_owned(),
            favorite: false,
            variant_id: None,
            parallel_slots: None,
            ctx_size: None,
            gpu_layers: None,
            gpu_fit_mode: "auto".into(),
            kv_cache_preset: None,
            mmproj_path: None,
            rustingstrata: None,
            betelgeuse: None,
            audiocpp: None,
            detected_audio_family: None,
            detected_audio_task: None,
            detected_audio_variant: None,
            detected_mmproj_path: None,
            detected_mmproj_size_bytes: 0,
            available_mmproj_files: Vec::new(),
            detected_draft_path: Some(draft.to_string_lossy().into_owned()),
            detected_draft_kind: Some("dflash2".into()),
            available_draft_files: Vec::new(),
            gguf_meta: None,
            extra_args: String::new(),
            ttl_secs: None,
            custom_cmd: None,
            concurrency: "auto".into(),
            preload_on_start: false,
            has_installed_backend: true,
            routable: true,
            backend_note: None,
        };

        let fast_cmd = build_betelgeuse_server_cmd_with_hw(bin, &qwen4, Some(12288), 6);
        assert!(fast_cmd.starts_with(&format!("\"{}\" --host 127.0.0.1 --port ${{PORT}}", bin)));
        assert!(fast_cmd.contains("--no-webui"));
        assert!(fast_cmd.contains("--fit off"));
        assert!(!fast_cmd.contains("--fit on"));
        assert!(fast_cmd.contains("-t 5"));
        assert!(fast_cmd.contains("--moe-cache-mib 2560"));
        assert!(fast_cmd.contains("--n-cpu-moe 25"));
        assert!(fast_cmd.contains("--load-mode none --lazy-mode on --cache-ram 0 --no-warmup"));
        assert!(fast_cmd.contains(&format!("--ple \"{}\"", shard2.to_string_lossy())));
        assert!(fast_cmd.contains(&format!(
            "--spec-type draft-dflash2 -md \"{}\"",
            draft.to_string_lossy()
        )));

        // 2. Qwen4 Auto with >32K context automatically switches to BasinKV (NVFP4 + host KV + LONG prefill)
        let mut basinkv = qwen4.clone();
        basinkv.ctx_size = Some(65536);
        basinkv.betelgeuse = Some(crate::state::BetelgeuseOptions {
            enable_dashboard: Some(true),
            ..Default::default()
        });
        let basin_cmd = build_betelgeuse_server_cmd_with_hw(bin, &basinkv, Some(12288), 6);
        assert!(!basin_cmd.contains("--no-webui"));
        assert!(basin_cmd.contains("-c 65536"));
        assert!(basin_cmd.contains("-ctk nvfp4 -ctv nvfp4 --kv-host-mib 256"));
        assert!(basin_cmd.contains("--prefill-min-tokens 32768"));
        assert!(basin_cmd.contains("--fit off"));

        // 3. Muse-Glimmer Auto -> agent mode with DFlash draft, no --fit on or -ctk clobbering
        let mut glimmer = qwen4.clone();
        glimmer.name = "Muse-Glimmer-1.5-30B-FQ4-G256".into();
        glimmer.file_path = glimmer_target.to_string_lossy().into_owned();
        glimmer.detected_draft_path = Some(glimmer_draft.to_string_lossy().into_owned());
        glimmer.detected_draft_kind = Some("dflash2".into());
        glimmer.detected_mmproj_path = Some(mmproj.to_string_lossy().into_owned());
        let glimmer_cmd = build_betelgeuse_server_cmd_with_hw(bin, &glimmer, Some(12288), 6);
        assert!(glimmer_cmd.contains("--glimmer-mode agent"));
        assert!(glimmer_cmd.contains(&format!(
            "--glimmer-draft \"{}\"",
            glimmer_draft.to_string_lossy()
        )));
        assert!(glimmer_cmd.contains(&format!("--mmproj \"{}\"", mmproj.to_string_lossy())));
        assert!(!glimmer_cmd.contains("--fit"));
        assert!(!glimmer_cmd.contains("-ctk"));

        // Solo mode uses --glimmer-solo and skips --mmproj per upstream constraint
        let mut solo = glimmer.clone();
        solo.detected_draft_path = Some(glimmer_solo.to_string_lossy().into_owned());
        solo.detected_draft_kind = Some("solospec".into());
        let solo_cmd = build_betelgeuse_server_cmd_with_hw(bin, &solo, Some(12288), 6);
        assert!(solo_cmd.contains("--glimmer-mode solo"));
        assert!(solo_cmd.contains(&format!(
            "--glimmer-solo \"{}\"",
            glimmer_solo.to_string_lossy()
        )));
        assert!(!solo_cmd.contains("--mmproj"));

        // 4. Generic GGUF with extra_args overrides does not duplicate flags
        let mut generic = qwen4.clone();
        generic.name = "Llama-3.3-8B-Q4_K_M".into();
        generic.file_path = "C:\\My Models\\Llama 3.3\\Llama-3.3-8B-Q4_K_M.gguf".into();
        generic.ctx_size = Some(8192);
        generic.extra_args = "-t 4 -c 16384".into();
        let gen_cmd = build_betelgeuse_server_cmd_with_hw(bin, &generic, Some(12288), 8);
        assert!(!gen_cmd.contains("--n-cpu-moe"));
        assert!(!gen_cmd.contains("-t 7"));
        assert!(!gen_cmd.contains("-c 8192"));
        assert!(gen_cmd.contains("-t 4 -c 16384"));
    }
}
