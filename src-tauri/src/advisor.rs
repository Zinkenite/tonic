use crate::{backends, models, state::AppState};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::OnceLock,
    time::{Duration, UNIX_EPOCH},
};
use tauri::Emitter;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    process::Command,
    sync::{watch, Semaphore},
};

static SLOT: Semaphore = Semaphore::const_new(1);
static CANCEL_TX: OnceLock<watch::Sender<u64>> = OnceLock::new();

fn cancel_tx() -> &'static watch::Sender<u64> {
    CANCEL_TX.get_or_init(|| watch::channel(0).0)
}

pub fn cancel_active_trial() {
    cancel_tx().send_modify(|gen| *gen = gen.wrapping_add(1));
}

#[tauri::command]
pub fn advisor_cancel_trial() {
    cancel_active_trial();
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Trial {
    id: String,
    #[serde(default)]
    backend: Option<String>,
    variant: String,
    ctx: u32,
    cache: String,
    benchmark: bool,
    threads: Option<u32>,
    flash: Option<bool>,
    no_map: Option<bool>,
    cpu_experts: Option<u32>,
    gpu_layers: Option<u32>,
    depth: Option<u32>,
    prompt_tokens: Option<u32>,
    gen_tokens: Option<u32>,
    reps: Option<u32>,
    #[serde(default)]
    gpu_backend: Option<String>,
    #[serde(default)]
    kv_host: Option<bool>,
    #[serde(default)]
    vram_margin_mb: Option<u32>,
    #[serde(default)]
    mtp_drafts: Option<u8>,
    #[serde(default)]
    ple_rows: Option<String>,
    #[serde(default)]
    arena: Option<bool>,
}

fn build_trial_args(path: &str, trial: &Trial) -> Vec<String> {
    let fa_value = if trial.cache != "f16" || trial.flash == Some(true) {
        "on"
    } else if trial.flash == Some(false) {
        "off"
    } else {
        "auto"
    };

    let mut args = vec![
        "-m".to_string(),
        path.to_string(),
        "-ctk".to_string(),
        trial.cache.clone(),
        "-ctv".to_string(),
        trial.cache.clone(),
        "-fa".to_string(),
        fa_value.to_string(),
    ];

    if trial.benchmark {
        let prompt_tokens = trial.prompt_tokens.unwrap_or(128);
        let gen_tokens = trial.gen_tokens.unwrap_or(64);
        let reps = trial.reps.unwrap_or(3);
        args.extend([
            "--no-warmup".to_string(),
            "-p".to_string(),
            prompt_tokens.to_string(),
            "-n".to_string(),
            gen_tokens.to_string(),
            "-r".to_string(),
            reps.to_string(),
            "-o".to_string(),
            "json".to_string(),
        ]);
        if let Some(depth) = trial.depth.filter(|&d| d > 0) {
            args.push("-d".to_string());
            args.push(depth.to_string());
        }
        if let Some(ngl) = trial.gpu_layers {
            args.push("-ngl".to_string());
            args.push(ngl.to_string());
        } else {
            args.push("-fitt".to_string());
            args.push("1024".to_string());
        }
        if trial.no_map == Some(true) {
            args.push("--load-mode".to_string());
            args.push("none".to_string());
        }
        if let Some(n) = trial.cpu_experts {
            args.push("--n-cpu-moe".to_string());
            args.push(n.to_string());
        }
        if let Some(t) = trial.threads {
            args.push("-t".to_string());
            args.push(t.to_string());
        }
    } else {
        args.push("-c".to_string());
        args.push(trial.ctx.to_string());
    }

    args
}

fn map_rustingstrata_kv(cache: &str) -> Option<&str> {
    match cache {
        "" | "f16" => Some("f16"),
        "q8_0" | "q8" => Some("q8"),
        "q5" => Some("q5"),
        "q4_0" | "q4" => Some("q4"),
        "q2" => Some("q2"),
        "turbo4" | "turbo4-3" | "turbo3" | "turbo4-2" | "turbo3-2" | "turbo2" => Some(cache),
        _ => None,
    }
}

fn build_rustingstrata_trial_args(
    path: &str,
    trial: &Trial,
    json_out: &Path,
    fallback_gpu_backend: Option<&str>,
) -> Vec<String> {
    let pp = trial
        .prompt_tokens
        .or_else(|| trial.depth.filter(|&d| d >= 128))
        .unwrap_or(512);
    let tg = trial.gen_tokens.unwrap_or(64);
    let reps = trial.reps.unwrap_or(3);
    let kv = map_rustingstrata_kv(trial.cache.as_str()).unwrap_or("f16");
    let mut args = vec![
        "bench".to_string(),
        "--model".to_string(),
        path.to_string(),
        "--pp".to_string(),
        pp.to_string(),
        "--tg".to_string(),
        tg.to_string(),
        "--reps".to_string(),
        reps.to_string(),
        "--ctx".to_string(),
        trial.ctx.to_string(),
        "--kv".to_string(),
        kv.to_string(),
        "--json-out".to_string(),
        json_out.to_string_lossy().into_owned(),
    ];
    let is_cpu = trial.gpu_layers == Some(0);
    if is_cpu {
        args.push("--fast-cpu".to_string());
    } else {
        args.push("--gpu".to_string());
        if let Some(gpu_backend) = trial.gpu_backend.as_deref().or(fallback_gpu_backend) {
            if matches!(gpu_backend, "cuda" | "vulkan" | "hip") {
                args.push("--backend".to_string());
                args.push(gpu_backend.to_string());
            }
        }
        if trial.kv_host == Some(true) {
            args.push("--kv-host".to_string());
            args.push("all".to_string());
        }
    }
    if let Some(margin) = trial.vram_margin_mb {
        args.push("--vram-margin".to_string());
        args.push(margin.to_string());
    }
    if let Some(drafts) = trial.mtp_drafts {
        args.push("--mtp".to_string());
        args.push(drafts.to_string());
    }
    if let Some(ple_rows) = trial.ple_rows.as_deref() {
        if matches!(ple_rows, "auto" | "ram" | "disk") {
            args.push("--ple-rows".to_string());
            args.push(ple_rows.to_string());
        }
    }
    if trial.arena == Some(true) {
        args.push("--arena".to_string());
    }
    args
}

/// Convert RustingStrata's `strata.bench.v1` JSON output into the same array shape
/// (`[{n_prompt, n_gen, avg_ts, ...}, ...]`) produced by `llama-bench -o json`.
fn normalize_rustingstrata_bench_json(raw: &str) -> Result<String, String> {
    let v: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("Invalid benchmark JSON: {e}"))?;
    if v.get("schema").and_then(|s| s.as_str()) != Some("strata.bench.v1") {
        return Err("Unexpected RustingStrata benchmark schema".into());
    }
    let row = v
        .get("results")
        .and_then(|r| r.as_array())
        .and_then(|arr| arr.first())
        .ok_or("Missing benchmark results")?;
    let pp = row.get("pp").and_then(|n| n.as_u64()).unwrap_or(512);
    let tg = v.get("tg").and_then(|n| n.as_u64()).unwrap_or(64);
    let prefill_obj = row.get("prefill_tok_s");
    let decode_obj = row.get("decode_tok_s");
    let stat = |obj: Option<&serde_json::Value>, key: &str| {
        obj.and_then(|s| s.get(key))
            .and_then(|n| n.as_f64())
            .filter(|n| n.is_finite() && *n >= 0.0)
    };
    let prefill = stat(prefill_obj, "mean")
        .filter(|n| *n > 0.0)
        .ok_or("Missing prefill throughput")?;
    let decode = stat(decode_obj, "mean")
        .filter(|n| *n > 0.0)
        .ok_or("Missing decode throughput")?;

    let mut pp_row = serde_json::json!({
        "n_prompt": pp,
        "n_gen": 0,
        "avg_ts": prefill,
    });
    if let Some(min) = stat(prefill_obj, "min") {
        pp_row["min_ts"] = serde_json::json!(min);
    }
    if let Some(max) = stat(prefill_obj, "max") {
        pp_row["max_ts"] = serde_json::json!(max);
    }
    if let Some(sd) = stat(prefill_obj, "stddev") {
        pp_row["stddev_ts"] = serde_json::json!(sd);
    }

    let mut tg_row = serde_json::json!({
        "n_prompt": 0,
        "n_gen": tg,
        "avg_ts": decode,
    });
    if let Some(min) = stat(decode_obj, "min") {
        tg_row["min_ts"] = serde_json::json!(min);
    }
    if let Some(max) = stat(decode_obj, "max") {
        tg_row["max_ts"] = serde_json::json!(max);
    }
    if let Some(sd) = stat(decode_obj, "stddev") {
        tg_row["stddev_ts"] = serde_json::json!(sd);
    }

    let normalized = serde_json::json!([pp_row, tg_row]);
    Ok(normalized.to_string())
}

#[tauri::command]
pub async fn advisor_trial(
    state: tauri::State<'_, AppState>,
    trial: Trial,
) -> Result<String, String> {
    let _permit = SLOT
        .try_acquire()
        .map_err(|_| "Another hardware test is running")?;
    let mut cancel_rx = cancel_tx().subscribe();
    let cancel_gen = *cancel_rx.borrow();
    let backend = trial.backend.as_deref().unwrap_or("llama.cpp");
    let valid_cache = if backend == "rustingstrata" {
        map_rustingstrata_kv(trial.cache.as_str()).is_some()
    } else {
        matches!(trial.cache.as_str(), "f16" | "q8_0" | "q4_0")
    };
    if !matches!(backend, "llama.cpp" | "rustingstrata")
        || !(128..=1048576).contains(&trial.ctx)
        || !valid_cache
        || trial.cpu_experts.is_some_and(|n| n > 1024)
        || trial.threads.is_some_and(|t| !(1..=512).contains(&t))
        || trial.gpu_layers.is_some_and(|n| n > 1024)
        || trial.depth.is_some_and(|d| d > 65536)
        || trial
            .prompt_tokens
            .is_some_and(|p| !(16..=32768).contains(&p))
        || trial.gen_tokens.is_some_and(|g| !(8..=4096).contains(&g))
        || trial.reps.is_some_and(|r| !(1..=10).contains(&r))
        || trial
            .gpu_backend
            .as_deref()
            .is_some_and(|b| !matches!(b, "cuda" | "vulkan" | "hip"))
        || trial.mtp_drafts.is_some_and(|d| d > 8)
        || trial
            .ple_rows
            .as_deref()
            .is_some_and(|p| !matches!(p, "auto" | "ram" | "disk"))
    {
        return Err("Invalid test settings".into());
    }
    let is_rustingstrata = backend == "rustingstrata";
    if is_rustingstrata && !trial.benchmark {
        return Err("Fit probe is only supported for llama.cpp".into());
    }
    let state = state.inner().clone();
    let trial_id = trial.id.clone();
    let trial_variant = trial.variant.clone();
    let is_benchmark = trial.benchmark;
    let is_cpu_trial = trial.gpu_layers == Some(0);
    let needs_cuda_env =
        !is_cpu_trial && !matches!(trial.gpu_backend.as_deref(), Some("vulkan" | "hip"));
    let trial_gpu_backend = trial.gpu_backend.clone();
    let (tool, path, extra_env, fallback_gpu_backend) = tokio::task::spawn_blocking(move || {
        let m = models::scan_local_models(&state)
            .into_iter()
            .find(|m| m.id == trial_id && m.format == "GGUF")
            .ok_or("Model unavailable")?;
        if is_rustingstrata {
            let (bin, variant) = backends::find_installed_backend_binary_and_variant(
                &state,
                "rustingstrata",
                Some(&trial_variant),
            )
            .ok_or("Install RustingStrata first")?;
            if variant.is_none() {
                return Err("A managed RustingStrata installation is required");
            }
            let (env, fallback) = if needs_cuda_env {
                let rt = crate::llama_swap::inspect_rustingstrata_runtime(&state);
                let fallback = if trial_gpu_backend.is_none() && rt.should_fallback_to_vulkan() {
                    Some("vulkan")
                } else {
                    None
                };
                (
                    crate::llama_swap::build_rustingstrata_env_from_status(&rt),
                    fallback,
                )
            } else {
                (Vec::new(), None)
            };
            Ok((std::path::PathBuf::from(bin), m.file_path, env, fallback))
        } else {
            let (server, variant) = backends::find_installed_backend_binary_and_variant(
                &state,
                "llama.cpp",
                Some(&trial_variant),
            )
            .ok_or("Install llama.cpp first")?;
            if variant.is_none() {
                return Err("A managed llama.cpp installation is required");
            }
            let tool = Path::new(&server).with_file_name(if is_benchmark {
                "llama-bench.exe"
            } else {
                "llama-fit-params.exe"
            });
            if !tool.is_file() {
                return Err("This build does not include the requested utility");
            }
            Ok((tool, m.file_path, Vec::new(), None))
        }
    })
    .await
    .map_err(|e| e.to_string())??;

    if *cancel_rx.borrow() != cancel_gen {
        return Err("Hardware test cancelled".into());
    }

    let json_out_path = if is_rustingstrata {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Some(std::env::temp_dir().join(format!(
            "tonic-strata-bench-{}-{nanos}.json",
            std::process::id()
        )))
    } else {
        None
    };

    let mut cmd = Command::new(tool);
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    if let Some(ref json_out) = json_out_path {
        cmd.args(build_rustingstrata_trial_args(
            &path,
            &trial,
            json_out,
            fallback_gpu_backend,
        ));
        for entry in &extra_env {
            if let Some((k, v)) = entry.split_once('=') {
                cmd.env(k, v);
            }
        }
    } else {
        cmd.args(build_trial_args(&path, &trial));
    }

    let mut child = cmd
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut stdout = child.stdout.take().ok_or("No output")?.take(512 * 1024);
    let mut stderr = child
        .stderr
        .take()
        .ok_or("No diagnostics")?
        .take(512 * 1024);
    let mut out = Vec::new();
    let mut err = Vec::new();
    let timeout = Duration::from_secs(if is_rustingstrata {
        600
    } else if trial.benchmark {
        240
    } else {
        45
    });
    let status = tokio::select! {
        biased;
        _ = async {
            let _ = cancel_rx.wait_for(|&gen| gen != cancel_gen).await;
        } => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            if let Some(ref p) = json_out_path {
                let _ = std::fs::remove_file(p);
            }
            return Err("Hardware test cancelled".into());
        }
        res = tokio::time::timeout(timeout, async {
            tokio::try_join!(
                child.wait(),
                stdout.read_to_end(&mut out),
                stderr.read_to_end(&mut err)
            )
        }) => {
            let (status, _, _) = res
                .map_err(|_| {
                    if let Some(ref p) = json_out_path {
                        let _ = std::fs::remove_file(p);
                    }
                    "Hardware test timed out"
                })?
                .map_err(|e| e.to_string())?;
            status
        }
    };
    if !status.success() {
        if let Some(ref p) = json_out_path {
            let _ = std::fs::remove_file(p);
        }
        return Err(String::from_utf8_lossy(&err)
            .lines()
            .last()
            .unwrap_or("Utility failed")
            .chars()
            .take(240)
            .collect());
    }
    if let Some(ref p) = json_out_path {
        let raw = std::fs::read_to_string(p).map_err(|e| format!("Missing benchmark JSON: {e}"));
        let _ = std::fs::remove_file(p);
        return normalize_rustingstrata_bench_json(&raw?);
    }
    String::from_utf8(out).map_err(|_| "Unexpected utility output".into())
}

#[derive(serde::Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RustingStrataCalibrationInfo {
    pub exists: bool,
    pub path: String,
    pub backend: String,
    pub schema: Option<u64>,
    pub arch: Option<String>,
    pub gpu: Option<String>,
    pub ctx: Option<u64>,
    pub bytes: Option<u64>,
    pub stale_size: bool,
    pub chunk: Option<u64>,
    pub mtp: Option<u64>,
    pub short_threshold: Option<u64>,
    pub threads: Option<u64>,
    pub avx_vnni: Option<u64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub score: Option<f64>,
    pub samples_used: Option<u64>,
    pub stop_reason: Option<String>,
    pub elapsed_ms: Option<u64>,
    pub modified_at: Option<u64>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RustingStrataCalibrateRequest {
    pub model_id: String,
    pub variant: String,
    #[serde(default)]
    pub ctx: Option<u32>,
    #[serde(default)]
    pub kv: Option<String>,
    #[serde(default)]
    pub gpu_backend: Option<String>,
    #[serde(default)]
    pub vram_margin_mb: Option<u32>,
    #[serde(default)]
    pub ple_rows: Option<String>,
    #[serde(default)]
    pub arena: Option<bool>,
    #[serde(default)]
    pub samples: Option<u32>,
    #[serde(default)]
    pub minutes: Option<u32>,
    #[serde(default)]
    pub tasks: Option<Vec<String>>,
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct RustingStrataCalibrationProgressEvent {
    model_id: String,
    line: String,
}

fn rustingstrata_cache_dir() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    env("XDG_CACHE_HOME")
        .or_else(|| env("LOCALAPPDATA"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env("HOME").unwrap_or_default()).join(".cache"))
        .join("rusting_strata")
}

fn rustingstrata_calibration_path_in(
    cache_dir: &Path,
    model_path: &Path,
    backend: &str,
) -> PathBuf {
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let suffix = if backend == "cuda" {
        String::new()
    } else {
        format!("-{backend}")
    };
    cache_dir.join(format!("strata-{stem}{suffix}.json"))
}

fn read_rustingstrata_calibration_file(
    cache_dir: &Path,
    model_path: &Path,
    backend: &str,
) -> RustingStrataCalibrationInfo {
    let cal_path = rustingstrata_calibration_path_in(cache_dir, model_path, backend);
    let path_str = cal_path.to_string_lossy().into_owned();
    let empty = RustingStrataCalibrationInfo {
        exists: false,
        path: path_str.clone(),
        backend: backend.to_string(),
        schema: None,
        arch: None,
        gpu: None,
        ctx: None,
        bytes: None,
        stale_size: false,
        chunk: None,
        mtp: None,
        short_threshold: None,
        threads: None,
        avx_vnni: None,
        prefill_tok_s: None,
        decode_tok_s: None,
        score: None,
        samples_used: None,
        stop_reason: None,
        elapsed_ms: None,
        modified_at: None,
    };

    let Ok(raw) = std::fs::read_to_string(&cal_path) else {
        return empty;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return empty;
    };
    let modified_at = std::fs::metadata(&cal_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64);
    let recorded_bytes = v.get("bytes").and_then(|x| x.as_u64());
    let actual_bytes = std::fs::metadata(model_path).ok().map(|m| m.len());
    let stale_size = match (recorded_bytes, actual_bytes) {
        (Some(rec), Some(act)) => rec != act,
        _ => false,
    };
    let best = v.get("best");
    let measured = v.get("measured");
    let search = v.get("search");
    let u64_field = |k: &str| {
        v.get(k)
            .and_then(|x| x.as_u64())
            .or_else(|| best.and_then(|b| b.get(k)).and_then(|x| x.as_u64()))
    };

    RustingStrataCalibrationInfo {
        exists: true,
        path: path_str,
        backend: v
            .get("backend")
            .and_then(|x| x.as_str())
            .unwrap_or(backend)
            .to_string(),
        schema: v.get("schema").and_then(|x| x.as_u64()),
        arch: v.get("arch").and_then(|x| x.as_str()).map(String::from),
        gpu: v.get("gpu").and_then(|x| x.as_str()).map(String::from),
        ctx: v.get("ctx").and_then(|x| x.as_u64()),
        bytes: recorded_bytes,
        stale_size,
        chunk: u64_field("chunk"),
        mtp: u64_field("mtp"),
        short_threshold: u64_field("short"),
        threads: u64_field("threads"),
        avx_vnni: u64_field("avx_vnni"),
        prefill_tok_s: measured
            .and_then(|m| m.get("prefill_tok_s"))
            .and_then(|x| x.as_f64()),
        decode_tok_s: measured
            .and_then(|m| m.get("decode_tok_s"))
            .and_then(|x| x.as_f64()),
        score: search.and_then(|s| s.get("score")).and_then(|x| x.as_f64()),
        samples_used: search
            .and_then(|s| s.get("samples_used"))
            .and_then(|x| x.as_u64()),
        stop_reason: search
            .and_then(|s| s.get("stop_reason"))
            .and_then(|x| x.as_str())
            .map(String::from),
        elapsed_ms: search
            .and_then(|s| s.get("elapsed_ms"))
            .and_then(|x| x.as_u64()),
        modified_at,
    }
}

fn resolve_rustingstrata_effective_backend(
    state: &AppState,
    explicit_gpu_backend: Option<&str>,
) -> String {
    if let Some(b) = explicit_gpu_backend {
        if matches!(b, "cuda" | "vulkan" | "hip") {
            return b.to_string();
        }
    }
    let rt = crate::llama_swap::inspect_rustingstrata_runtime(state);
    if rt.should_fallback_to_vulkan() {
        "vulkan".to_string()
    } else {
        "cuda".to_string()
    }
}

fn build_rustingstrata_calibrate_args(
    model_path: &str,
    req: &RustingStrataCalibrateRequest,
    fallback_gpu_backend: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "calibrate".to_string(),
        "--model".to_string(),
        model_path.to_string(),
    ];
    if let Some(gpu_backend) = req.gpu_backend.as_deref().or(fallback_gpu_backend) {
        if matches!(gpu_backend, "cuda" | "vulkan" | "hip") {
            args.push("--backend".to_string());
            args.push(gpu_backend.to_string());
        }
    }
    if let Some(ctx) = req.ctx.filter(|&c| (128..=1_048_576).contains(&c)) {
        args.push("--ctx".to_string());
        args.push(ctx.to_string());
    }
    if let Some(kv) = req.kv.as_deref().and_then(map_rustingstrata_kv) {
        if kv != "f16" {
            args.push("--kv".to_string());
            args.push(kv.to_string());
        }
    }
    if let Some(margin) = req.vram_margin_mb {
        args.push("--vram-margin".to_string());
        args.push(margin.to_string());
    }
    if let Some(ple) = req.ple_rows.as_deref() {
        if matches!(ple, "auto" | "ram" | "disk") {
            args.push("--ple-rows".to_string());
            args.push(ple.to_string());
        }
    }
    if req.arena == Some(true) {
        args.push("--arena".to_string());
    }
    if let Some(samples) = req.samples.filter(|&s| (1..=64).contains(&s)) {
        args.push("--samples".to_string());
        args.push(samples.to_string());
    }
    if let Some(minutes) = req.minutes.filter(|&m| m <= 120) {
        args.push("--minutes".to_string());
        args.push(minutes.to_string());
    }
    if let Some(tasks) = req.tasks.as_ref() {
        for task in tasks {
            if matches!(task.as_str(), "prose" | "coding") {
                args.push("--task".to_string());
                args.push(task.clone());
            }
        }
    }
    args
}

fn strip_ansi_codes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for nc in chars.by_ref() {
                    if ('@'..='~').contains(&nc) {
                        break;
                    }
                }
            }
            continue;
        }
        if !c.is_control() || c == ' ' || c == '\t' {
            out.push(c);
        }
    }
    out.trim().to_string()
}

#[tauri::command]
pub async fn rustingstrata_get_calibration(
    state: tauri::State<'_, AppState>,
    model_id: String,
    gpu_backend: Option<String>,
) -> Result<RustingStrataCalibrationInfo, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let m = models::scan_local_models(&state)
            .into_iter()
            .find(|m| m.id == model_id && m.format == "GGUF")
            .ok_or("Model unavailable")?;
        let effective_backend =
            resolve_rustingstrata_effective_backend(&state, gpu_backend.as_deref());
        let cache_dir = rustingstrata_cache_dir();
        Ok(read_rustingstrata_calibration_file(
            &cache_dir,
            Path::new(&m.file_path),
            &effective_backend,
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn rustingstrata_delete_calibration(
    state: tauri::State<'_, AppState>,
    model_id: String,
    gpu_backend: Option<String>,
) -> Result<RustingStrataCalibrationInfo, String> {
    let state = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let m = models::scan_local_models(&state)
            .into_iter()
            .find(|m| m.id == model_id && m.format == "GGUF")
            .ok_or("Model unavailable")?;
        let effective_backend =
            resolve_rustingstrata_effective_backend(&state, gpu_backend.as_deref());
        let cache_dir = rustingstrata_cache_dir();
        let cal_path = rustingstrata_calibration_path_in(
            &cache_dir,
            Path::new(&m.file_path),
            &effective_backend,
        );
        if cal_path.is_file() {
            std::fs::remove_file(&cal_path)
                .map_err(|e| format!("Failed to remove calibration file: {e}"))?;
        }
        Ok(read_rustingstrata_calibration_file(
            &cache_dir,
            Path::new(&m.file_path),
            &effective_backend,
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn rustingstrata_calibrate(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    request: RustingStrataCalibrateRequest,
) -> Result<RustingStrataCalibrationInfo, String> {
    let _permit = SLOT
        .try_acquire()
        .map_err(|_| "Another hardware test or calibration is running")?;
    let mut cancel_rx = cancel_tx().subscribe();
    let cancel_gen = *cancel_rx.borrow();

    if request.ctx.is_some_and(|c| !(128..=1_048_576).contains(&c))
        || request
            .kv
            .as_deref()
            .is_some_and(|k| map_rustingstrata_kv(k).is_none())
        || request
            .gpu_backend
            .as_deref()
            .is_some_and(|b| !matches!(b, "cuda" | "vulkan" | "hip"))
        || request
            .ple_rows
            .as_deref()
            .is_some_and(|p| !matches!(p, "auto" | "ram" | "disk"))
        || request.samples.is_some_and(|s| !(1..=64).contains(&s))
        || request.minutes.is_some_and(|m| m > 120)
        || request
            .tasks
            .as_ref()
            .is_some_and(|ts| ts.iter().any(|t| !matches!(t.as_str(), "prose" | "coding")))
    {
        return Err("Invalid calibration settings".into());
    }

    let state = state.inner().clone();
    let model_id = request.model_id.clone();
    let variant = request.variant.clone();
    let explicit_gpu_backend = request.gpu_backend.clone();
    let needs_cuda_env = !matches!(explicit_gpu_backend.as_deref(), Some("vulkan" | "hip"));

    let (tool, model_path, extra_env, fallback_gpu_backend, effective_backend) =
        tokio::task::spawn_blocking(move || {
            let m = models::scan_local_models(&state)
                .into_iter()
                .find(|m| m.id == model_id && m.format == "GGUF")
                .ok_or("Model unavailable")?;
            let (bin, resolved_variant) = backends::find_installed_backend_binary_and_variant(
                &state,
                "rustingstrata",
                Some(&variant),
            )
            .ok_or("Install RustingStrata first")?;
            if resolved_variant.is_none() {
                return Err("A managed RustingStrata installation is required");
            }
            let (env, fallback) = if needs_cuda_env {
                let rt = crate::llama_swap::inspect_rustingstrata_runtime(&state);
                let fallback = if explicit_gpu_backend.is_none() && rt.should_fallback_to_vulkan() {
                    Some("vulkan")
                } else {
                    None
                };
                (
                    crate::llama_swap::build_rustingstrata_env_from_status(&rt),
                    fallback,
                )
            } else {
                (Vec::new(), None)
            };
            let effective = explicit_gpu_backend
                .as_deref()
                .or(fallback)
                .unwrap_or("cuda")
                .to_string();
            Ok((PathBuf::from(bin), m.file_path, env, fallback, effective))
        })
        .await
        .map_err(|e| e.to_string())??;

    if *cancel_rx.borrow() != cancel_gen {
        return Err("Calibration cancelled".into());
    }

    let mut cmd = Command::new(tool);
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    cmd.args(build_rustingstrata_calibrate_args(
        &model_path,
        &request,
        fallback_gpu_backend,
    ));
    for entry in &extra_env {
        if let Some((k, v)) = entry.split_once('=') {
            cmd.env(k, v);
        }
    }

    let mut child = cmd
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;

    let stdout = child.stdout.take().ok_or("No output")?;
    let stderr = child.stderr.take().ok_or("No diagnostics")?;

    let emit_model_id = request.model_id.clone();
    let app_out = app.clone();
    let stdout_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stdout).lines();
        let mut last_line = String::new();
        while let Ok(Some(raw)) = reader.next_line().await {
            let clean = strip_ansi_codes(&raw);
            if !clean.is_empty() {
                last_line = clean.clone();
                let _ = app_out.emit(
                    "rustingstrata-calibrate-progress",
                    RustingStrataCalibrationProgressEvent {
                        model_id: emit_model_id.clone(),
                        line: clean,
                    },
                );
            }
        }
        last_line
    });

    let emit_model_id_err = request.model_id.clone();
    let app_err = app.clone();
    let stderr_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        let mut last_line = String::new();
        while let Ok(Some(raw)) = reader.next_line().await {
            let clean = strip_ansi_codes(&raw);
            if !clean.is_empty() {
                last_line = clean.clone();
                let _ = app_err.emit(
                    "rustingstrata-calibrate-progress",
                    RustingStrataCalibrationProgressEvent {
                        model_id: emit_model_id_err.clone(),
                        line: clean,
                    },
                );
            }
        }
        last_line
    });

    let timeout_secs = request
        .minutes
        .map(|m| {
            if m == 0 {
                7200u64
            } else {
                u64::from(m) * 60 + 300
            }
        })
        .unwrap_or(2100)
        .max(900);

    let status = tokio::select! {
        biased;
        _ = async {
            let _ = cancel_rx.wait_for(|&gen| gen != cancel_gen).await;
        } => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            stdout_task.abort();
            stderr_task.abort();
            return Err("Calibration cancelled".into());
        }
        res = tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait()) => {
            res.map_err(|_| "Calibration timed out")?
                .map_err(|e| e.to_string())?
        }
    };

    let last_out = stdout_task.await.unwrap_or_default();
    let last_err = stderr_task.await.unwrap_or_default();

    if !status.success() {
        let msg = if !last_err.is_empty() {
            last_err
        } else if !last_out.is_empty() {
            last_out
        } else {
            "Calibration failed".to_string()
        };
        return Err(msg.chars().take(240).collect());
    }

    let cache_dir = rustingstrata_cache_dir();
    Ok(read_rustingstrata_calibration_file(
        &cache_dir,
        Path::new(&model_path),
        &effective_backend,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_trial() -> Trial {
        Trial {
            id: "test-model".to_string(),
            backend: None,
            variant: "cuda-12.4".to_string(),
            ctx: 8192,
            cache: "f16".to_string(),
            benchmark: true,
            threads: None,
            flash: None,
            no_map: None,
            cpu_experts: None,
            gpu_layers: None,
            depth: None,
            prompt_tokens: None,
            gen_tokens: None,
            reps: None,
            gpu_backend: None,
            kv_host: None,
            vram_margin_mb: None,
            mtp_drafts: None,
            ple_rows: None,
            arena: None,
        }
    }

    #[test]
    fn builds_and_normalizes_rustingstrata_bench_trial() {
        let mut trial = base_trial();
        trial.backend = Some("rustingstrata".into());
        trial.variant = "win-x64".into();
        trial.cache = "q2".into();
        trial.depth = Some(2048);
        trial.gen_tokens = Some(128);
        trial.reps = Some(5);
        trial.gpu_backend = Some("vulkan".into());
        trial.kv_host = Some(true);
        trial.vram_margin_mb = Some(768);
        trial.mtp_drafts = Some(2);
        trial.ple_rows = Some("ram".into());
        trial.arena = Some(true);

        let args =
            build_rustingstrata_trial_args("model.gguf", &trial, Path::new("out.json"), None);
        assert_eq!(args[0], "bench");
        assert!(args.windows(2).any(|w| w == ["--model", "model.gguf"]));
        assert!(args.windows(2).any(|w| w == ["--pp", "2048"]));
        assert!(args.windows(2).any(|w| w == ["--tg", "128"]));
        assert!(args.windows(2).any(|w| w == ["--reps", "5"]));
        assert!(args.windows(2).any(|w| w == ["--kv", "q2"]));
        assert!(args.windows(2).any(|w| w == ["--json-out", "out.json"]));
        assert!(args.iter().any(|a| a == "--gpu"));
        assert!(args.windows(2).any(|w| w == ["--backend", "vulkan"]));
        assert!(args.windows(2).any(|w| w == ["--kv-host", "all"]));
        assert!(args.windows(2).any(|w| w == ["--vram-margin", "768"]));
        assert!(args.windows(2).any(|w| w == ["--mtp", "2"]));
        assert!(args.windows(2).any(|w| w == ["--ple-rows", "ram"]));
        assert!(args.iter().any(|a| a == "--arena"));

        let sample = r#"{
            "schema": "strata.bench.v1",
            "tg": 64,
            "results": [
                {
                    "pp": 2048,
                    "prefill_tok_s": { "mean": 1530.5, "min": 1500.0, "max": 1560.0 },
                    "decode_tok_s": { "mean": 80.5, "min": 79.0, "max": 82.0 }
                }
            ]
        }"#;
        let normalized = normalize_rustingstrata_bench_json(sample).unwrap();
        let rows: serde_json::Value = serde_json::from_str(&normalized).unwrap();
        assert_eq!(rows[0]["n_prompt"], 2048);
        assert_eq!(rows[0]["avg_ts"], 1530.5);
        assert_eq!(rows[0]["min_ts"], 1500.0);
        assert_eq!(rows[0]["max_ts"], 1560.0);
        assert_eq!(rows[1]["n_gen"], 64);
        assert_eq!(rows[1]["avg_ts"], 80.5);
        assert_eq!(rows[1]["min_ts"], 79.0);
        assert_eq!(rows[1]["max_ts"], 82.0);
    }

    #[test]
    fn uses_fitt_by_default_and_explicit_ngl_when_gpu_layers_set() {
        let auto_args = build_trial_args("model.gguf", &base_trial());
        assert!(auto_args.windows(2).any(|w| w == ["-fitt", "1024"]));
        assert!(!auto_args.iter().any(|a| a == "-ngl"));
        assert!(!auto_args.iter().any(|a| a == "-d"));
        assert!(auto_args.windows(2).any(|w| w == ["-p", "128"]));
        assert!(auto_args.windows(2).any(|w| w == ["-n", "64"]));
        assert!(auto_args.windows(2).any(|w| w == ["-r", "3"]));

        let mut explicit = base_trial();
        explicit.gpu_layers = Some(99);
        explicit.depth = Some(2048);
        explicit.cache = "q8_0".to_string();
        explicit.threads = Some(8);
        explicit.prompt_tokens = Some(512);
        explicit.gen_tokens = Some(128);
        explicit.reps = Some(4);
        let args = build_trial_args("model.gguf", &explicit);
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(!args.iter().any(|a| a == "-fitt"));
        assert!(args.windows(2).any(|w| w == ["-d", "2048"]));
        assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
        assert!(args.windows(2).any(|w| w == ["-t", "8"]));
        assert!(args.windows(2).any(|w| w == ["-p", "512"]));
        assert!(args.windows(2).any(|w| w == ["-n", "128"]));
        assert!(args.windows(2).any(|w| w == ["-r", "4"]));
    }

    #[test]
    fn cancel_active_trial_advances_generation() {
        let rx = cancel_tx().subscribe();
        let before = *rx.borrow();
        cancel_active_trial();
        let after = *rx.borrow();
        assert_ne!(before, after);
    }

    #[test]
    fn maps_rustingstrata_kv_presets_including_turbo() {
        assert_eq!(map_rustingstrata_kv("f16"), Some("f16"));
        assert_eq!(map_rustingstrata_kv("q8_0"), Some("q8"));
        assert_eq!(map_rustingstrata_kv("q5"), Some("q5"));
        assert_eq!(map_rustingstrata_kv("q4_0"), Some("q4"));
        assert_eq!(map_rustingstrata_kv("q2"), Some("q2"));
        assert_eq!(map_rustingstrata_kv("turbo4"), Some("turbo4"));
        assert_eq!(map_rustingstrata_kv("turbo4-3"), Some("turbo4-3"));
        assert_eq!(map_rustingstrata_kv("turbo3"), Some("turbo3"));
        assert_eq!(map_rustingstrata_kv("turbo2"), Some("turbo2"));
        assert_eq!(map_rustingstrata_kv("invalid"), None);
    }

    #[test]
    fn builds_rustingstrata_calibrate_args_and_reads_calibration_file() {
        let req = RustingStrataCalibrateRequest {
            model_id: "qwen3-35b".into(),
            variant: "win-x64".into(),
            ctx: Some(16384),
            kv: Some("turbo4".into()),
            gpu_backend: Some("vulkan".into()),
            vram_margin_mb: Some(512),
            ple_rows: Some("ram".into()),
            arena: Some(true),
            samples: Some(16),
            minutes: Some(10),
            tasks: Some(vec!["prose".into(), "coding".into()]),
        };
        let args = build_rustingstrata_calibrate_args("C:\\models\\Qwen.gguf", &req, None);
        assert_eq!(args[0], "calibrate");
        assert!(args
            .windows(2)
            .any(|w| w == ["--model", "C:\\models\\Qwen.gguf"]));
        assert!(args.windows(2).any(|w| w == ["--backend", "vulkan"]));
        assert!(args.windows(2).any(|w| w == ["--ctx", "16384"]));
        assert!(args.windows(2).any(|w| w == ["--kv", "turbo4"]));
        assert!(args.windows(2).any(|w| w == ["--vram-margin", "512"]));
        assert!(args.windows(2).any(|w| w == ["--ple-rows", "ram"]));
        assert!(args.iter().any(|a| a == "--arena"));
        assert!(args.windows(2).any(|w| w == ["--samples", "16"]));
        assert!(args.windows(2).any(|w| w == ["--minutes", "10"]));
        assert!(args.windows(2).any(|w| w == ["--task", "prose"]));
        assert!(args.windows(2).any(|w| w == ["--task", "coding"]));

        let tmp =
            std::env::temp_dir().join(format!("tonic-strata-cal-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let fake_model = tmp.join("Qwen3-35B.gguf");
        std::fs::write(&fake_model, b"1234567890").unwrap();

        let cuda_path = rustingstrata_calibration_path_in(&tmp, &fake_model, "cuda");
        assert_eq!(
            cuda_path.file_name().unwrap().to_str().unwrap(),
            "strata-Qwen3-35B.json"
        );
        let vk_path = rustingstrata_calibration_path_in(&tmp, &fake_model, "vulkan");
        assert_eq!(
            vk_path.file_name().unwrap().to_str().unwrap(),
            "strata-Qwen3-35B-vulkan.json"
        );

        std::fs::write(
            &cuda_path,
            r#"{
                "schema": 2,
                "backend": "cuda",
                "arch": "qwen35moe",
                "gpu": "NVIDIA GeForce RTX 4090",
                "ctx": 16384,
                "bytes": 10,
                "chunk": 2048,
                "mtp": 2,
                "short": 129,
                "threads": 6,
                "avx_vnni": 1,
                "measured": { "prefill_tok_s": 1420.5, "decode_tok_s": 88.2 },
                "search": { "samples_used": 16, "score": 1.18, "stop_reason": "samples", "elapsed_ms": 94000 }
            }"#,
        )
        .unwrap();

        let info = read_rustingstrata_calibration_file(&tmp, &fake_model, "cuda");
        assert!(info.exists);
        assert!(!info.stale_size);
        assert_eq!(info.chunk, Some(2048));
        assert_eq!(info.mtp, Some(2));
        assert_eq!(info.short_threshold, Some(129));
        assert_eq!(info.threads, Some(6));
        assert_eq!(info.avx_vnni, Some(1));
        assert_eq!(info.prefill_tok_s, Some(1420.5));
        assert_eq!(info.decode_tok_s, Some(88.2));
        assert_eq!(info.score, Some(1.18));
        assert_eq!(info.samples_used, Some(16));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
