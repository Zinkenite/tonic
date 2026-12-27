use crate::{backends, models, state::AppState};
use std::{path::Path, process::Stdio, sync::OnceLock, time::Duration};
use tokio::{
    io::AsyncReadExt,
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
    let kv = match trial.cache.as_str() {
        "q8_0" => "q8",
        "q4_0" => "q4",
        "q2" => "q2",
        _ => "f16",
    };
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
    if !matches!(backend, "llama.cpp" | "rustingstrata")
        || !(128..=1048576).contains(&trial.ctx)
        || !matches!(trial.cache.as_str(), "f16" | "q8_0" | "q4_0" | "q2")
        || (backend != "rustingstrata" && trial.cache == "q2")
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
}
