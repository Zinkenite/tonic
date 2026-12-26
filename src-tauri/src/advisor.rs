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
        args.extend([
            "--no-warmup".to_string(),
            "-p".to_string(),
            "128".to_string(),
            "-n".to_string(),
            "64".to_string(),
            "-r".to_string(),
            "3".to_string(),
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
    if !(128..=1048576).contains(&trial.ctx)
        || !matches!(trial.cache.as_str(), "f16" | "q8_0" | "q4_0")
        || trial.cpu_experts.is_some_and(|n| n > 1024)
        || trial.threads.is_some_and(|t| !(1..=512).contains(&t))
        || trial.gpu_layers.is_some_and(|n| n > 1024)
        || trial.depth.is_some_and(|d| d > 65536)
    {
        return Err("Invalid test settings".into());
    }
    let state = state.inner().clone();
    let trial_id = trial.id.clone();
    let trial_variant = trial.variant.clone();
    let is_benchmark = trial.benchmark;
    let (tool, path) = tokio::task::spawn_blocking(move || {
        let m = models::scan_local_models(&state)
            .into_iter()
            .find(|m| m.id == trial_id && m.format == "GGUF")
            .ok_or("Model unavailable")?;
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
        Ok((tool, m.file_path))
    })
    .await
    .map_err(|e| e.to_string())??;

    if *cancel_rx.borrow() != cancel_gen {
        return Err("Hardware test cancelled".into());
    }

    let mut cmd = Command::new(tool);
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    cmd.args(build_trial_args(&path, &trial));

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
    let timeout = Duration::from_secs(if trial.benchmark { 240 } else { 45 });
    let status = tokio::select! {
        biased;
        _ = async {
            let _ = cancel_rx.wait_for(|&gen| gen != cancel_gen).await;
        } => {
            let _ = child.start_kill();
            let _ = child.wait().await;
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
                .map_err(|_| "Hardware test timed out")?
                .map_err(|e| e.to_string())?;
            status
        }
    };
    if !status.success() {
        return Err(String::from_utf8_lossy(&err)
            .lines()
            .last()
            .unwrap_or("Utility failed")
            .chars()
            .take(240)
            .collect());
    }
    String::from_utf8(out).map_err(|_| "Unexpected utility output".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_trial() -> Trial {
        Trial {
            id: "test-model".to_string(),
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
        }
    }

    #[test]
    fn uses_fitt_by_default_and_explicit_ngl_when_gpu_layers_set() {
        let auto_args = build_trial_args("model.gguf", &base_trial());
        assert!(auto_args.windows(2).any(|w| w == ["-fitt", "1024"]));
        assert!(!auto_args.iter().any(|a| a == "-ngl"));
        assert!(!auto_args.iter().any(|a| a == "-d"));

        let mut explicit = base_trial();
        explicit.gpu_layers = Some(99);
        explicit.depth = Some(2048);
        explicit.cache = "q8_0".to_string();
        explicit.threads = Some(8);
        let args = build_trial_args("model.gguf", &explicit);
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(!args.iter().any(|a| a == "-fitt"));
        assert!(args.windows(2).any(|w| w == ["-d", "2048"]));
        assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
        assert!(args.windows(2).any(|w| w == ["-t", "8"]));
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
