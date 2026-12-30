use crate::state::AppState;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use sysinfo::{Disks, Pid, ProcessesToUpdate, System};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub name: String,
    pub vendor: String,
    pub vram_used_mb: Option<u64>,
    pub vram_total_mb: Option<u64>,
    pub utilization_pct: Option<u32>,
    pub memory_utilization_pct: Option<u32>,
    pub temperature_c: Option<u32>,
    pub power_draw_w: Option<f32>,
    pub power_limit_w: Option<f32>,
    pub driver_version: Option<String>,
    pub cuda_version: Option<String>,
    pub telemetry_live: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskStorageInfo {
    pub mount_point: String,
    pub used_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunningInferenceProcess {
    pub pid: u32,
    pub name: String,
    pub memory_mb: u64,
    pub vram_mb: Option<u64>,
    pub cpu_usage_pct: f32,
    pub cmd: String,
    pub managed_by_tonic: bool,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemSnapshot {
    pub cpu_name: String,
    pub physical_cores: Option<usize>,
    pub logical_cores: usize,
    pub os_name: String,
    pub cpu_usage_pct: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_bandwidth_gbs: Option<f32>,
    pub gpus: Vec<GpuInfo>,
    pub storage: DiskStorageInfo,
    pub inference_processes: Vec<RunningInferenceProcess>,
}

pub async fn collect_system_snapshot(state: &AppState) -> Result<SystemSnapshot, String> {
    let mut cache = state.snapshots.lock().await;
    if let Some((t, s)) = &*cache {
        if t.elapsed().as_millis() < 1000 {
            return Ok(s.clone());
        }
    }
    let pid = state
        .router_child
        .lock()
        .await
        .as_ref()
        .and_then(|c| c.id());
    let owned = state.clone();
    let snapshot = tokio::task::spawn_blocking(move || snapshot(&owned, pid))
        .await
        .map_err(|e| e.to_string())?;
    *cache = Some((std::time::Instant::now(), snapshot.clone()));
    Ok(snapshot)
}
fn snapshot(state: &AppState, router_pid: Option<u32>) -> SystemSnapshot {
    let (models_dir, backends_dir, config_yaml) = {
        let s = state.settings.lock().map(|g| g.clone()).unwrap_or_default();
        (
            s.models_dir,
            s.backends_dir.to_ascii_lowercase(),
            state
                .config_yaml_path()
                .to_string_lossy()
                .to_ascii_lowercase(),
        )
    };

    let (cpu_usage_pct, ram_used_bytes, ram_total_bytes, mut inference_processes) = {
        let mut sys = state.sys.lock().unwrap_or_else(|e| e.into_inner());
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        let mut last = state.last_process_refresh.lock().unwrap();
        if last.is_none_or(|t| t.elapsed().as_millis() >= 4800) {
            sys.refresh_processes(ProcessesToUpdate::All, true);
            *last = Some(std::time::Instant::now());
        }

        let cpu = sys.global_cpu_usage();
        let ram_used = sys.used_memory();
        let ram_total = sys.total_memory();
        let procs = detect_inference_processes(&sys, router_pid, &backends_dir, &config_yaml);
        (cpu, ram_used, ram_total, procs)
    };

    let os_name = format!(
        "{} {}",
        System::name().unwrap_or_else(|| "Windows".to_string()),
        System::os_version().unwrap_or_default()
    )
    .trim()
    .to_string();

    let storage = {
        let mut cache = state.storage_cache.lock().unwrap();
        if cache
            .as_ref()
            .is_none_or(|(dir, t, _)| dir != &models_dir || t.elapsed().as_secs() >= 60)
        {
            *cache = Some((
                models_dir.clone(),
                std::time::Instant::now(),
                get_disk_for_path(&models_dir),
            ))
        }
        cache.as_ref().unwrap().2.clone()
    };
    let (gpus, vram_by_pid) = crate::nvidia::snapshot(!inference_processes.is_empty())
        .unwrap_or_else(|| {
            let gpus = detect_gpus(state);
            let usage = if !inference_processes.is_empty() && gpus.iter().any(|g| g.telemetry_live)
            {
                query_nvidia_compute_apps()
            } else {
                HashMap::new()
            };
            (gpus, usage)
        });

    // Attach per-process GPU VRAM only when live NVIDIA telemetry is active and processes exist
    if !vram_by_pid.is_empty() {
        for proc_ in &mut inference_processes {
            proc_.vram_mb = vram_by_pid.get(&proc_.pid).copied();
        }
        sort_inference_processes(&mut inference_processes);
    }

    let sys = state.sys.lock().unwrap_or_else(|e| e.into_inner());
    static CORES: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static RAM_BW: OnceLock<Option<f32>> = OnceLock::new();
    SystemSnapshot {
        cpu_name: sys
            .cpus()
            .first()
            .map(|c| c.brand().to_owned())
            .unwrap_or_default(),
        physical_cores: *CORES.get_or_init(|| sys.physical_core_count()),
        logical_cores: sys.cpus().len(),
        os_name,
        cpu_usage_pct,
        ram_used_bytes,
        ram_total_bytes,
        ram_bandwidth_gbs: *RAM_BW.get_or_init(detect_ram_bandwidth_gbs),
        gpus,
        storage,
        inference_processes,
    }
}

fn estimate_ram_bandwidth_gbs(dimm_speeds_mts: &[(u32, u32)]) -> Option<f32> {
    let speeds: Vec<u32> = dimm_speeds_mts
        .iter()
        .map(|&(configured, rated)| if configured > 0 { configured } else { rated })
        .filter(|&s| (400..=16000).contains(&s))
        .collect();
    if speeds.is_empty() {
        return None;
    }
    let min_mt_s = *speeds.iter().min()? as f32;
    let channels: f32 = match speeds.len() {
        1 => 1.0,
        2..=4 => 2.0,
        5..=8 => 4.0,
        _ => 8.0,
    };
    // 8 bytes per 64-bit DDR channel; ~72% real-world streaming efficiency.
    let gbs = (channels * (min_mt_s * 8.0 / 1000.0) * 0.72).clamp(12.0, 512.0);
    Some((gbs * 10.0).round() / 10.0)
}

#[cfg(target_os = "windows")]
fn detect_ram_bandwidth_gbs() -> Option<f32> {
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_PhysicalMemory | ForEach-Object { \"$($_.ConfiguredClockSpeed),$($_.Speed)\" }",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let rows: Vec<(u32, u32)> = text
        .lines()
        .filter_map(|line| {
            let mut parts = line.trim().split(',');
            let configured = parts.next()?.trim().parse::<u32>().unwrap_or(0);
            let rated = parts.next()?.trim().parse::<u32>().unwrap_or(0);
            (configured > 0 || rated > 0).then_some((configured, rated))
        })
        .collect();
    estimate_ram_bandwidth_gbs(&rows)
}

#[cfg(not(target_os = "windows"))]
fn detect_ram_bandwidth_gbs() -> Option<f32> {
    None
}

pub fn kill_inference_process(state: &AppState, pid: u32) -> Result<(), String> {
    let mut sys = state.sys.lock().map_err(|e| e.to_string())?;
    sys.refresh_processes(ProcessesToUpdate::Some(&[Pid::from_u32(pid)]), true);
    let target_pid = Pid::from_u32(pid);
    let Some(proc_) = sys.process(target_pid) else {
        return Err(format!("Process {} is no longer running.", pid));
    };

    let name_lower = proc_.name().to_string_lossy().to_ascii_lowercase();
    if !INFERENCE_KEYWORDS.iter().any(|k| name_lower.contains(k)) {
        return Err(format!(
            "Refused to terminate non-inference process '{}' (PID {}).",
            proc_.name().to_string_lossy(),
            pid
        ));
    }

    if proc_.kill() {
        Ok(())
    } else {
        Err(format!(
            "Failed to terminate process {} (permission denied or already exited).",
            pid
        ))
    }
}

fn get_disk_for_path(path_str: &str) -> DiskStorageInfo {
    let disks = Disks::new_with_refreshed_list();
    let normalized = Path::new(path_str).to_string_lossy().to_ascii_lowercase();

    let mut best: Option<DiskStorageInfo> = None;
    let mut best_len = 0usize;

    for disk in disks.list() {
        let mp = disk.mount_point().to_string_lossy().to_string();
        let mp_lower = mp.to_ascii_lowercase();
        if normalized.starts_with(&mp_lower) && mp_lower.len() >= best_len {
            best_len = mp_lower.len();
            let total = disk.total_space();
            let avail = disk.available_space();
            best = Some(DiskStorageInfo {
                mount_point: mp,
                used_bytes: total.saturating_sub(avail),
                total_bytes: total,
            });
        }
    }

    best.or_else(|| {
        disks.list().first().map(|d| {
            let total = d.total_space();
            let avail = d.available_space();
            DiskStorageInfo {
                mount_point: d.mount_point().to_string_lossy().to_string(),
                used_bytes: total.saturating_sub(avail),
                total_bytes: total,
            }
        })
    })
    .unwrap_or(DiskStorageInfo {
        mount_point: "C:\\".to_string(),
        used_bytes: 0,
        total_bytes: 0,
    })
}

#[cfg(windows)]
fn dedicated_adapters() -> Vec<GpuInfo> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
    };
    let mut result = Vec::new();
    // SAFETY: the typed factory owns its COM interfaces. GetDesc1 returns an owned descriptor.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return result;
        };
        for i in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(i) else {
                break;
            };
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let name = String::from_utf16_lossy(&desc.Description)
                .trim_end_matches(char::from(0))
                .to_string();
            let vendor = match desc.VendorId {
                0x10de => "NVIDIA",
                0x1002 => "AMD",
                0x8086 => "Intel",
                _ => "Unknown",
            };
            result.push(GpuInfo {
                name,
                vendor: vendor.into(),
                vram_total_mb: Some((desc.DedicatedVideoMemory >> 20) as u64),

                utilization_pct: None,
                memory_utilization_pct: None,
                temperature_c: None,
                power_draw_w: None,
                power_limit_w: None,
                driver_version: None,
                cuda_version: None,
                telemetry_live: false,

                vram_used_mb: None,
            });
        }
    }
    result
}

fn detect_gpus(state: &AppState) -> Vec<GpuInfo> {
    let gpus = query_nvidia_smi();
    if !gpus.is_empty() {
        return gpus;
    }

    // Cache static WMI GPU info so PowerShell is only spawned once instead of every poll
    if let Ok(cache) = state.cached_static_gpus.lock() {
        if let Some(existing) = cache.as_ref() {
            return existing.clone();
        }
    }

    #[cfg(windows)]
    let mut fallback = dedicated_adapters();
    #[cfg(not(windows))]
    let fallback = Vec::new();

    #[cfg(target_os = "windows")]
    if fallback.is_empty() {
        let mut cmd = Command::new("powershell");
        cmd.args([
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }",
        ]);
        cmd.creation_flags(CREATE_NO_WINDOW);
        if let Ok(output) = cmd.output() {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                for line in text.lines() {
                    let parts: Vec<&str> = line.split('|').collect();
                    if let Some(name) = parts.first().map(|s| s.trim()).filter(|s| !s.is_empty()) {
                        let lower = name.to_ascii_lowercase();
                        let vendor = if lower.contains("nvidia") {
                            "NVIDIA"
                        } else if lower.contains("amd") || lower.contains("radeon") {
                            "AMD"
                        } else if lower.contains("intel") {
                            "Intel"
                        } else {
                            "Unknown"
                        };
                        let vram_total_mb = parts
                            .get(1)
                            .and_then(|v| v.trim().parse::<u64>().ok())
                            .map(|b| b / (1024 * 1024));
                        fallback.push(GpuInfo {
                            name: name.to_string(),
                            vendor: vendor.to_string(),
                            vram_used_mb: None,
                            vram_total_mb,
                            utilization_pct: None,
                            memory_utilization_pct: None,
                            temperature_c: None,
                            power_draw_w: None,
                            power_limit_w: None,
                            driver_version: None,
                            cuda_version: None,
                            telemetry_live: false,
                        });
                    }
                }
            }
        }
    }

    if let Ok(mut cache) = state.cached_static_gpus.lock() {
        *cache = Some(fallback.clone());
    }

    fallback
}

fn detect_nvidia_cuda_version() -> Option<String> {
    static CACHED_CUDA: OnceLock<Option<String>> = OnceLock::new();
    CACHED_CUDA
        .get_or_init(|| {
            let mut cmd = Command::new("nvidia-smi");
            #[cfg(target_os = "windows")]
            cmd.creation_flags(CREATE_NO_WINDOW);

            let Ok(output) = cmd.output() else {
                return None;
            };
            if !output.status.success() {
                return None;
            }
            let text = String::from_utf8_lossy(&output.stdout);
            parse_nvidia_smi_cuda_version(&text)
        })
        .clone()
}

fn parse_nvidia_smi_cuda_version(output: &str) -> Option<String> {
    // Matches both classic "CUDA Version: 12.6" and newer R6xx "CUDA UMD Version: 13.5".
    for line in output.lines() {
        let Some(cuda_idx) = line.find("CUDA") else {
            continue;
        };
        let tail = &line[cuda_idx..];
        let Some(ver_idx) = tail.find("Version:") else {
            continue;
        };
        let after = tail[ver_idx + "Version:".len()..].trim_start();
        let token: String = after
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        let mut parts = token.split('.');
        if let (Some(major), Some(minor)) = (parts.next(), parts.next()) {
            if !major.is_empty()
                && !minor.is_empty()
                && major.parse::<u32>().is_ok()
                && minor.parse::<u32>().is_ok()
            {
                return Some(format!("{major}.{minor}"));
            }
        }
    }
    None
}

fn infer_cuda_version_from_driver(driver_version: &str) -> Option<String> {
    let major = driver_version
        .split('.')
        .next()?
        .trim()
        .parse::<u32>()
        .ok()?;
    if major >= 580 {
        Some("13.0".to_string())
    } else if major >= 525 {
        Some("12.0".to_string())
    } else if major >= 450 {
        Some("11.0".to_string())
    } else {
        None
    }
}

fn parse_nvidia_smi_gpu_csv(text: &str, detected_cuda: Option<&str>) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() >= 9 {
            let driver_version = cols
                .get(8)
                .map(|s| s.trim())
                .filter(|s| {
                    !s.is_empty()
                        && !s.eq_ignore_ascii_case("N/A")
                        && !s.eq_ignore_ascii_case("[N/A]")
                })
                .map(|s| s.to_string());
            let cuda_version = detected_cuda.map(|s| s.to_string()).or_else(|| {
                driver_version
                    .as_deref()
                    .and_then(infer_cuda_version_from_driver)
            });
            gpus.push(GpuInfo {
                name: cols[0].to_string(),
                vendor: "NVIDIA".to_string(),
                vram_used_mb: cols[1].parse::<u64>().ok(),
                vram_total_mb: cols[2].parse::<u64>().ok(),
                utilization_pct: cols[3].parse::<u32>().ok(),
                memory_utilization_pct: cols[4].parse::<u32>().ok(),
                temperature_c: cols[5].parse::<u32>().ok(),
                power_draw_w: cols[6].parse::<f32>().ok(),
                power_limit_w: cols[7].parse::<f32>().ok(),
                driver_version,
                cuda_version,
                telemetry_live: true,
            });
        }
    }
    gpus
}

fn query_nvidia_smi() -> Vec<GpuInfo> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,driver_version",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(output) = cmd.output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let detected_cuda = detect_nvidia_cuda_version();
    parse_nvidia_smi_gpu_csv(&text, detected_cuda.as_deref())
}

fn parse_nvidia_compute_apps_csv(text: &str) -> HashMap<u32, u64> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() >= 2 {
            if let (Ok(pid), Ok(mem_mb)) = (cols[0].parse::<u32>(), cols[1].parse::<u64>()) {
                *map.entry(pid).or_insert(0) += mem_mb;
            }
        }
    }
    map
}

fn query_nvidia_compute_apps() -> HashMap<u32, u64> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(output) = cmd.output() else {
        return HashMap::new();
    };
    if !output.status.success() {
        return HashMap::new();
    }

    let text = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_compute_apps_csv(&text)
}

const INFERENCE_KEYWORDS: &[&str] = &[
    "llama-swap",
    "llama-server",
    "rustingstrata",
    "basalt.exe",
    "basalt-vision.exe",
    "basalt-bench.exe",
    "whisper-server",
    "audiocpp_server",
    "sd-server",
    "lemonade",
    "ollama",
    "sherpa-onnx",
    "tonic-sherpa",
    "vllm",
    "koboldcpp",
];

fn sort_inference_processes(found: &mut [RunningInferenceProcess]) {
    found.sort_by(|a, b| {
        let a_is_router = a.role == "router";
        let b_is_router = b.role == "router";
        let a_mem = a.vram_mb.unwrap_or(0) + a.memory_mb;
        let b_mem = b.vram_mb.unwrap_or(0) + b.memory_mb;
        b.managed_by_tonic
            .cmp(&a.managed_by_tonic)
            .then_with(|| b_is_router.cmp(&a_is_router))
            .then_with(|| b_mem.cmp(&a_mem))
    });
}

fn detect_inference_processes(
    sys: &System,
    router_pid: Option<u32>,
    backends_dir_lower: &str,
    config_yaml_lower: &str,
) -> Vec<RunningInferenceProcess> {
    let cpu_count = sys.cpus().len().max(1) as f32;
    let mut found = Vec::new();
    for (pid, proc_) in sys.processes() {
        let name = proc_.name().to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        if INFERENCE_KEYWORDS.iter().any(|k| lower.contains(k)) {
            let cmd = proc_
                .cmd()
                .iter()
                .map(|s| s.to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join(" ");
            let cmd_lower = cmd.to_ascii_lowercase();
            let pid_u32 = pid.as_u32();
            let parent_is_router = router_pid
                .map(|rp| proc_.parent().map(|pp| pp.as_u32() == rp).unwrap_or(false))
                .unwrap_or(false);
            let managed_by_tonic = router_pid == Some(pid_u32)
                || parent_is_router
                || (!backends_dir_lower.is_empty() && cmd_lower.contains(backends_dir_lower))
                || (!config_yaml_lower.is_empty() && cmd_lower.contains(config_yaml_lower));
            let role = if lower.contains("llama-swap") {
                "router".to_string()
            } else {
                "worker".to_string()
            };
            let cpu_usage_pct = (proc_.cpu_usage() / cpu_count).clamp(0.0, 100.0);

            found.push(RunningInferenceProcess {
                pid: pid_u32,
                name,
                memory_mb: proc_.memory() / (1024 * 1024),
                vram_mb: None,
                cpu_usage_pct,
                cmd,
                managed_by_tonic,
                role,
            });
        }
    }
    sort_inference_processes(&mut found);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_classic_and_umd_cuda_versions_from_nvidia_smi() {
        let umd = "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |";
        assert_eq!(parse_nvidia_smi_cuda_version(umd).as_deref(), Some("13.5"));

        let classic = "| NVIDIA-SMI 560.94                 Driver Version: 560.94     CUDA Version: 12.6         |";
        assert_eq!(
            parse_nvidia_smi_cuda_version(classic).as_deref(),
            Some("12.6")
        );

        assert_eq!(parse_nvidia_smi_cuda_version("no cuda here"), None);
    }

    #[test]
    fn infers_cuda_major_from_driver_version() {
        assert_eq!(
            infer_cuda_version_from_driver("621.47").as_deref(),
            Some("13.0")
        );
        assert_eq!(
            infer_cuda_version_from_driver("560.94").as_deref(),
            Some("12.0")
        );
        assert_eq!(
            infer_cuda_version_from_driver("472.12").as_deref(),
            Some("11.0")
        );
        assert_eq!(infer_cuda_version_from_driver("invalid"), None);
    }

    #[test]
    fn parses_nvidia_smi_gpu_csv_with_power_and_memory_util() {
        let csv = "NVIDIA GeForce RTX 4090, 14336, 24564, 62, 81, 68, 285.40, 450.00, 566.14\n\
                   NVIDIA GeForce RTX 3060, 1024, 12288, 5, 2, 41, [N/A], [N/A], 566.14";
        let gpus = parse_nvidia_smi_gpu_csv(csv, Some("12.7"));
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].vram_used_mb, Some(14336));
        assert_eq!(gpus[0].memory_utilization_pct, Some(81));
        assert_eq!(gpus[0].power_draw_w, Some(285.4));
        assert_eq!(gpus[0].power_limit_w, Some(450.0));
        assert_eq!(gpus[0].cuda_version.as_deref(), Some("12.7"));
        assert!(gpus[0].telemetry_live);

        assert_eq!(gpus[1].power_draw_w, None);
        assert_eq!(gpus[1].power_limit_w, None);
    }

    #[test]
    fn parses_and_sums_compute_apps_vram_by_pid() {
        let csv = "1234, 8192\n1234, 4096\n5678, 2048\ninvalid, line\n";
        let map = parse_nvidia_compute_apps_csv(csv);
        assert_eq!(map.get(&1234), Some(&12288));
        assert_eq!(map.get(&5678), Some(&2048));
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn estimates_ram_bandwidth_from_dimms() {
        assert_eq!(
            estimate_ram_bandwidth_gbs(&[(4800, 4800), (4800, 4800)]),
            Some(55.3)
        );
        assert_eq!(estimate_ram_bandwidth_gbs(&[(3200, 3200)]), Some(18.4));
        assert_eq!(
            estimate_ram_bandwidth_gbs(&[(0, 3200), (0, 3200)]),
            Some(36.9)
        );
        assert_eq!(estimate_ram_bandwidth_gbs(&[]), None);
        assert_eq!(estimate_ram_bandwidth_gbs(&[(0, 0)]), None);
    }
}
