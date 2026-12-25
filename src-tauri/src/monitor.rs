use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use sysinfo::{Disks, ProcessesToUpdate, System};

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
    pub temperature_c: Option<u32>,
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
    pub cmd: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemSnapshot {
    pub os_name: String,
    pub cpu_usage_pct: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub storage: DiskStorageInfo,
    pub inference_processes: Vec<RunningInferenceProcess>,
}

pub fn collect_system_snapshot(models_dir: &str) -> SystemSnapshot {
    let mut sys = System::new_all();
    sys.refresh_cpu_usage();
    sys.refresh_memory();
    sys.refresh_processes(ProcessesToUpdate::All, true);

    let os_name = format!(
        "{} {}",
        System::name().unwrap_or_else(|| "Windows".to_string()),
        System::os_version().unwrap_or_default()
    )
    .trim()
    .to_string();

    let cpu_usage_pct = sys.global_cpu_usage();
    let ram_used_bytes = sys.used_memory();
    let ram_total_bytes = sys.total_memory();

    let storage = get_disk_for_path(models_dir);
    let gpus = detect_gpus();
    let inference_processes = detect_inference_processes(&sys);

    SystemSnapshot {
        os_name,
        cpu_usage_pct,
        ram_used_bytes,
        ram_total_bytes,
        gpus,
        storage,
        inference_processes,
    }
}

fn get_disk_for_path(path_str: &str) -> DiskStorageInfo {
    let disks = Disks::new_with_refreshed_list();
    let normalized = Path::new(path_str)
        .to_string_lossy()
        .to_ascii_lowercase();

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

fn detect_gpus() -> Vec<GpuInfo> {
    let mut gpus = query_nvidia_smi();
    if !gpus.is_empty() {
        return gpus;
    }

    #[cfg(target_os = "windows")]
    {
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
                        gpus.push(GpuInfo {
                            name: name.to_string(),
                            vendor: vendor.to_string(),
                            vram_used_mb: None,
                            vram_total_mb,
                            utilization_pct: None,
                            temperature_c: None,
                        });
                    }
                }
            }
        }
    }

    gpus
}

fn query_nvidia_smi() -> Vec<GpuInfo> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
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
    let mut gpus = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() >= 5 {
            gpus.push(GpuInfo {
                name: cols[0].to_string(),
                vendor: "NVIDIA".to_string(),
                vram_used_mb: cols[1].parse::<u64>().ok(),
                vram_total_mb: cols[2].parse::<u64>().ok(),
                utilization_pct: cols[3].parse::<u32>().ok(),
                temperature_c: cols[4].parse::<u32>().ok(),
            });
        }
    }
    gpus
}

fn detect_inference_processes(sys: &System) -> Vec<RunningInferenceProcess> {
    let keywords = [
        "llama-swap",
        "llama-server",
        "whisper-server",
        "sd-server",
        "lemonade",
        "ollama",
        "onnxruntime",
        "sherpa-onnx",
        "piper",
        "vllm",
        "koboldcpp",
    ];

    let mut found = Vec::new();
    for (pid, proc_) in sys.processes() {
        let name = proc_.name().to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        if keywords.iter().any(|k| lower.contains(k)) {
            let cmd = proc_
                .cmd()
                .iter()
                .map(|s| s.to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join(" ");
            found.push(RunningInferenceProcess {
                pid: pid.as_u32(),
                name,
                memory_mb: proc_.memory() / (1024 * 1024),
                cmd,
            });
        }
    }
    found.sort_by(|a, b| b.memory_mb.cmp(&a.memory_mb));
    found
}
