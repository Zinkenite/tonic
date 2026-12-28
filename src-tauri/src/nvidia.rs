use crate::monitor::GpuInfo;
use nvml_wrapper::{enum_wrappers::device::TemperatureSensor, enums::device::UsedGpuMemory, Nvml};
use std::{collections::HashMap, sync::OnceLock};

fn driver() -> Option<&'static Nvml> {
    static DRIVER: OnceLock<Option<Nvml>> = OnceLock::new();
    DRIVER
        .get_or_init(|| {
            #[cfg(windows)]
            {
                let dll = std::path::PathBuf::from(std::env::var_os("SystemRoot")?)
                    .join("System32")
                    .join("nvml.dll");
                Nvml::builder().lib_path(dll.as_os_str()).init().ok()
            }
            #[cfg(not(windows))]
            {
                Nvml::init().ok()
            }
        })
        .as_ref()
}
pub fn cuda_version() -> Option<i32> {
    static V: OnceLock<Option<i32>> = OnceLock::new();
    *V.get_or_init(|| driver()?.sys_cuda_driver_version().ok())
}
pub fn compute_capability() -> Option<(i32, i32)> {
    static CC: OnceLock<Option<(i32, i32)>> = OnceLock::new();
    *CC.get_or_init(|| {
        let cc = driver()?
            .device_by_index(0)
            .ok()?
            .cuda_compute_capability()
            .ok()?;
        Some((cc.major, cc.minor))
    })
}
pub fn primary_vram_mib() -> Option<u32> {
    static VRAM: OnceLock<Option<u32>> = OnceLock::new();
    *VRAM.get_or_init(|| {
        let mem = driver()?.device_by_index(0).ok()?.memory_info().ok()?;
        u32::try_from(mem.total >> 20).ok()
    })
}
pub fn snapshot(processes: bool) -> Option<(Vec<GpuInfo>, HashMap<u32, u64>)> {
    let api = driver()?;
    let version = api.sys_driver_version().ok();
    let cuda = api
        .sys_cuda_driver_version()
        .ok()
        .map(|v| format!("{}.{}", v / 1000, (v % 1000) / 10));
    let mut cards = Vec::new();
    let mut usage = HashMap::new();
    for i in 0..api.device_count().ok()? {
        let device = api.device_by_index(i).ok()?;
        let memory = device.memory_info().ok()?;
        let rates = device.utilization_rates().ok();
        cards.push(GpuInfo {
            name: device.name().ok()?,
            vendor: "NVIDIA".into(),
            vram_used_mb: Some(memory.used >> 20),
            vram_total_mb: Some(memory.total >> 20),
            utilization_pct: rates.as_ref().map(|r| r.gpu),
            memory_utilization_pct: rates.map(|r| r.memory),
            temperature_c: device.temperature(TemperatureSensor::Gpu).ok(),
            power_draw_w: device.power_usage().ok().map(|v| v as f32 / 1000.),
            power_limit_w: device
                .power_management_limit()
                .ok()
                .map(|v| v as f32 / 1000.),
            driver_version: version.clone(),
            cuda_version: cuda.clone(),
            telemetry_live: true,
        });
        if processes {
            for p in device.running_compute_processes().ok()? {
                if let UsedGpuMemory::Used(bytes) = p.used_gpu_memory {
                    *usage.entry(p.pid).or_insert(0) += bytes >> 20;
                }
            }
        }
    }
    (!cards.is_empty()).then_some((cards, usage))
}
