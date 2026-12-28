use crate::archives::{extract_archive_with_progress, format_fs_io_error};
use crate::state::{
    AppState, CachedReleaseInfo, CustomBackend, DownloadProgressEvent, InstalledBackendRecord,
    ReleaseAssetInfo,
};
use chrono::Utc;
use futures_util::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Emitter};
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;
use walkdir::WalkDir;

#[derive(Debug, Clone)]
pub struct VariantSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub runtime_kind: &'static str, // "Native" | "Library"
    pub description: &'static str,
    pub asset_pattern: &'static str,
    pub companion_asset_pattern: Option<&'static str>,
    pub recommended_vendor: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct BackendSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str, // "router" | "llm" | "audio" | "image"
    pub subtitle: &'static str,
    pub repo: &'static str,
    pub license: &'static str,
    pub primary_binary: &'static str,
    pub routable: bool,
    pub runtime_note: Option<&'static str>,
    pub variants: &'static [VariantSpec],
}

pub const BACKEND_CATALOG: &[BackendSpec] = &[
    BackendSpec {
        id: "llama-swap",
        name: "llama-swap",
        category: "router",
        subtitle: "OpenAI & Anthropic-compatible model router and hot-swap proxy",
        repo: "mostlygeek/llama-swap",
        license: "MIT",
        primary_binary: "llama-swap.exe",
        routable: false,
        runtime_note: None,
        variants: &[VariantSpec {
            id: "win-x64",
            label: "Windows x64",
            runtime_kind: "Native",
            description: "Single-binary proxy that loads, swaps, and auto-unloads all configured inference servers behind one URL.",
            asset_pattern: r"^llama-swap_.*_windows_amd64\.zip$",
            companion_asset_pattern: None,
            recommended_vendor: None,
        }],
    },
    BackendSpec {
        id: "llama.cpp",
        name: "llama.cpp",
        category: "llm",
        subtitle: "Chat, completion, embedding, vision, and reranking GGUF runtime",
        repo: "ggml-org/llama.cpp",
        license: "MIT",
        primary_binary: "llama-server.exe",
        routable: true,
        runtime_note: None,
        variants: &[
            VariantSpec {
                id: "cuda-12.4",
                label: "CUDA 12.4",
                runtime_kind: "Native",
                description: "NVIDIA GPU acceleration with CUDA 12.4 runtime DLLs automatically bundled.",
                asset_pattern: r"^llama-.*-bin-win-cuda-12\.4-x64\.zip$",
                companion_asset_pattern: Some(r"^cudart-llama-bin-win-cuda-12\.4-x64\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cuda-13.5",
                label: "CUDA 13.5",
                runtime_kind: "Native",
                description: "Latest CUDA 13.5 build for modern NVIDIA drivers, with runtime DLLs bundled.",
                asset_pattern: r"^llama-.*-bin-win-cuda-13\.5-x64\.zip$",
                companion_asset_pattern: Some(r"^cudart-llama-bin-win-cuda-13\.5-x64\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cpu",
                label: "CPU",
                runtime_kind: "Native",
                description: "Pure CPU inference on Windows x64 — works everywhere with zero GPU drivers.",
                asset_pattern: r"^llama-.*-bin-win-cpu-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
            VariantSpec {
                id: "rocm",
                label: "ROCm",
                runtime_kind: "Native",
                description: "AMD Radeon GPU acceleration via ROCm on Windows x64.",
                asset_pattern: r"^llama-.*-bin-win-rocm-.*-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("AMD"),
            },
            VariantSpec {
                id: "sycl",
                label: "SYCL (Intel)",
                runtime_kind: "Native",
                description: "Intel Arc & Iris Xe GPU acceleration via oneAPI SYCL.",
                asset_pattern: r"^llama-.*-bin-win-sycl-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("Intel"),
            },
        ],
    },
    BackendSpec {
        id: "ik_llama.cpp",
        name: "ik_llama.cpp",
        category: "llm",
        subtitle: "Performance-focused llama.cpp fork for IQ quants and fast CPU+GPU MoE offloading",
        repo: "Thireus/ik_llama.cpp",
        license: "MIT",
        primary_binary: "llama-server.exe",
        routable: true,
        runtime_note: None,
        variants: &[
            VariantSpec {
                id: "cuda-12",
                label: "CUDA 12 (AVX2)",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 12 build of ik_llama.cpp with cudart runtime DLLs bundled.",
                asset_pattern: r"^ik_llama-main-.*-bin-win-cuda-12\.\d+-x64-avx2\.zip$",
                companion_asset_pattern: Some(r"^ik_llama-cudart-main-.*-bin-win-cuda-12\.\d+-x64-avx2\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cuda-13",
                label: "CUDA 13 (AVX2)",
                runtime_kind: "Native",
                description: "Latest CUDA 13 build of ik_llama.cpp for newer NVIDIA drivers, with cudart bundled.",
                asset_pattern: r"^ik_llama-main-.*-bin-win-cuda-13\.\d+-x64-avx2\.zip$",
                companion_asset_pattern: Some(r"^ik_llama-cudart-main-.*-bin-win-cuda-13\.\d+-x64-avx2\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cpu",
                label: "CPU (AVX2)",
                runtime_kind: "Native",
                description: "CPU-only ik_llama.cpp AVX2 build for fast quantized inference without a GPU.",
                asset_pattern: r"^ik_llama-main-.*-bin-win-cpu-x64-avx2\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
    BackendSpec {
        id: "rustingstrata",
        name: "RustingStrata",
        category: "llm",
        subtitle: "Pure-Rust GGUF engine for MoE models exceeding VRAM",
        repo: "RustingStudio/RustingStrata",
        license: "RustingStrata-1.0",
        primary_binary: "rustingstrata.exe",
        routable: true,
        runtime_note: Some(
            "Uses RustingStrata by Vasyl Trefilov. Curated GGUF architectures (Qwen3–4, Gemma 4, DeepSeek, GLM, Flint, etc.).",
        ),
        variants: &[VariantSpec {
            id: "win-x64",
            label: "Windows x64 (CUDA / Vulkan / HIP)",
            runtime_kind: "Native",
            description: "Portable Windows x64 binary with CUDA, Vulkan, HIP, and fast CPU support.",
            asset_pattern: r"^rustingstrata-windows-x86_64\.exe$",
            companion_asset_pattern: None,
            recommended_vendor: None,
        }],
    },
    BackendSpec {
        id: "betelgeuse",
        name: "Betelgeuse",
        category: "llm",
        subtitle: "MoE & long-context llama.cpp fork with bounded VRAM expert cache and BasinKV",
        repo: "Betelgeuse-AI/Betelgeuse",
        license: "MIT",
        primary_binary: "bel-server.exe",
        routable: true,
        runtime_note: Some(
            "Prebuilt Windows archives target NVIDIA SM86 (RTX 30-series) and GGUF models with CUDA runtime DLLs bundled. Native Inkling safetensors is Linux-only.",
        ),
        variants: &[
            VariantSpec {
                id: "cuda-12",
                label: "CUDA 12 (SM86)",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 12.4 Windows x64 build for SM86 GPUs (driver 551.61+) with CUDA runtime DLLs bundled.",
                asset_pattern: r"^betelgeuse-.*-windows-x86_64-cuda12\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cuda-13",
                label: "CUDA 13 (SM86)",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 13.5 Windows x64 build for SM86 GPUs (driver 620+) with CUDA runtime DLLs bundled.",
                asset_pattern: r"^betelgeuse-.*-windows-x86_64-cuda13\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
        ],
    },
    BackendSpec {
        id: "whisper.cpp",
        name: "whisper.cpp",
        category: "stt",
        subtitle: "High-speed local speech-to-text transcription server",
        repo: "ggml-org/whisper.cpp",
        license: "MIT",
        primary_binary: "whisper-server.exe",
        routable: true,
        runtime_note: None,
        variants: &[
            VariantSpec {
                id: "cuda-12.4",
                label: "CUDA 12.4",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 12.4 build of whisper-server and whisper-cli.",
                asset_pattern: r"^whisper-bin-win-cuda-12\.4.*-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cuda-11.8",
                label: "CUDA 11.8",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 11.8 build for older driver stacks.",
                asset_pattern: r"^whisper-bin-win-cuda-11\.8.*-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cpu",
                label: "CPU (x64)",
                runtime_kind: "Native",
                description: "Portable Windows x64 CPU whisper.cpp binaries with no GPU requirement.",
                asset_pattern: r"^whisper-bin-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
    BackendSpec {
        id: "sherpa-onnx",
        name: "Sherpa-ONNX",
        category: "stt",
        subtitle: "Native C++/ONNX speech recognition runtime for Parakeet, Moonshine, and SenseVoice STT",
        repo: "k2-fsa/sherpa-onnx",
        license: "Apache-2.0",
        primary_binary: "sherpa-onnx-offline-websocket-server.exe",
        routable: true,
        runtime_note: None,
        variants: &[
            VariantSpec {
                id: "cuda-12",
                label: "CUDA 12",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 12 + cuDNN 9 Sherpa-ONNX runtime for accelerated STT and TTS.",
                asset_pattern: r"^sherpa-onnx-v.*-cuda-12\.x-.*-win-x64-cuda\.tar\.bz2$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cuda-13",
                label: "CUDA 13",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 13 + cuDNN 9 Sherpa-ONNX runtime for modern NVIDIA drivers.",
                asset_pattern: r"^sherpa-onnx-v.*-cuda-13\.x-.*-win-x64-cuda\.tar\.bz2$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cpu",
                label: "CPU (STT + TTS)",
                runtime_kind: "Native",
                description: "Full Windows x64 shared Release build with both speech recognition and TTS support.",
                asset_pattern: r"^sherpa-onnx-v.*-win-x64-shared-MD-Release\.tar\.bz2$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
    BackendSpec {
        id: "audio.cpp",
        name: "audio.cpp",
        category: "tts",
        subtitle: "Native C++/ggml runtime for TTS (Qwen3-TTS, Kokoro, PocketTTS), ASR, and audio models",
        repo: "0xShug0/audio.cpp",
        license: "Apache-2.0",
        primary_binary: "audiocpp_server.exe",
        routable: true,
        runtime_note: None,
        variants: &[
            VariantSpec {
                id: "cuda-13",
                label: "CUDA 13",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 13 audio.cpp server build with cudart runtime DLLs bundled.",
                asset_pattern: r"^audio-v.*-bin-windows-x64-cuda13\.\d+\.zip$",
                companion_asset_pattern: Some(r"^audio-v.*-cudart-windows-x64-cuda13\.\d+\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "cuda-12",
                label: "CUDA 12",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 12 audio.cpp server build with cudart runtime DLLs bundled.",
                asset_pattern: r"^audio-v.*-bin-windows-x64-cuda12\.\d+\.zip$",
                companion_asset_pattern: Some(r"^audio-v.*-cudart-windows-x64-cuda12\.\d+\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "vulkan",
                label: "Vulkan",
                runtime_kind: "Native",
                description: "Cross-vendor GPU acceleration via Vulkan (NVIDIA, AMD, Intel).",
                asset_pattern: r"^audio-v.*-bin-windows-x64-vulkan\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
            VariantSpec {
                id: "cpu",
                label: "CPU (Portable)",
                runtime_kind: "Native",
                description: "Portable Windows x64 CPU build with zero GPU driver requirements.",
                asset_pattern: r"^audio-v.*-bin-windows-x64-cpu-portable\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
    BackendSpec {
        id: "stable-diffusion.cpp",
        name: "stable-diffusion.cpp",
        category: "image",
        subtitle: "Native C/C++ image generation server (Flux, SDXL, SD3.5)",
        repo: "leejet/stable-diffusion.cpp",
        license: "MIT",
        primary_binary: "sd-server.exe",
        routable: true,
        runtime_note: None,
        variants: &[
            VariantSpec {
                id: "cuda-12",
                label: "CUDA 12",
                runtime_kind: "Native",
                description: "NVIDIA CUDA 12 image generation build with cudart DLLs bundled.",
                asset_pattern: r"^sd-.*-bin-win-cuda12-x64\.zip$",
                companion_asset_pattern: Some(r"^cudart-sd-bin-win-cu12-x64\.zip$"),
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "vulkan",
                label: "Vulkan",
                runtime_kind: "Native",
                description: "Cross-vendor GPU acceleration via Vulkan (NVIDIA, AMD, Intel).",
                asset_pattern: r"^sd-.*-bin-win-vulkan-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
            VariantSpec {
                id: "cpu",
                label: "CPU",
                runtime_kind: "Native",
                description: "CPU-only stable-diffusion.cpp build.",
                asset_pattern: r"^sd-.*-bin-win-cpu-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VariantRuntimeStatus {
    /// `"ready"` or `"warning"`
    pub level: String,
    pub message: String,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BackendCliCaps {
    #[serde(default)]
    pub tuning: u32,
    pub supports_fit: bool,
    pub supports_fa_value: bool,
    pub supports_kv_quant: bool,
    pub supports_mmproj: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendVariantView {
    pub id: String,
    pub label: String,
    pub runtime_kind: String,
    pub description: String,
    pub recommended_vendor: Option<String>,
    pub latest_version: Option<String>,
    pub asset_name: Option<String>,
    pub asset_size: Option<u64>,
    pub companion_asset_name: Option<String>,
    pub installed: bool,
    pub installed_version: Option<String>,
    pub install_dir: Option<String>,
    pub executable_path: Option<String>,
    pub update_available: bool,
    pub external_detected: bool,
    pub runtime_status: Option<VariantRuntimeStatus>,
    pub cli_caps: Option<BackendCliCaps>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendCardView {
    pub auto_variant: Option<String>,
    pub id: String,
    pub name: String,
    pub category: String,
    pub subtitle: String,
    pub repo: String,
    pub license: String,
    pub primary_binary: String,
    pub routable: bool,
    pub runtime_note: Option<String>,
    pub release_url: Option<String>,
    pub variants: Vec<BackendVariantView>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendsPayload {
    pub catalog: Vec<BackendCardView>,
    pub custom: Vec<CustomBackend>,
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    published_at: Option<String>,
    html_url: String,
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

pub fn variant_key(backend_id: &str, variant_id: &str) -> String {
    format!("{}:{}", backend_id, variant_id)
}

fn asset_regex(pattern: &'static str) -> Result<Regex, regex::Error> {
    static CACHE: std::sync::LazyLock<
        std::collections::HashMap<&'static str, Result<Regex, regex::Error>>,
    > = std::sync::LazyLock::new(|| {
        BACKEND_CATALOG
            .iter()
            .flat_map(|b| b.variants)
            .flat_map(|v| [Some(v.asset_pattern), v.companion_asset_pattern])
            .flatten()
            .map(|p| (p, Regex::new(p)))
            .collect()
    });
    CACHE.get(pattern).expect("catalog regex").clone()
}
pub async fn fetch_repo_release(
    state: &AppState,
    spec: &BackendSpec,
    force_refresh: bool,
) -> Option<CachedReleaseInfo> {
    let repo = spec.repo;
    let now = Utc::now().timestamp();
    if !force_refresh {
        if let Ok(cache) = state.release_cache.lock() {
            if let Some(entry) = cache.get(repo) {
                if now - entry.fetched_at_unix < 600 {
                    return Some(entry.clone());
                }
            }
        }
    }

    let url = format!("https://api.github.com/repos/{}/releases?per_page=10", repo);
    let resp = state
        .http_client
        .get(&url)
        .timeout(std::time::Duration::from_secs(8))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let releases: Vec<GhRelease> = resp.json().await.ok()?;

    let variant_regexes: Vec<Regex> = spec
        .variants
        .iter()
        .filter_map(|v| asset_regex(v.asset_pattern).ok())
        .collect();

    // Prefer the newest release that matches at least one configured variant asset pattern
    let chosen = releases
        .iter()
        .position(|r| {
            r.assets
                .iter()
                .any(|a| variant_regexes.iter().any(|re| re.is_match(&a.name)))
        })
        .or_else(|| {
            releases.iter().position(|r| {
                r.assets
                    .iter()
                    .any(|a| a.name.to_ascii_lowercase().contains("win"))
            })
        })
        .map(|idx| releases.into_iter().nth(idx).unwrap())?;

    let info = CachedReleaseInfo {
        tag_name: chosen.tag_name,
        published_at: chosen.published_at.unwrap_or_default(),
        html_url: chosen.html_url,
        assets: chosen
            .assets
            .into_iter()
            .map(|a| ReleaseAssetInfo {
                name: a.name,
                download_url: a.browser_download_url,
                size: a.size,
            })
            .collect(),
        fetched_at_unix: now,
    };

    if let Ok(mut cache) = state.release_cache.lock() {
        cache.insert(repo.to_string(), info.clone());
    }
    Some(info)
}

fn inspect_betelgeuse_runtime(variant_id: &str) -> VariantRuntimeStatus {
    let cc = crate::nvidia::compute_capability();
    let cuda_ver = crate::nvidia::cuda_version();
    match cc {
        Some((8, 6)) => {
            if variant_id == "cuda-13" && cuda_ver.is_some_and(|v| v < 13000) {
                VariantRuntimeStatus {
                    level: "warning".to_string(),
                    message: "NVIDIA SM86 detected, but driver reports CUDA < 13.0. Use CUDA 12 or update NVIDIA driver to 620+.".to_string(),
                }
            } else {
                VariantRuntimeStatus {
                    level: "ready".to_string(),
                    message: "NVIDIA SM86 GPU detected — prebuilt Betelgeuse CUDA archive supported (CUDA DLLs bundled).".to_string(),
                }
            }
        }
        Some((maj, min)) => VariantRuntimeStatus {
            level: "warning".to_string(),
            message: format!(
                "Detected NVIDIA SM{maj}{min}. Upstream Windows Betelgeuse archives target SM86 (RTX 30-series) only; other GPUs may require building from source."
            ),
        },
        None => VariantRuntimeStatus {
            level: "warning".to_string(),
            message: "No NVIDIA CUDA GPU detected. Upstream Windows Betelgeuse archives require an NVIDIA SM86 GPU (no CPU/Vulkan build).".to_string(),
        },
    }
}

pub async fn list_backends(
    state: &AppState,
    force_refresh: bool,
    local_only: bool,
) -> BackendsPayload {
    // Fetch releases concurrently
    let mut release_futures = Vec::new();
    for spec in BACKEND_CATALOG {
        release_futures.push(fetch_repo_release(state, spec, force_refresh));
    }
    let releases = if local_only {
        vec![None; BACKEND_CATALOG.len()]
    } else {
        futures_util::future::join_all(release_futures).await
    };

    let installed_map = state
        .installed_backends
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let custom = state
        .custom_backends
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let detected_llama_swap = crate::llama_swap::detect_llama_swap_binary(state);

    let mut catalog = Vec::new();
    for (spec, rel_opt) in BACKEND_CATALOG.iter().zip(releases) {
        let mut variants = Vec::new();
        for v in spec.variants {
            let key = variant_key(spec.id, v.id);
            let rec = installed_map.get(&key);

            let re = asset_regex(v.asset_pattern).ok();
            let comp_re = v.companion_asset_pattern.and_then(|p| asset_regex(p).ok());

            let matched_asset = rel_opt.as_ref().and_then(|rel| {
                re.as_ref()
                    .and_then(|r| rel.assets.iter().find(|a| r.is_match(&a.name)).cloned())
            });
            let matched_companion = rel_opt.as_ref().and_then(|rel| {
                comp_re
                    .as_ref()
                    .and_then(|r| rel.assets.iter().find(|a| r.is_match(&a.name)).cloned())
            });

            let latest_version = rel_opt.as_ref().map(|r| r.tag_name.clone());

            let (installed, installed_version, install_dir, executable_path, external_detected) =
                if let Some(r) = rec {
                    let exists = Path::new(&r.executable_path).is_file();
                    (
                        exists,
                        Some(r.version.clone()),
                        Some(r.install_dir.clone()),
                        Some(r.executable_path.clone()),
                        false,
                    )
                } else if spec.id == "llama-swap" {
                    if let Some(path) = &detected_llama_swap {
                        let ver = crate::llama_swap::probe_llama_swap_version(path);
                        let dir = Path::new(path)
                            .parent()
                            .map(|p| p.to_string_lossy().to_string());
                        (true, ver, dir, Some(path.clone()), true)
                    } else {
                        (false, None, None, None, false)
                    }
                } else {
                    (false, None, None, None, false)
                };

            let update_available = match (&installed_version, &latest_version) {
                (Some(cur), Some(lat)) => installed && cur.trim() != lat.trim(),
                _ => false,
            };

            let runtime_status = if rec.is_some() && !installed {
                Some(VariantRuntimeStatus {
                    level: "warning".into(),
                    message: "Missing executable. Reinstall this variant.".into(),
                })
            } else if installed
                && cuda_requirement(v.id).is_some_and(|required| {
                    crate::nvidia::cuda_version().is_none_or(|driver| driver < required)
                })
            {
                Some(VariantRuntimeStatus{level:"warning".into(),message:"CUDA compatibility could not be confirmed. Check your NVIDIA driver or select another variant.".into()})
            } else if spec.id == "sherpa-onnx" {
                let bin_dir = executable_path
                    .as_deref()
                    .and_then(|p| Path::new(p).parent());
                crate::llama_swap::inspect_sherpa_cuda_dlls(state, bin_dir, Some(v.id)).map(
                    |status| {
                        let cublas_name = format!("cublasLt64_{}.dll", status.cuda_major);
                        if status.is_gpu_ready() {
                            VariantRuntimeStatus {
                                level: "ready".to_string(),
                                message: format!(
                                    "GPU ready — CUDA {} and cuDNN 9 DLLs detected.",
                                    status.cuda_major
                                ),
                            }
                        } else if status.has_cublas && !status.has_cudnn {
                            VariantRuntimeStatus {
                                level: "warning".to_string(),
                                message: format!(
                                    "GPU unavailable — CUDA {} detected, but cuDNN 9 (cudnn64_9.dll) was not found. Tonic will run on CPU until cuDNN 9 is installed.",
                                    status.cuda_major
                                ),
                            }
                        } else if !status.has_cublas && status.has_cudnn {
                            VariantRuntimeStatus {
                                level: "warning".to_string(),
                                message: format!(
                                    "GPU unavailable — cuDNN 9 detected, but CUDA {} ({}) was not found. Tonic will run on CPU until CUDA {} is installed.",
                                    status.cuda_major, cublas_name, status.cuda_major
                                ),
                            }
                        } else {
                            VariantRuntimeStatus {
                                level: "warning".to_string(),
                                message: format!(
                                    "GPU unavailable — missing CUDA {} ({}) and cuDNN 9 (cudnn64_9.dll). Tonic will run on CPU until installed.",
                                    status.cuda_major, cublas_name
                                ),
                            }
                        }
                    },
                )
            } else if spec.id == "rustingstrata" {
                let status = crate::llama_swap::inspect_rustingstrata_runtime(state);
                Some(status.to_variant_runtime_status())
            } else if spec.id == "betelgeuse" {
                Some(inspect_betelgeuse_runtime(v.id))
            } else {
                None
            };

            let cli_caps =
                if installed && matches!(spec.id, "llama.cpp" | "ik_llama.cpp" | "betelgeuse") {
                    executable_path
                        .as_deref()
                        .and_then(|p| probe_binary_cli_caps(state, p))
                        .or_else(|| {
                            (spec.id == "betelgeuse").then_some(BackendCliCaps {
                                tuning: 0,
                                supports_fit: true,
                                supports_fa_value: true,
                                supports_kv_quant: true,
                                supports_mmproj: true,
                            })
                        })
                } else if installed && spec.id == "rustingstrata" {
                    Some(BackendCliCaps {
                        tuning: 0,
                        supports_fit: false,
                        supports_fa_value: false,
                        supports_kv_quant: true,
                        supports_mmproj: true,
                    })
                } else {
                    None
                };

            variants.push(BackendVariantView {
                id: v.id.to_string(),
                label: v.label.to_string(),
                runtime_kind: v.runtime_kind.to_string(),
                description: v.description.to_string(),
                recommended_vendor: v.recommended_vendor.map(|s| s.to_string()),
                latest_version,
                asset_name: matched_asset.as_ref().map(|a| a.name.clone()),
                asset_size: matched_asset.as_ref().map(|a| a.size),
                companion_asset_name: matched_companion.as_ref().map(|a| a.name.clone()),
                installed,
                installed_version,
                install_dir,
                executable_path,
                update_available,
                external_detected,
                runtime_status,
                cli_caps,
            });
        }

        catalog.push(BackendCardView {
            auto_variant: find_installed_backend_binary_and_variant(state, spec.id, None)
                .and_then(|(_, v)| v),
            id: spec.id.to_string(),
            name: spec.name.to_string(),
            category: spec.category.to_string(),
            subtitle: spec.subtitle.to_string(),
            repo: spec.repo.to_string(),
            license: spec.license.to_string(),
            primary_binary: spec.primary_binary.to_string(),
            routable: spec.routable,
            runtime_note: spec.runtime_note.map(|s| s.to_string()),
            release_url: rel_opt.as_ref().map(|r| r.html_url.clone()),
            variants,
        });
    }

    BackendsPayload { catalog, custom }
}

pub async fn install_backend_variant(
    app: &AppHandle,
    state: &AppState,
    backend_id: &str,
    variant_id: &str,
) -> Result<InstalledBackendRecord, String> {
    let spec = BACKEND_CATALOG
        .iter()
        .find(|b| b.id == backend_id)
        .ok_or_else(|| format!("Unknown backend: {}", backend_id))?;
    let variant = spec
        .variants
        .iter()
        .find(|v| v.id == variant_id)
        .ok_or_else(|| format!("Unknown variant: {}", variant_id))?;

    let rel = fetch_repo_release(state, spec, true)
        .await
        .ok_or_else(|| format!("Could not fetch latest release for {}", spec.repo))?;

    let re = asset_regex(variant.asset_pattern).map_err(|e| e.to_string())?;
    let main_asset = rel
        .assets
        .iter()
        .find(|a| re.is_match(&a.name))
        .cloned()
        .ok_or_else(|| {
            format!(
                "No Windows asset matching '{}' found in release {}",
                variant.asset_pattern, rel.tag_name
            )
        })?;

    let mut companion_asset = variant.companion_asset_pattern.and_then(|pat| {
        asset_regex(pat)
            .ok()
            .and_then(|cre| rel.assets.iter().find(|a| cre.is_match(&a.name)).cloned())
    });

    let mut preserve_bundled_nvrtc_dir: Option<PathBuf> = None;
    if companion_asset.is_none() && backend_id == "rustingstrata" {
        let rt = crate::llama_swap::inspect_rustingstrata_runtime(state);
        if rt.has_nvidia_gpu {
            if rt.nvrtc_path.is_none() {
                // Auto-bundle compatible NVIDIA NVRTC wheel so CUDA works out of the box
                // (e.g. CUDA 12.9 / 13.x on Blackwell sm_120 without requiring the full CUDA Toolkit).
                if let Some(wheel) = resolve_nvidia_nvrtc_wheel(&state.http_client).await {
                    companion_asset = Some(wheel);
                }
            } else if rt.nvrtc_source.as_deref() == Some("RustingStrata (bundled)") {
                if let Some(dir) = rt.nvrtc_path.as_deref().and_then(Path::parent) {
                    preserve_bundled_nvrtc_dir = Some(dir.to_path_buf());
                }
            }
        }
    }

    let backends_dir = state
        .settings
        .lock()
        .map_err(|e| e.to_string())?
        .backends_dir
        .clone();
    let install_dir = PathBuf::from(&backends_dir)
        .join(backend_id)
        .join(variant_id);

    let dl_id = format!("backend:{backend_id}:{variant_id}");
    let job = state.active_downloads.reserve(&dl_id, &install_dir)?;
    let parent = install_dir.parent().ok_or("Missing backend parent")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let workspace = tempfile::Builder::new()
        .prefix(".tonic-")
        .tempdir_in(parent)
        .map_err(|e| e.to_string())?;
    let stage = workspace.path().join("stage");
    fs::create_dir(&stage).map_err(|e| e.to_string())?;
    let label = format!("{} ({}) {}", spec.name, variant.label, rel.tag_name);
    let total_bytes = main_asset.size + companion_asset.as_ref().map(|c| c.size).unwrap_or(0);

    let mut downloaded_so_far = 0u64;
    let temp_dir = workspace.path().join("archives");
    fs::create_dir_all(&temp_dir).map_err(|e| e.to_string())?;

    let mut zips_to_extract = Vec::new();
    let mut assets_to_fetch = vec![main_asset];
    if let Some(comp) = companion_asset {
        assets_to_fetch.push(comp);
    }

    for asset in assets_to_fetch {
        if Path::new(&asset.name).file_name() != Some(asset.name.as_ref()) {
            return Err("Invalid release filename".into());
        }
        let zip_path = temp_dir.join(&asset.name);
        let res = download_file_stream(
            app,
            &state.http_client,
            &asset.download_url,
            &zip_path,
            None,
            &dl_id,
            "backend",
            &label,
            downloaded_so_far,
            total_bytes,
            &job.token,
            asset.size,
        )
        .await;

        res?;
        downloaded_so_far += asset.size;
        zips_to_extract.push(zip_path);
    }

    let archive_sizes: Vec<u64> = zips_to_extract
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    let total_extract_bytes: u64 = archive_sizes.iter().sum();

    let _ = app.emit(
        "download-progress",
        DownloadProgressEvent {
            id: dl_id.clone(),
            kind: "backend".to_string(),
            label: label.clone(),
            downloaded_bytes: 0,
            total_bytes: total_extract_bytes,
            status: "extracting".to_string(),
            error: None,
        },
    );

    // Extract archives (.zip, .tar.bz2, .tar.gz) or stage direct .exe binaries with live progress
    let extract_app = app.clone();
    let extract_dl_id = dl_id.clone();
    let extract_label = label.clone();
    let extract_install_dir = stage.clone();
    let primary_binary = spec.primary_binary;
    let token = job.token.clone();
    let extract_res = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let mut completed_before = 0u64;
        for (archive_path, archive_size) in
            zips_to_extract.iter().zip(archive_sizes.iter().copied())
        {
            if token.is_cancelled() {
                return Err("Download cancelled".to_string());
            }
            stage_downloaded_asset(
                &token,
                archive_path,
                &extract_install_dir,
                primary_binary,
                |done, total| {
                    let scaled = if total > 0 && archive_size > 0 {
                        ((done as u128 * archive_size as u128) / total as u128) as u64
                    } else {
                        done.min(archive_size)
                    };
                    let current = (completed_before + scaled).min(total_extract_bytes);
                    let _ = extract_app.emit(
                        "download-progress",
                        DownloadProgressEvent {
                            id: extract_dl_id.clone(),
                            kind: "backend".to_string(),
                            label: extract_label.clone(),
                            downloaded_bytes: current,
                            total_bytes: total_extract_bytes,
                            status: "extracting".to_string(),
                            error: None,
                        },
                    );
                },
            )?;
            completed_before = completed_before.saturating_add(archive_size);
        }
        Ok(())
    })
    .await
    .map_err(|e| format!("Archive extraction task failed: {}", e))?;

    extract_res?;
    if let Some(prev_nvrtc_dir) = preserve_bundled_nvrtc_dir {
        copy_bundled_nvrtc_dlls(&prev_nvrtc_dir, &stage)?;
    }
    let executable_path = find_binary_in_dir(&stage, spec.primary_binary)
        .or_else(|| {
            if spec.id == "sherpa-onnx" {
                find_binary_in_dir(&stage, "sherpa-onnx-offline.exe")
                    .or_else(|| find_binary_in_dir(&stage, "sherpa-onnx-offline-tts.exe"))
            } else {
                None
            }
        })
        .ok_or_else(|| format!("Archive is missing {}", spec.primary_binary))?;
    let executable_path = install_dir.join(
        executable_path
            .strip_prefix(&stage)
            .map_err(|e| e.to_string())?,
    );
    if job.token.is_cancelled() {
        return Err("Download cancelled".into());
    }

    let record = InstalledBackendRecord {
        backend_id: backend_id.to_string(),
        variant_id: variant_id.to_string(),
        version: rel.tag_name.clone(),
        install_dir: install_dir.to_string_lossy().to_string(),
        executable_path: executable_path.to_string_lossy().to_string(),
        installed_at: Utc::now(),
    };

    let owned = state.clone();
    let key = variant_key(backend_id, variant_id);
    let saved = record.clone();
    tokio::task::spawn_blocking(move || {
        let _workspace = workspace;
        crate::persistence::activate(&stage, &install_dir, || {
            owned.update(
                &owned.installed_backends,
                "installed_backends.json",
                |map| {
                    map.insert(key, saved);
                },
            )?;
            Ok(())
        })
    })
    .await
    .map_err(|e| e.to_string())??;
    state.model_capabilities_cache.lock().unwrap().clear();
    crate::llama_swap::sync_config(state).await?;
    let _ = app.emit(
        "download-progress",
        DownloadProgressEvent {
            id: dl_id,
            kind: "backend".to_string(),
            label,
            downloaded_bytes: total_bytes,
            total_bytes,
            status: "done".to_string(),
            error: None,
        },
    );

    Ok(record)
}

fn stage_downloaded_asset<F>(
    token: &CancellationToken,
    asset_path: &Path,
    dest_dir: &Path,
    primary_binary: &str,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(u64, u64),
{
    let lower = asset_path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if lower.ends_with(".exe") {
        if token.is_cancelled() {
            return Err("Download cancelled".to_string());
        }
        let total_bytes = fs::metadata(asset_path).map(|m| m.len()).unwrap_or(0);
        on_progress(0, total_bytes);
        let target = dest_dir.join(primary_binary);
        fs::copy(asset_path, &target)
            .map_err(|e| format_fs_io_error("Failed to stage executable", &target, &e))?;
        on_progress(total_bytes, total_bytes);
        return Ok(());
    }
    if lower.ends_with(".whl") {
        return extract_nvrtc_dlls_from_wheel(token, asset_path, dest_dir, on_progress);
    }
    extract_archive_with_progress(token, asset_path, dest_dir, on_progress)
}

fn copy_bundled_nvrtc_dlls(src_dir: &Path, dest_dir: &Path) -> Result<(), String> {
    let Ok(entries) = fs::read_dir(src_dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("nvrtc") && lower.ends_with(".dll") {
            let target = dest_dir.join(&name);
            fs::copy(&path, &target)
                .map_err(|e| format_fs_io_error("Failed to preserve bundled NVRTC", &target, &e))?;
        }
    }
    Ok(())
}

fn extract_nvrtc_dlls_from_wheel<F>(
    token: &CancellationToken,
    wheel_path: &Path,
    dest_dir: &Path,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(u64, u64),
{
    let file = fs::File::open(wheel_path)
        .map_err(|e| format_fs_io_error("Failed to open NVRTC wheel", wheel_path, &e))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("Failed to read NVRTC wheel: {e}"))?;

    let mut dll_indices: Vec<(usize, String, u64)> = Vec::new();
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to inspect NVRTC wheel entry: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(fname) = Path::new(entry.name())
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
        else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if lower.starts_with("nvrtc") && lower.ends_with(".dll") {
            dll_indices.push((i, fname, entry.size()));
        }
    }

    let total_bytes: u64 = dll_indices.iter().map(|(_, _, sz)| *sz).sum();
    let mut extracted_bytes = 0u64;
    let mut found_main_nvrtc = false;
    on_progress(0, total_bytes);

    for (idx, fname, _) in dll_indices {
        if token.is_cancelled() {
            return Err("Download cancelled".to_string());
        }
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| format!("Failed to read NVRTC DLL from wheel: {e}"))?;
        let target = dest_dir.join(&fname);
        let mut out = fs::File::create(&target)
            .map_err(|e| format_fs_io_error("Failed to create NVRTC DLL", &target, &e))?;
        let copied = std::io::copy(&mut entry, &mut out)
            .map_err(|e| format_fs_io_error("Failed to extract NVRTC DLL", &target, &e))?;
        extracted_bytes = extracted_bytes.saturating_add(copied);
        on_progress(extracted_bytes.min(total_bytes), total_bytes);
        let lower = fname.to_ascii_lowercase();
        if lower.starts_with("nvrtc64_") && lower.ends_with(".dll") {
            found_main_nvrtc = true;
        }
    }

    if !found_main_nvrtc {
        return Err("Downloaded NVRTC wheel did not contain nvrtc64_*.dll".into());
    }
    on_progress(total_bytes, total_bytes);
    Ok(())
}

fn parse_stable_cuda_semver(version: &str) -> Option<(i32, i32, i32)> {
    let mut parts = version.split('.');
    let major: i32 = parts.next()?.parse().ok()?;
    let minor: i32 = parts.next()?.parse().ok()?;
    let patch_str = parts.next().unwrap_or("0");
    // Reject prereleases such as "46rc1", "0a1", "1b2", "1.dev0"
    if parts.next().is_some() || !patch_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let patch: i32 = patch_str.parse().ok()?;
    Some((major, minor, patch))
}

fn select_nvidia_nvrtc_wheel_from_pypi_json(
    json: &serde_json::Value,
    driver_cuda: i32,
    compute_capability: Option<(i32, i32)>,
) -> Option<ReleaseAssetInfo> {
    let driver_major = driver_cuda / 1000;
    let driver_minor = (driver_cuda % 1000) / 10;
    let releases = json.get("releases")?.as_object()?;

    let mut best: Option<((i32, i32, i32), ReleaseAssetInfo)> = None;
    for (ver_str, files_val) in releases {
        let Some((maj, min, patch)) = parse_stable_cuda_semver(ver_str) else {
            continue;
        };
        if (maj, min) > (driver_major, driver_minor) {
            continue;
        }
        if let Some(cc) = compute_capability {
            if !crate::llama_swap::nvrtc_supports_compute_capability((maj, min), cc) {
                continue;
            }
        }
        let Some(files) = files_val.as_array() else {
            continue;
        };
        let wheel = files.iter().find(|f| {
            let yanked = f.get("yanked").and_then(|v| v.as_bool()).unwrap_or(false);
            let filename = f.get("filename").and_then(|v| v.as_str()).unwrap_or("");
            !yanked && filename.ends_with("win_amd64.whl")
        });
        let Some(wheel) = wheel else {
            continue;
        };
        let filename = wheel.get("filename")?.as_str()?.to_string();
        let url = wheel.get("url")?.as_str()?.to_string();
        let size = wheel.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        let candidate = ReleaseAssetInfo {
            name: filename,
            download_url: url,
            size,
        };
        if best
            .as_ref()
            .is_none_or(|(best_ver, _)| (maj, min, patch) > *best_ver)
        {
            best = Some(((maj, min, patch), candidate));
        }
    }
    best.map(|(_, asset)| asset)
}

async fn fetch_nvidia_nvrtc_wheel_for_pkg(
    client: &reqwest::Client,
    package_name: &str,
    driver_cuda: i32,
    compute_capability: Option<(i32, i32)>,
) -> Option<ReleaseAssetInfo> {
    let url = format!("https://pypi.org/pypi/{package_name}/json");
    let resp = client
        .get(&url)
        .header("Accept", "application/json")
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let json: serde_json::Value = resp.json().await.ok()?;
    select_nvidia_nvrtc_wheel_from_pypi_json(&json, driver_cuda, compute_capability)
}

async fn resolve_nvidia_nvrtc_wheel(client: &reqwest::Client) -> Option<ReleaseAssetInfo> {
    let driver_cuda = crate::nvidia::cuda_version()?;
    let cc = crate::nvidia::compute_capability();
    let driver_major = driver_cuda / 1000;
    let is_pre_turing = cc.is_some_and(|(m, n)| m < 7 || (m == 7 && n < 5));

    if driver_major >= 13 && !is_pre_turing {
        if let Some(wheel) =
            fetch_nvidia_nvrtc_wheel_for_pkg(client, "nvidia-cuda-nvrtc", driver_cuda, cc).await
        {
            return Some(wheel);
        }
    }
    fetch_nvidia_nvrtc_wheel_for_pkg(client, "nvidia-cuda-nvrtc-cu12", driver_cuda, cc).await
}

pub fn uninstall_backend_variant(
    state: &AppState,
    backend_id: &str,
    variant_id: &str,
) -> Result<(), String> {
    let key = variant_key(backend_id, variant_id);

    {
        let mut installed = state.installed_backends.lock().map_err(|e| e.to_string())?;
        if let Some(rec) = installed.get(&key) {
            let dir = PathBuf::from(&rec.install_dir);
            let _job = state
                .active_downloads
                .reserve(&format!("backend:{backend_id}:{variant_id}"), &dir)?;
            if dir.file_name() != Some(variant_id.as_ref())
                || dir.parent().and_then(Path::file_name) != Some(backend_id.as_ref())
            {
                return Err("Unexpected backend directory".into());
            }
            if dir.try_exists().map_err(|e| e.to_string())? {
                fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
            }
            installed.remove(&key);
            crate::persistence::save_json(
                &state.config_dir.join("installed_backends.json"),
                &*installed,
            )?;
        }
    }
    state.model_capabilities_cache.lock().unwrap().clear();
    crate::llama_swap::write_config_yaml(state)?;
    Ok(())
}

fn cuda_requirement(id: &str) -> Option<i32> {
    let mut parts = id.strip_prefix("cuda-")?.split('.');
    Some(
        parts.next()?.parse::<i32>().ok()? * 1000
            + parts.next().unwrap_or("0").parse::<i32>().ok()? * 10,
    )
}
fn variant_rank(id: &str, cuda: Option<i32>) -> (u8, i32) {
    match cuda_requirement(id) {
        Some(v) if cuda.is_some_and(|driver| driver >= v) => (0, -v),
        Some(_) => (4, 0),
        None if id == "vulkan" => (1, 0),
        None if id == "cpu" => (2, 0),
        _ => (3, 0),
    }
}
pub fn find_installed_backend_binary_and_variant(
    state: &AppState,
    backend_id: &str,
    preferred_variant: Option<&str>,
) -> Option<(String, Option<String>)> {
    let default = state
        .settings
        .lock()
        .ok()?
        .preferred_variants
        .get(backend_id)
        .cloned();
    let installed = state.installed_backends.lock().ok()?;
    if let Some(var) = preferred_variant.filter(|v| !v.is_empty()) {
        return installed
            .get(&variant_key(backend_id, var))
            .filter(|r| Path::new(&r.executable_path).is_file())
            .map(|r| (r.executable_path.clone(), Some(r.variant_id.clone())));
    }
    if let Some(rec) = default
        .and_then(|id| installed.get(&variant_key(backend_id, &id)))
        .filter(|r| Path::new(&r.executable_path).is_file())
    {
        return Some((rec.executable_path.clone(), Some(rec.variant_id.clone())));
    }
    let selected = installed
        .values()
        .filter(|r| r.backend_id == backend_id && Path::new(&r.executable_path).is_file())
        .min_by_key(|r| {
            (
                variant_rank(&r.variant_id, crate::nvidia::cuda_version()),
                &r.variant_id,
            )
        });
    if let Some(rec) = selected {
        return Some((rec.executable_path.clone(), Some(rec.variant_id.clone())));
    }
    drop(installed);
    // Check custom backends
    if let Ok(custom) = state.custom_backends.lock() {
        if let Some(c) = custom.iter().find(|c| c.id == backend_id) {
            if Path::new(&c.executable_path).exists() {
                return Some((c.executable_path.clone(), None));
            }
        }
    }
    None
}

pub fn find_installed_binary_for_backend(
    state: &AppState,
    backend_id: &str,
    preferred_variant: Option<&str>,
) -> Option<String> {
    find_installed_backend_binary_and_variant(state, backend_id, preferred_variant)
        .map(|(path, _)| path)
}

pub fn parse_cli_caps_from_help(help: &str) -> BackendCliCaps {
    let supports_fit = help.contains("--fit ")
        || help.contains("--fit\n")
        || help.contains("--fit\r")
        || help.contains("--fit,")
        || help.contains("--fit-target");
    let supports_fa_value = help.contains("flash-attn")
        && (help.contains("on|off|auto") || help.contains("[on|off|auto]"));
    let supports_kv_quant = help.contains("--cache-type-k") || help.contains("-ctk");
    let supports_mmproj = help.contains("--mmproj");
    BackendCliCaps {
        tuning: [
            "--threads",
            "--threads-batch",
            "--batch-size",
            "--ubatch-size",
            "--fit-target",
            "--fit-ctx",
            "--n-cpu-moe",
            "--n-cpu-ffn",
            "--moe-cache-fit",
            "--load-mode",
            "--device",
            "--kv-unified",
            "--cache-type-v",
            "--flash-attn",
            "--cache-type-k",
        ]
        .iter()
        .enumerate()
        .fold(0, |bits, (i, flag)| {
            bits | ((help
                .split_whitespace()
                .any(|t| t.trim_end_matches(',') == *flag) as u32)
                << i)
        }),
        supports_fit,
        supports_fa_value,
        supports_kv_quant,
        supports_mmproj,
    }
}

fn run_help_probe(cmd: &mut std::process::Command, timeout: std::time::Duration) -> Option<String> {
    use std::io::Read;

    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }

    let mut child = cmd.spawn().ok()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    // Drain stdout and stderr concurrently while waiting so large `--help`
    // outputs (e.g. llama-server's ~65 KB) cannot fill the Windows 4 KB pipe
    // buffer and deadlock the child before it exits.
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut out) = stdout {
            let _ = out.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut err) = stderr {
            let _ = err.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = std::time::Instant::now() + timeout;
    let exited = loop {
        match child.try_wait() {
            Ok(Some(_)) => break true,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };

    let out_bytes = out_handle.join().unwrap_or_default();
    let err_bytes = err_handle.join().unwrap_or_default();

    if !exited {
        return None;
    }

    let mut text = String::from_utf8_lossy(&out_bytes).into_owned();
    if !err_bytes.is_empty() {
        text.push('\n');
        text.push_str(&String::from_utf8_lossy(&err_bytes));
    }
    if text.trim().is_empty() {
        return None;
    }
    Some(text)
}

pub fn probe_binary_cli_caps(state: &AppState, executable_path: &str) -> Option<BackendCliCaps> {
    let meta = match fs::metadata(executable_path) {
        Ok(m) if m.is_file() => m,
        _ => return None,
    };
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cache_key = (executable_path.to_string(), meta.len(), mtime_secs);

    if let Ok(cache) = state.cli_caps_cache.lock() {
        if let Some(&caps) = cache.get(&cache_key) {
            return Some(caps);
        }
    }

    let mut cmd = std::process::Command::new(executable_path);
    cmd.arg("--help");

    let text = run_help_probe(&mut cmd, std::time::Duration::from_secs(5))?;
    let caps = parse_cli_caps_from_help(&text);

    if let Ok(mut cache) = state.cli_caps_cache.lock() {
        cache.insert(cache_key, caps);
    }
    Some(caps)
}

/// Find directories of Tonic-installed CUDA backends matching a CUDA major version
/// along with their backend ID (e.g. `"whisper.cpp"`, `"llama.cpp"`), so companion
/// CUDA DLLs (`cublasLt64_*.dll`, `nvrtc64_*.dll`) can be shared across backends.
pub fn find_installed_cuda_runtime_dirs_with_labels(
    state: &AppState,
    cuda_major: &str,
) -> Vec<(String, PathBuf)> {
    let Ok(installed) = state.installed_backends.lock() else {
        return Vec::new();
    };
    let prefix = format!("cuda-{}", cuda_major);
    let mut matching: Vec<_> = installed
        .values()
        .filter(|rec| {
            let lower_var = rec.variant_id.to_ascii_lowercase();
            lower_var == prefix
                || lower_var.starts_with(&format!("{}.", prefix))
                || lower_var == format!("cuda{}", cuda_major)
        })
        .collect();
    // Prefer newer CUDA minor versions first (e.g. cuda-12.8 before cuda-12.4)
    matching.sort_by(|a, b| {
        let parse_minor = |v: &str| -> u32 {
            v.split('.')
                .nth(1)
                .and_then(|s| {
                    s.chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect::<String>()
                        .parse()
                        .ok()
                })
                .unwrap_or(0)
        };
        parse_minor(&b.variant_id)
            .cmp(&parse_minor(&a.variant_id))
            .then_with(|| a.backend_id.cmp(&b.backend_id))
    });
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    for rec in matching {
        if let Some(parent) = Path::new(&rec.executable_path).parent() {
            if parent.is_dir() && !dirs.iter().any(|(_, d)| d == parent) {
                dirs.push((rec.backend_id.clone(), parent.to_path_buf()));
            }
        }
        let install_dir = PathBuf::from(&rec.install_dir);
        if install_dir.is_dir() && !dirs.iter().any(|(_, d)| d == &install_dir) {
            dirs.push((rec.backend_id.clone(), install_dir));
        }
    }
    dirs
}

/// Find directories of Tonic-installed CUDA backends matching a CUDA major version
/// (e.g. `"13"` matches `cuda-13`, `cuda-13.5`, etc.) so companion CUDA DLLs such as
/// `cublasLt64_13.dll` can be shared with backends like Sherpa-ONNX.
pub fn find_installed_cuda_runtime_dirs(state: &AppState, cuda_major: &str) -> Vec<PathBuf> {
    find_installed_cuda_runtime_dirs_with_labels(state, cuda_major)
        .into_iter()
        .map(|(_, dir)| dir)
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub async fn download_file_stream(
    app: &AppHandle,
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    bearer_token: Option<&str>,
    dl_id: &str,
    kind: &str,
    label: &str,
    base_downloaded: u64,
    overall_total: u64,
    token: &CancellationToken,
    expected: u64,
) -> Result<u64, String> {
    let mut req = client.get(url);
    if let Some(token) = bearer_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(token.trim());
    }

    let resp = crate::downloads::wait(token, req.send())
        .await?
        .map_err(|e| format!("Download request failed: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!(
            "HTTP error {} while downloading {}",
            resp.status(),
            url
        ));
    }

    let content_len = resp.content_length().unwrap_or(0);
    let total = if overall_total > 0 {
        overall_total
    } else {
        base_downloaded + content_len
    };

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let mut file = tokio::io::BufWriter::with_capacity(
        256 * 1024,
        tokio::fs::File::create(dest)
            .await
            .map_err(|e| format_fs_io_error("Failed to create download file", dest, &e))?,
    );
    let mut stream = resp.bytes_stream();
    let mut file_downloaded = 0u64;
    let mut last_emit = std::time::Instant::now();

    while let Some(chunk_res) = crate::downloads::wait(token, stream.next()).await? {
        let chunk = chunk_res.map_err(|e| format!("Stream read error: {}", e))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| format_fs_io_error("Failed to write download file", dest, &e))?;
        file_downloaded += chunk.len() as u64;

        if last_emit.elapsed().as_millis() >= 120 {
            last_emit = std::time::Instant::now();
            let _ = app.emit(
                "download-progress",
                DownloadProgressEvent {
                    id: dl_id.to_string(),
                    kind: kind.to_string(),
                    label: label.to_string(),
                    downloaded_bytes: base_downloaded + file_downloaded,
                    total_bytes: total,
                    status: "downloading".to_string(),
                    error: None,
                },
            );
        }
    }
    crate::downloads::check_size(file_downloaded, expected)?;
    file.flush()
        .await
        .map_err(|e| format_fs_io_error("Failed to finish download file", dest, &e))?;

    let _ = app.emit(
        "download-progress",
        DownloadProgressEvent {
            id: dl_id.to_string(),
            kind: kind.to_string(),
            label: label.to_string(),
            downloaded_bytes: base_downloaded + file_downloaded,
            total_bytes: total,
            status: "downloading".to_string(),
            error: None,
        },
    );

    Ok(file_downloaded)
}

fn find_binary_in_dir(dir: &Path, binary_name: &str) -> Option<PathBuf> {
    let target = binary_name.to_ascii_lowercase();
    for entry in WalkDir::new(dir).max_depth(4).into_iter().flatten() {
        if entry.file_type().is_file()
            && entry.file_name().to_string_lossy().to_ascii_lowercase() == target
        {
            return Some(entry.path().to_path_buf());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archives::WINDOWS_ERROR_VIRUS_INFECTED;
    use std::io::Write;

    #[test]
    fn extracts_tar_gz_and_tar_bz2_with_progress() {
        let base =
            std::env::temp_dir().join(format!("tonic-extract-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&base).unwrap();

        let payload = vec![b'A'; 128 * 1024];

        // Build a .tar.gz archive
        let tgz_path = base.join("sample.tar.gz");
        {
            let file = fs::File::create(&tgz_path).unwrap();
            let enc = flate2::write::GzEncoder::new(file, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut header = tar::Header::new_gnu();
            header.set_size(payload.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, "dir/hello.bin", payload.as_slice())
                .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }

        let tgz_out = base.join("out_tgz");
        fs::create_dir_all(&tgz_out).unwrap();
        let mut tgz_events = Vec::new();
        extract_archive_with_progress(
            &CancellationToken::new(),
            &tgz_path,
            &tgz_out,
            |done, total| {
                tgz_events.push((done, total));
            },
        )
        .unwrap();
        assert_eq!(fs::read(tgz_out.join("dir/hello.bin")).unwrap(), payload);
        assert!(tgz_events.len() >= 2);
        assert_eq!(tgz_events.first().unwrap().0, 0);
        let tgz_size = fs::metadata(&tgz_path).unwrap().len();
        assert_eq!(*tgz_events.last().unwrap(), (tgz_size, tgz_size));

        // Build a .tar.bz2 archive
        let tbz_path = base.join("sample.tar.bz2");
        {
            let file = fs::File::create(&tbz_path).unwrap();
            let enc = bzip2::write::BzEncoder::new(file, bzip2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut header = tar::Header::new_gnu();
            header.set_size(payload.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, "dir/hello.bin", payload.as_slice())
                .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }

        let tbz_out = base.join("out_tbz");
        fs::create_dir_all(&tbz_out).unwrap();
        let mut tbz_events = Vec::new();
        extract_archive_with_progress(
            &CancellationToken::new(),
            &tbz_path,
            &tbz_out,
            |done, total| {
                tbz_events.push((done, total));
            },
        )
        .unwrap();
        assert_eq!(fs::read(tbz_out.join("dir/hello.bin")).unwrap(), payload);
        assert!(tbz_events.len() >= 2);
        assert_eq!(tbz_events.first().unwrap().0, 0);
        let tbz_size = fs::metadata(&tbz_path).unwrap().len();
        assert_eq!(*tbz_events.last().unwrap(), (tbz_size, tbz_size));

        // Build a .zip archive
        let zip_path = base.join("sample.zip");
        {
            let file = fs::File::create(&zip_path).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            zip.start_file("dir/hello.bin", zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(&payload).unwrap();
            zip.finish().unwrap();
        }

        let zip_out = base.join("out_zip");
        fs::create_dir_all(&zip_out).unwrap();
        let mut zip_events = Vec::new();
        extract_archive_with_progress(
            &CancellationToken::new(),
            &zip_path,
            &zip_out,
            |done, total| {
                zip_events.push((done, total));
            },
        )
        .unwrap();
        assert_eq!(fs::read(zip_out.join("dir/hello.bin")).unwrap(), payload);
        assert!(zip_events.len() >= 2);
        assert_eq!(zip_events.first().unwrap().0, 0);
        assert_eq!(
            *zip_events.last().unwrap(),
            (payload.len() as u64, payload.len() as u64)
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn whisper_cpu_variant_matches_x64_zip() {
        let spec = BACKEND_CATALOG
            .iter()
            .find(|b| b.id == "whisper.cpp")
            .expect("whisper.cpp backend spec");
        assert_eq!(spec.category, "stt");
        let cpu = spec
            .variants
            .iter()
            .find(|v| v.id == "cpu")
            .expect("whisper.cpp cpu variant");
        let re = Regex::new(cpu.asset_pattern).expect("valid regex");
        assert!(re.is_match("whisper-bin-x64.zip"));
        assert!(!re.is_match("whisper-bin-Win32.zip"));
        assert!(!re.is_match("whisper-blas-bin-x64.zip"));
    }

    #[test]
    fn audiocpp_variants_match_windows_x64_zips_and_companions() {
        let spec = BACKEND_CATALOG
            .iter()
            .find(|b| b.id == "audio.cpp")
            .expect("audio.cpp backend spec");
        assert!(spec.routable);
        assert_eq!(spec.category, "tts");
        assert_eq!(spec.primary_binary, "audiocpp_server.exe");

        let cuda13 = spec.variants.iter().find(|v| v.id == "cuda-13").unwrap();
        let re13 = Regex::new(cuda13.asset_pattern).unwrap();
        let comp13 = Regex::new(cuda13.companion_asset_pattern.unwrap()).unwrap();
        assert!(re13.is_match("audio-v0.9.9-bin-windows-x64-cuda13.3.zip"));
        assert!(re13.is_match("audio-v0.9.8-mr3-acemusic-bin-windows-x64-cuda13.3.zip"));
        assert!(!re13.is_match("audio-v0.9.9-bin-windows-x64-cuda12.4.zip"));
        assert!(!re13.is_match("audio-v0.9.9-lib-windows-x64-cuda13.3.zip"));
        assert!(!re13.is_match("audio-v0.9.9-bin-ubuntu-x64-cuda13.0-colab.tar.gz"));
        assert!(comp13.is_match("audio-v0.9.9-cudart-windows-x64-cuda13.3.zip"));
        assert!(!comp13.is_match("audio-v0.9.9-cudart-windows-x64-cuda12.4.zip"));
        assert!(!comp13.is_match("audio-v0.9.9-cudart-ubuntu-x64-cuda13.3.tar.gz"));

        let cuda12 = spec.variants.iter().find(|v| v.id == "cuda-12").unwrap();
        let re12 = Regex::new(cuda12.asset_pattern).unwrap();
        let comp12 = Regex::new(cuda12.companion_asset_pattern.unwrap()).unwrap();
        assert!(re12.is_match("audio-v0.9.9-bin-windows-x64-cuda12.4.zip"));
        assert!(!re12.is_match("audio-v0.9.9-bin-windows-x64-cuda13.3.zip"));
        assert!(!re12.is_match("audio-v0.9.9-lib-windows-x64-cuda12.4.zip"));
        assert!(comp12.is_match("audio-v0.9.9-cudart-windows-x64-cuda12.4.zip"));
        assert!(!comp12.is_match("audio-v0.9.9-cudart-windows-x64-cuda13.3.zip"));

        let vulkan = spec.variants.iter().find(|v| v.id == "vulkan").unwrap();
        let re_vk = Regex::new(vulkan.asset_pattern).unwrap();
        assert!(re_vk.is_match("audio-v0.9.9-bin-windows-x64-vulkan.zip"));
        assert!(!re_vk.is_match("audio-v0.9.9-bin-windows-x64-vulkan-portable.zip"));
        assert!(!re_vk.is_match("audio-v0.9.9-lib-windows-x64-vulkan.zip"));
        assert!(!re_vk.is_match("audio-v0.9.9-bin-ubuntu-x64-vulkan.tar.gz"));
        assert!(vulkan.companion_asset_pattern.is_none());

        let cpu = spec.variants.iter().find(|v| v.id == "cpu").unwrap();
        let re_cpu = Regex::new(cpu.asset_pattern).unwrap();
        assert!(re_cpu.is_match("audio-v0.9.9-bin-windows-x64-cpu-portable.zip"));
        assert!(!re_cpu.is_match("audio-v0.9.9-bin-windows-x64-cpu.zip"));
        assert!(!re_cpu.is_match("audio-v0.9.9-lib-windows-x64-cpu-portable.zip"));
        assert!(!re_cpu.is_match("audio-v0.9.9-bin-ubuntu-x64-cpu-portable.tar.gz"));
        assert!(cpu.companion_asset_pattern.is_none());
    }

    #[test]
    fn betelgeuse_variants_match_windows_cuda_zips() {
        let spec = BACKEND_CATALOG
            .iter()
            .find(|b| b.id == "betelgeuse")
            .expect("betelgeuse backend spec");
        assert!(spec.routable);
        assert_eq!(spec.category, "llm");
        assert_eq!(spec.primary_binary, "bel-server.exe");

        let cuda12 = spec
            .variants
            .iter()
            .find(|v| v.id == "cuda-12")
            .expect("betelgeuse cuda-12 variant");
        let re12 = Regex::new(cuda12.asset_pattern).expect("valid cuda-12 regex");
        assert!(re12.is_match("betelgeuse-0.10.1-windows-x86_64-cuda12.zip"));
        assert!(re12.is_match("betelgeuse-0.10.0-windows-x86_64-cuda12.zip"));
        assert!(!re12.is_match("betelgeuse-0.10.1-windows-x86_64-cuda13.zip"));
        assert!(!re12.is_match("betelgeuse-0.10.1-linux-x86_64-cuda13.tar.gz"));
        assert!(!re12.is_match("betelgeuse-feed-windows-x86_64.json"));
        assert!(!re12.is_match("install.ps1"));
        assert!(cuda12.companion_asset_pattern.is_none());

        let cuda13 = spec
            .variants
            .iter()
            .find(|v| v.id == "cuda-13")
            .expect("betelgeuse cuda-13 variant");
        let re13 = Regex::new(cuda13.asset_pattern).expect("valid cuda-13 regex");
        assert!(re13.is_match("betelgeuse-0.10.1-windows-x86_64-cuda13.zip"));
        assert!(!re13.is_match("betelgeuse-0.10.1-windows-x86_64-cuda12.zip"));
        assert!(!re13.is_match("betelgeuse-0.10.1-linux-x86_64-cuda13.tar.gz"));
        assert!(!re13.is_match("betelgeuse-0.10.1-windows-arm64-cuda13.zip"));
        assert!(cuda13.companion_asset_pattern.is_none());
    }

    #[test]
    fn rustingstrata_variant_matches_windows_x64_exe_and_stages_directly() {
        let spec = BACKEND_CATALOG
            .iter()
            .find(|b| b.id == "rustingstrata")
            .expect("rustingstrata backend spec");
        assert!(spec.routable);
        assert_eq!(spec.category, "llm");
        assert_eq!(spec.primary_binary, "rustingstrata.exe");

        let win = spec
            .variants
            .iter()
            .find(|v| v.id == "win-x64")
            .expect("rustingstrata win-x64 variant");
        let re = Regex::new(win.asset_pattern).expect("valid regex");
        assert!(re.is_match("rustingstrata-windows-x86_64.exe"));
        assert!(!re.is_match("rustingstrata-linux-x86_64"));
        assert!(!re.is_match("rustingstrata-windows-arm64.exe"));
        assert!(!re.is_match("rustingstrata-windows-x86_64.exe.sha256"));
        assert!(win.companion_asset_pattern.is_none());

        let base = std::env::temp_dir().join(format!(
            "tonic-strata-stage-test-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let src_dir = base.join("dl");
        let stage_dir = base.join("stage");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&stage_dir).unwrap();

        let payload = b"MZ-stub-rustingstrata-binary";
        let exe_src = src_dir.join("rustingstrata-windows-x86_64.exe");
        fs::write(&exe_src, payload).unwrap();

        let mut events = Vec::new();
        stage_downloaded_asset(
            &CancellationToken::new(),
            &exe_src,
            &stage_dir,
            spec.primary_binary,
            |done, total| events.push((done, total)),
        )
        .unwrap();

        let staged = find_binary_in_dir(&stage_dir, spec.primary_binary)
            .expect("staged rustingstrata.exe should be discoverable");
        assert_eq!(fs::read(&staged).unwrap(), payload);
        assert_eq!(events.first().unwrap().0, 0);
        assert_eq!(
            *events.last().unwrap(),
            (payload.len() as u64, payload.len() as u64)
        );

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let err = stage_downloaded_asset(
            &cancelled,
            &exe_src,
            &stage_dir,
            spec.primary_binary,
            |_, _| {},
        )
        .unwrap_err();
        assert!(err.contains("cancelled"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn formats_windows_antivirus_error_with_guidance() {
        let err = std::io::Error::from_raw_os_error(WINDOWS_ERROR_VIRUS_INFECTED);
        let msg = format_fs_io_error(
            "Failed to open zip",
            Path::new(
                r"C:\Users\demo\AppData\Local\Tonic\backends\whisper.cpp\cpu\.tmp\whisper-bin-x64.zip",
            ),
            &err,
        );
        assert!(msg.contains("os error 225"));
        assert!(msg.contains("Windows Security"));
        assert!(msg.contains(r"backends\whisper.cpp\cpu"));
        assert!(!msg.contains(r"\.tmp"));
    }
}

#[cfg(test)]
mod ranking_tests {
    use super::*;
    #[test]
    fn variant_ranking_prefers_compatible_cuda() {
        assert!(variant_rank("cuda-13.5", Some(13050)) < variant_rank("cuda-12.4", Some(13050)));
        assert!(variant_rank("cpu", None) < variant_rank("cuda-13", None));
        assert!(variant_rank("cpu", Some(12040)) < variant_rank("cuda-13", Some(12040)));
    }

    #[test]
    fn parses_llama_server_cli_capabilities_from_help() {
        let modern = "\
  --fit [on|off]             whether to adjust unset arguments to fit in device memory
  --fit-target MIB           target margin per device
  -fa, --flash-attn [on|off|auto]
  -ctk, --cache-type-k TYPE  KV cache data type for K
  --mmproj FNAME             path to a multimodal projector file
";
        let caps = parse_cli_caps_from_help(modern);
        assert!(caps.supports_fit);
        assert!(caps.supports_fa_value);
        assert!(caps.supports_kv_quant);
        assert!(caps.supports_mmproj);

        let legacy = "\
  -fa, --flash-attn          enable Flash Attention
  -ctk, --cache-type-k TYPE  KV cache data type for K
  --mmproj FNAME             path to a multimodal projector file
";
        let legacy_caps = parse_cli_caps_from_help(legacy);
        assert!(!legacy_caps.supports_fit);
        assert!(!legacy_caps.supports_fa_value);
        assert!(legacy_caps.supports_kv_quant);
        assert!(legacy_caps.supports_mmproj);
    }

    #[cfg(windows)]
    #[test]
    fn help_probe_drains_large_output_without_pipe_deadlock() {
        // Emit >64 KB on stdout (well over Windows' 4 KB anonymous pipe buffer)
        // followed by a recognizable flag.
        let mut cmd = std::process::Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-Command",
            "Write-Output ('x' * 70000); Write-Output '-ctk, --cache-type-k TYPE'",
        ]);
        let output = run_help_probe(&mut cmd, std::time::Duration::from_secs(10))
            .expect("probe should finish without timing out on large stdout");
        assert!(output.len() > 65_000);
        let caps = parse_cli_caps_from_help(&output);
        assert!(caps.supports_kv_quant);
    }

    #[test]
    fn selects_compatible_nvidia_nvrtc_wheel_from_pypi_metadata() {
        let pypi_cu12 = serde_json::json!({
            "releases": {
                "12.4.127": [{
                    "filename": "nvidia_cuda_nvrtc_cu12-12.4.127-py3-none-win_amd64.whl",
                    "url": "https://example.invalid/12.4.127.whl",
                    "size": 25000000,
                    "yanked": false
                }],
                "12.9.86": [{
                    "filename": "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
                    "url": "https://example.invalid/12.9.86.whl",
                    "size": 72000000,
                    "yanked": false
                }]
            }
        });
        let pypi_cu13 = serde_json::json!({
            "releases": {
                "13.0.88": [{
                    "filename": "nvidia_cuda_nvrtc-13.0.88-py3-none-win_amd64.whl",
                    "url": "https://example.invalid/13.0.88.whl",
                    "size": 45000000,
                    "yanked": false
                }],
                "13.4.46rc1": [{
                    "filename": "nvidia_cuda_nvrtc-13.4.46rc1-py3-none-win_amd64.whl",
                    "url": "https://example.invalid/13.4.46rc1.whl",
                    "size": 46000000,
                    "yanked": false
                }],
                "13.5.79": [{
                    "filename": "nvidia_cuda_nvrtc-13.5.79-py3-none-win_amd64.whl",
                    "url": "https://example.invalid/13.5.79.whl",
                    "size": 48000000,
                    "yanked": false
                }]
            }
        });

        // Blackwell sm_120 on CUDA 12.9 driver picks 12.9.86 (rejects 12.4.127)
        let cu12_pick = select_nvidia_nvrtc_wheel_from_pypi_json(&pypi_cu12, 12090, Some((12, 0)))
            .expect("should pick 12.9.86 for sm_120");
        assert_eq!(
            cu12_pick.name,
            "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl"
        );

        // Blackwell sm_120 on old CUDA 12.4 driver finds no compatible NVRTC
        assert!(
            select_nvidia_nvrtc_wheel_from_pypi_json(&pypi_cu12, 12040, Some((12, 0))).is_none()
        );

        // Driver CUDA 13.4 caps at 13.0.88 (skips 13.4.46rc1 prerelease and 13.5.79 > driver)
        let cu13_pick = select_nvidia_nvrtc_wheel_from_pypi_json(&pypi_cu13, 13040, Some((12, 0)))
            .expect("should pick 13.0.88");
        assert_eq!(
            cu13_pick.name,
            "nvidia_cuda_nvrtc-13.0.88-py3-none-win_amd64.whl"
        );

        // Pascal sm_61 rejects CUDA 13 wheels
        assert!(
            select_nvidia_nvrtc_wheel_from_pypi_json(&pypi_cu13, 13050, Some((6, 1))).is_none()
        );
    }

    #[test]
    fn extracts_only_nvrtc_dlls_flat_from_wheel() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let wheel_path = dir
            .path()
            .join("nvidia_cuda_nvrtc-13.0.88-py3-none-win_amd64.whl");
        let dest_dir = dir.path().join("stage");
        fs::create_dir_all(&dest_dir).unwrap();

        {
            let f = fs::File::create(&wheel_path).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            z.start_file("nvidia/cu13/bin/x86_64/nvrtc64_130_0.dll", opts)
                .unwrap();
            z.write_all(b"nvrtc-main").unwrap();
            z.start_file("nvidia/cu13/bin/x86_64/nvrtc-builtins64_130.dll", opts)
                .unwrap();
            z.write_all(b"nvrtc-builtins").unwrap();
            z.start_file("nvidia_cuda_nvrtc-13.0.88.dist-info/METADATA", opts)
                .unwrap();
            z.write_all(b"metadata").unwrap();
            z.finish().unwrap();
        }

        let token = CancellationToken::new();
        stage_downloaded_asset(
            &token,
            &wheel_path,
            &dest_dir,
            "rustingstrata.exe",
            |_, _| {},
        )
        .expect("should extract nvrtc dlls");
        assert!(dest_dir.join("nvrtc64_130_0.dll").is_file());
        assert!(dest_dir.join("nvrtc-builtins64_130.dll").is_file());
        assert!(!dest_dir.join("METADATA").exists());
    }
}
