use crate::state::{
    AppState, CachedReleaseInfo, CustomBackend, DownloadProgressEvent, InstalledBackendRecord,
    ReleaseAssetInfo,
};
use chrono::Utc;
use futures_util::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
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
        id: "onnxruntime-genai",
        name: "ONNX Runtime GenAI",
        category: "llm",
        subtitle: "Microsoft ONNX generative inference runtime for CUDA, WinML, and CPU",
        repo: "microsoft/onnxruntime-genai",
        license: "MIT",
        primary_binary: "onnxruntime-genai.dll",
        variants: &[
            VariantSpec {
                id: "cuda",
                label: "CUDA",
                runtime_kind: "Library",
                description: "ONNX Runtime GenAI with NVIDIA CUDA acceleration.",
                asset_pattern: r"^onnxruntime-genai-.*-win-x64-cuda\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: Some("NVIDIA"),
            },
            VariantSpec {
                id: "winml",
                label: "WinML / DirectML",
                runtime_kind: "Library",
                description: "Cross-vendor Windows ML / DirectML acceleration for NVIDIA, AMD, Intel, and NPUs.",
                asset_pattern: r"^onnxruntime-genai-.*-win-x64-winml\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
            VariantSpec {
                id: "cpu",
                label: "CPU",
                runtime_kind: "Library",
                description: "Standard CPU ONNX Runtime GenAI package.",
                asset_pattern: r"^onnxruntime-genai-.*-win-x64\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
    BackendSpec {
        id: "whisper.cpp",
        name: "whisper.cpp",
        category: "audio",
        subtitle: "High-speed local speech-to-text transcription server",
        repo: "ggml-org/whisper.cpp",
        license: "MIT",
        primary_binary: "whisper-server.exe",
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
                label: "CPU (Win32)",
                runtime_kind: "Native",
                description: "Portable CPU whisper.cpp binaries with no GPU requirement.",
                asset_pattern: r"^whisper-bin-Win32\.zip$",
                companion_asset_pattern: None,
                recommended_vendor: None,
            },
        ],
    },
    BackendSpec {
        id: "sherpa-onnx",
        name: "Sherpa-ONNX",
        category: "audio",
        subtitle: "Native C++/ONNX speech runtime for Parakeet, Moonshine, SenseVoice STT & Kokoro/VITS TTS",
        repo: "k2-fsa/sherpa-onnx",
        license: "Apache-2.0",
        primary_binary: "sherpa-onnx-offline-websocket-server.exe",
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
        id: "piper",
        name: "Piper TTS",
        category: "audio",
        subtitle: "Ultra-fast local neural text-to-speech engine powered by ONNX",
        repo: "rhasspy/piper",
        license: "MIT",
        primary_binary: "piper.exe",
        variants: &[VariantSpec {
            id: "cpu",
            label: "CPU (Windows x64)",
            runtime_kind: "Native",
            description: "Portable native piper.exe with bundled ONNX Runtime and espeak-ng data for instant CPU TTS.",
            asset_pattern: r"^piper_windows_amd64\.zip$",
            companion_asset_pattern: None,
            recommended_vendor: None,
        }],
    },
    BackendSpec {
        id: "stable-diffusion.cpp",
        name: "stable-diffusion.cpp",
        category: "image",
        subtitle: "Native C/C++ image generation server (Flux, SDXL, SD3.5)",
        repo: "leejet/stable-diffusion.cpp",
        license: "MIT",
        primary_binary: "sd-server.exe",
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendCardView {
    pub id: String,
    pub name: String,
    pub category: String,
    pub subtitle: String,
    pub repo: String,
    pub license: String,
    pub primary_binary: String,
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
    let resp = state.http_client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let releases: Vec<GhRelease> = resp.json().await.ok()?;

    let variant_regexes: Vec<Regex> = spec
        .variants
        .iter()
        .filter_map(|v| Regex::new(v.asset_pattern).ok())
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

pub async fn list_backends(state: &AppState, force_refresh: bool) -> BackendsPayload {
    // Fetch releases concurrently
    let mut release_futures = Vec::new();
    for spec in BACKEND_CATALOG {
        release_futures.push(fetch_repo_release(state, spec, force_refresh));
    }
    let releases = futures_util::future::join_all(release_futures).await;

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
    for (spec, rel_opt) in BACKEND_CATALOG.iter().zip(releases.into_iter()) {
        let mut variants = Vec::new();
        for v in spec.variants {
            let key = variant_key(spec.id, v.id);
            let rec = installed_map.get(&key);

            let re = Regex::new(v.asset_pattern).ok();
            let comp_re = v.companion_asset_pattern.and_then(|p| Regex::new(p).ok());

            let matched_asset = rel_opt.as_ref().and_then(|rel| {
                re.as_ref().and_then(|r| {
                    rel.assets
                        .iter()
                        .find(|a| r.is_match(&a.name))
                        .cloned()
                })
            });
            let matched_companion = rel_opt.as_ref().and_then(|rel| {
                comp_re.as_ref().and_then(|r| {
                    rel.assets
                        .iter()
                        .find(|a| r.is_match(&a.name))
                        .cloned()
                })
            });

            let latest_version = rel_opt.as_ref().map(|r| r.tag_name.clone());

            let (installed, installed_version, install_dir, executable_path, external_detected) =
                if let Some(r) = rec {
                    let exists = Path::new(&r.executable_path).exists()
                        || Path::new(&r.install_dir).exists();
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
            });
        }

        catalog.push(BackendCardView {
            id: spec.id.to_string(),
            name: spec.name.to_string(),
            category: spec.category.to_string(),
            subtitle: spec.subtitle.to_string(),
            repo: spec.repo.to_string(),
            license: spec.license.to_string(),
            primary_binary: spec.primary_binary.to_string(),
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

    let re = Regex::new(variant.asset_pattern).map_err(|e| e.to_string())?;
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

    let companion_asset = variant.companion_asset_pattern.and_then(|pat| {
        Regex::new(pat)
            .ok()
            .and_then(|cre| rel.assets.iter().find(|a| cre.is_match(&a.name)).cloned())
    });

    let backends_dir = state
        .settings
        .lock()
        .map_err(|e| e.to_string())?
        .backends_dir
        .clone();
    let install_dir = PathBuf::from(&backends_dir).join(backend_id).join(variant_id);
    fs::create_dir_all(&install_dir).map_err(|e| e.to_string())?;

    let dl_id = format!("backend:{}:{}", backend_id, variant_id);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    if let Ok(mut map) = state.active_downloads.lock() {
        map.insert(dl_id.clone(), cancel_flag.clone());
    }

    let label = format!("{} ({}) {}", spec.name, variant.label, rel.tag_name);
    let total_bytes = main_asset.size + companion_asset.as_ref().map(|c| c.size).unwrap_or(0);

    let mut downloaded_so_far = 0u64;
    let temp_dir = install_dir.join(".tmp");
    let _ = fs::create_dir_all(&temp_dir);

    let mut zips_to_extract = Vec::new();
    let mut assets_to_fetch = vec![main_asset];
    if let Some(comp) = companion_asset {
        assets_to_fetch.push(comp);
    }

    for asset in assets_to_fetch {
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
            &cancel_flag,
        )
        .await;

        if let Err(err) = res {
            let _ = fs::remove_dir_all(&temp_dir);
            if let Ok(mut map) = state.active_downloads.lock() {
                map.remove(&dl_id);
            }
            return Err(err);
        }
        downloaded_so_far += asset.size;
        zips_to_extract.push(zip_path);
    }

    let _ = app.emit(
        "download-progress",
        DownloadProgressEvent {
            id: dl_id.clone(),
            kind: "backend".to_string(),
            label: label.clone(),
            downloaded_bytes: total_bytes,
            total_bytes,
            status: "extracting".to_string(),
            error: None,
        },
    );

    // Extract all archives (.zip, .tar.bz2, .tar.gz) into install_dir
    for archive_path in &zips_to_extract {
        extract_archive(archive_path, &install_dir)?;
    }
    let _ = fs::remove_dir_all(&temp_dir);

    let executable_path = find_binary_in_dir(&install_dir, spec.primary_binary)
        .or_else(|| {
            if spec.id == "sherpa-onnx" {
                find_binary_in_dir(&install_dir, "sherpa-onnx-offline.exe")
                    .or_else(|| find_binary_in_dir(&install_dir, "sherpa-onnx-offline-tts.exe"))
            } else {
                None
            }
        })
        .unwrap_or_else(|| install_dir.join(spec.primary_binary));

    let record = InstalledBackendRecord {
        backend_id: backend_id.to_string(),
        variant_id: variant_id.to_string(),
        version: rel.tag_name.clone(),
        install_dir: install_dir.to_string_lossy().to_string(),
        executable_path: executable_path.to_string_lossy().to_string(),
        installed_at: Utc::now(),
    };

    {
        let mut installed = state.installed_backends.lock().map_err(|e| e.to_string())?;
        installed.insert(variant_key(backend_id, variant_id), record.clone());
    }
    state.save_installed_backends()?;

    if let Ok(mut map) = state.active_downloads.lock() {
        map.remove(&dl_id);
    }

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

    let _ = crate::llama_swap::write_config_yaml(state);
    Ok(record)
}

pub fn uninstall_backend_variant(
    state: &AppState,
    backend_id: &str,
    variant_id: &str,
) -> Result<(), String> {
    let key = variant_key(backend_id, variant_id);
    let record = {
        let mut installed = state.installed_backends.lock().map_err(|e| e.to_string())?;
        installed.remove(&key)
    };
    if let Some(rec) = record {
        let dir = PathBuf::from(&rec.install_dir);
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|e| format!("Failed to remove backend dir: {}", e))?;
        }
    }
    state.save_installed_backends()?;
    let _ = crate::llama_swap::write_config_yaml(state);
    Ok(())
}

pub fn find_installed_binary_for_backend(
    state: &AppState,
    backend_id: &str,
    preferred_variant: Option<&str>,
) -> Option<String> {
    let installed = state.installed_backends.lock().ok()?;
    if let Some(var) = preferred_variant {
        if let Some(rec) = installed.get(&variant_key(backend_id, var)) {
            if Path::new(&rec.executable_path).exists() {
                return Some(rec.executable_path.clone());
            }
        }
    }
    // Otherwise pick first installed variant matching this backend
    for rec in installed.values() {
        if rec.backend_id == backend_id && Path::new(&rec.executable_path).exists() {
            return Some(rec.executable_path.clone());
        }
    }
    // Check custom backends
    if let Ok(custom) = state.custom_backends.lock() {
        if let Some(c) = custom.iter().find(|c| c.id == backend_id) {
            if Path::new(&c.executable_path).exists() {
                return Some(c.executable_path.clone());
            }
        }
    }
    None
}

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
    cancel_flag: &Arc<AtomicBool>,
) -> Result<u64, String> {
    let mut req = client.get(url);
    if let Some(token) = bearer_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(token.trim());
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Download request failed: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP error {} while downloading {}", resp.status(), url));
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

    let mut file = fs::File::create(dest).map_err(|e| e.to_string())?;
    let mut stream = resp.bytes_stream();
    let mut file_downloaded = 0u64;
    let mut last_emit = std::time::Instant::now();

    while let Some(chunk_res) = stream.next().await {
        if cancel_flag.load(Ordering::Relaxed) {
            drop(file);
            let _ = fs::remove_file(dest);
            let _ = app.emit(
                "download-progress",
                DownloadProgressEvent {
                    id: dl_id.to_string(),
                    kind: kind.to_string(),
                    label: label.to_string(),
                    downloaded_bytes: base_downloaded + file_downloaded,
                    total_bytes: total,
                    status: "cancelled".to_string(),
                    error: None,
                },
            );
            return Err("Download cancelled".to_string());
        }

        let chunk = chunk_res.map_err(|e| format!("Stream read error: {}", e))?;
        file.write_all(&chunk).map_err(|e| e.to_string())?;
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
    file.flush().map_err(|e| e.to_string())?;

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

fn extract_archive(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let lower = archive_path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if lower.ends_with(".tar.bz2") || lower.ends_with(".tbz2") {
        let file =
            fs::File::open(archive_path).map_err(|e| format!("Failed to open archive: {}", e))?;
        let decoder = bzip2::read::BzDecoder::new(file);
        let mut archive = tar::Archive::new(decoder);
        archive
            .unpack(dest_dir)
            .map_err(|e| format!("Failed to extract .tar.bz2 archive: {}", e))?;
        return Ok(());
    }

    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let file =
            fs::File::open(archive_path).map_err(|e| format!("Failed to open archive: {}", e))?;
        let decoder = flate2::read::GzDecoder::new(file);
        let mut archive = tar::Archive::new(decoder);
        archive
            .unpack(dest_dir)
            .map_err(|e| format!("Failed to extract .tar.gz archive: {}", e))?;
        return Ok(());
    }

    extract_zip(archive_path, dest_dir)
}

fn extract_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file = fs::File::open(zip_path).map_err(|e| format!("Failed to open zip: {}", e))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("Invalid zip archive: {}", e))?;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(enclosed) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue;
        };
        let out_path = dest_dir.join(enclosed);
        if entry.is_dir() {
            fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out_file = fs::File::create(&out_path).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut out_file).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn find_binary_in_dir(dir: &Path, binary_name: &str) -> Option<PathBuf> {
    let target = binary_name.to_ascii_lowercase();
    for entry in WalkDir::new(dir).max_depth(4).into_iter().flatten() {
        if entry.file_type().is_file() {
            if entry
                .file_name()
                .to_string_lossy()
                .to_ascii_lowercase()
                == target
            {
                return Some(entry.path().to_path_buf());
            }
        }
    }
    None
}
