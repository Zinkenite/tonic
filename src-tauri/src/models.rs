use crate::backends::{download_file_stream, find_installed_binary_for_backend};
use crate::state::{AppState, DownloadProgressEvent, ModelOverride};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalModel {
    pub id: String,
    pub name: String,
    pub file_path: String,
    pub size_bytes: u64,
    pub backend_id: String,
    pub task: String,
    pub quantization: Option<String>,
    pub format: String,
    pub source_dir: String,
    pub favorite: bool,
    pub variant_id: Option<String>,
    pub ctx_size: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub extra_args: String,
    pub ttl_secs: Option<u32>,
    pub custom_cmd: Option<String>,
    pub has_installed_backend: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfModelSummary {
    pub id: String,
    pub author: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: Option<String>,
    pub tags: Vec<String>,
    pub last_modified: Option<String>,
    pub inferred_backend: String,
    pub inferred_task: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfFileEntry {
    pub rfilename: String,
    pub size: u64,
    pub quantization: Option<String>,
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfModelDetail {
    pub id: String,
    pub author: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: Option<String>,
    pub tags: Vec<String>,
    pub inferred_backend: String,
    pub inferred_task: String,
    pub files: Vec<HfFileEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectedModelDir {
    pub label: String,
    pub path: String,
    pub exists: bool,
    pub already_added: bool,
}

pub fn scan_local_models(state: &AppState) -> Vec<LocalModel> {
    let settings = match state.settings.lock() {
        Ok(s) => s.clone(),
        Err(_) => return Vec::new(),
    };
    let overrides = state
        .model_overrides
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();

    let mut dirs_to_scan = Vec::new();
    if !settings.models_dir.trim().is_empty() {
        dirs_to_scan.push(PathBuf::from(&settings.models_dir));
    }
    for extra in &settings.extra_model_dirs {
        if !extra.trim().is_empty() {
            dirs_to_scan.push(PathBuf::from(extra));
        }
    }

    let mut seen_ids = HashSet::new();
    let mut results = Vec::new();
    let mut onnx_dirs_seen = HashSet::new();

    for root in dirs_to_scan {
        if !root.exists() {
            continue;
        }
        let root_str = root.to_string_lossy().to_string();

        for entry in WalkDir::new(&root)
            .follow_links(false)
            .max_depth(6)
            .into_iter()
            .flatten()
        {
            let path = entry.path();
            if entry.file_type().is_file() {
                let fname = entry.file_name().to_string_lossy().to_string();
                let lower = fname.to_ascii_lowercase();

                // Skip temporary partial downloads
                if lower.ends_with(".part") || lower.ends_with(".tmp") {
                    continue;
                }

                // 1. GGUF files -> llama.cpp or stable-diffusion.cpp
                if lower.ends_with(".gguf") {
                    // Skip vision mmproj helper files as standalone chat models
                    if lower.contains("mmproj") {
                        continue;
                    }
                    let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let stem = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| fname.clone());
                    let id = sanitize_model_id(&stem);
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }

                    let (default_backend, default_task) = infer_gguf_backend_and_task(&lower);
                    let ov = overrides.get(&id);
                    let backend_id = ov
                        .and_then(|o| o.backend_id.clone())
                        .unwrap_or_else(|| default_backend.to_string());
                    let task = ov
                        .and_then(|o| o.task.clone())
                        .unwrap_or_else(|| default_task.to_string());
                    let variant_id = ov.and_then(|o| o.variant_id.clone());
                    let has_installed_backend = find_installed_binary_for_backend(
                        state,
                        &backend_id,
                        variant_id.as_deref(),
                    )
                    .is_some();

                    results.push(LocalModel {
                        id: id.clone(),
                        name: stem,
                        file_path: path.to_string_lossy().to_string(),
                        size_bytes,
                        backend_id,
                        task,
                        quantization: extract_quantization(&fname),
                        format: "GGUF".to_string(),
                        source_dir: root_str.clone(),
                        favorite: ov.map(|o| o.favorite).unwrap_or(false),
                        variant_id,
                        ctx_size: ov.and_then(|o| o.ctx_size),
                        gpu_layers: ov.and_then(|o| o.gpu_layers),
                        extra_args: ov.map(|o| o.extra_args.clone()).unwrap_or_default(),
                        ttl_secs: ov.and_then(|o| o.ttl_secs),
                        custom_cmd: ov.and_then(|o| o.custom_cmd.clone()),
                        has_installed_backend,
                    });
                }
                // 2. Whisper GGML .bin files
                else if lower.ends_with(".bin")
                    && (lower.contains("ggml") || lower.contains("whisper"))
                {
                    let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    if size_bytes < 10_000_000 {
                        // Skip tiny tokenizer/vocab .bin files
                        continue;
                    }
                    let stem = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| fname.clone());
                    let id = sanitize_model_id(&stem);
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }
                    let ov = overrides.get(&id);
                    let backend_id = ov
                        .and_then(|o| o.backend_id.clone())
                        .unwrap_or_else(|| "whisper.cpp".to_string());
                    let variant_id = ov.and_then(|o| o.variant_id.clone());
                    let has_installed_backend = find_installed_binary_for_backend(
                        state,
                        &backend_id,
                        variant_id.as_deref(),
                    )
                    .is_some();

                    results.push(LocalModel {
                        id,
                        name: stem,
                        file_path: path.to_string_lossy().to_string(),
                        size_bytes,
                        backend_id,
                        task: ov
                            .and_then(|o| o.task.clone())
                            .unwrap_or_else(|| "audio".to_string()),
                        quantization: extract_quantization(&fname),
                        format: "GGML".to_string(),
                        source_dir: root_str.clone(),
                        favorite: ov.map(|o| o.favorite).unwrap_or(false),
                        variant_id,
                        ctx_size: ov.and_then(|o| o.ctx_size),
                        gpu_layers: ov.and_then(|o| o.gpu_layers),
                        extra_args: ov.map(|o| o.extra_args.clone()).unwrap_or_default(),
                        ttl_secs: ov.and_then(|o| o.ttl_secs),
                        custom_cmd: ov.and_then(|o| o.custom_cmd.clone()),
                        has_installed_backend,
                    });
                }
                // 3. Piper ONNX voice files (paired .onnx + .onnx.json)
                else if lower.ends_with(".onnx")
                    && PathBuf::from(format!("{}.json", path.to_string_lossy())).exists()
                {
                    let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let stem = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| fname.clone());
                    let id = sanitize_model_id(&stem);
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }
                    let ov = overrides.get(&id);
                    let backend_id = ov
                        .and_then(|o| o.backend_id.clone())
                        .unwrap_or_else(|| "piper".to_string());
                    let variant_id = ov.and_then(|o| o.variant_id.clone());
                    let has_installed_backend = find_installed_binary_for_backend(
                        state,
                        &backend_id,
                        variant_id.as_deref(),
                    )
                    .is_some();

                    results.push(LocalModel {
                        id,
                        name: stem,
                        file_path: path.to_string_lossy().to_string(),
                        size_bytes,
                        backend_id,
                        task: ov
                            .and_then(|o| o.task.clone())
                            .unwrap_or_else(|| "audio".to_string()),
                        quantization: None,
                        format: "ONNX (Piper)".to_string(),
                        source_dir: root_str.clone(),
                        favorite: ov.map(|o| o.favorite).unwrap_or(false),
                        variant_id,
                        ctx_size: ov.and_then(|o| o.ctx_size),
                        gpu_layers: ov.and_then(|o| o.gpu_layers),
                        extra_args: ov.map(|o| o.extra_args.clone()).unwrap_or_default(),
                        ttl_secs: ov.and_then(|o| o.ttl_secs),
                        custom_cmd: ov.and_then(|o| o.custom_cmd.clone()),
                        has_installed_backend,
                    });
                }
                // 4. ONNX model folder (Sherpa-ONNX via tokens.txt, or ONNX Runtime GenAI)
                else if lower == "genai_config.json" || lower.ends_with(".onnx") {
                    let Some(parent) = path.parent() else {
                        continue;
                    };
                    let parent_str = parent.to_string_lossy().to_string();
                    if !onnx_dirs_seen.insert(parent_str.clone()) {
                        continue;
                    }
                    let dir_name = parent
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "onnx-model".to_string());
                    let id = sanitize_model_id(&dir_name);
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }
                    let size_bytes = dir_size(parent);
                    let is_sherpa = parent.join("tokens.txt").exists();
                    let default_backend = if is_sherpa {
                        "sherpa-onnx"
                    } else {
                        "onnxruntime-genai"
                    };
                    let ov = overrides.get(&id);
                    let backend_id = ov
                        .and_then(|o| o.backend_id.clone())
                        .unwrap_or_else(|| default_backend.to_string());
                    let variant_id = ov.and_then(|o| o.variant_id.clone());
                    let has_installed_backend = find_installed_binary_for_backend(
                        state,
                        &backend_id,
                        variant_id.as_deref(),
                    )
                    .is_some();

                    let dir_lower = dir_name.to_ascii_lowercase();
                    let default_task = if is_sherpa
                        || dir_lower.contains("whisper")
                        || dir_lower.contains("moonshine")
                        || dir_lower.contains("parakeet")
                        || dir_lower.contains("kokoro")
                    {
                        "audio"
                    } else {
                        "chat"
                    };

                    results.push(LocalModel {
                        id,
                        name: dir_name,
                        file_path: parent_str,
                        size_bytes,
                        backend_id,
                        task: ov
                            .and_then(|o| o.task.clone())
                            .unwrap_or_else(|| default_task.to_string()),
                        quantization: None,
                        format: if is_sherpa {
                            "ONNX (Sherpa)".to_string()
                        } else {
                            "ONNX".to_string()
                        },
                        source_dir: root_str.clone(),
                        favorite: ov.map(|o| o.favorite).unwrap_or(false),
                        variant_id,
                        ctx_size: ov.and_then(|o| o.ctx_size),
                        gpu_layers: ov.and_then(|o| o.gpu_layers),
                        extra_args: ov.map(|o| o.extra_args.clone()).unwrap_or_default(),
                        ttl_secs: ov.and_then(|o| o.ttl_secs),
                        custom_cmd: ov.and_then(|o| o.custom_cmd.clone()),
                        has_installed_backend,
                    });
                }
            }
        }
    }

    results.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    results
}

pub fn save_model_override(state: &AppState, ov: ModelOverride) -> Result<(), String> {
    {
        let mut map = state.model_overrides.lock().map_err(|e| e.to_string())?;
        map.insert(ov.id.clone(), ov);
    }
    state.save_model_overrides()?;
    let _ = crate::llama_swap::write_config_yaml(state);
    Ok(())
}

pub fn delete_local_model(state: &AppState, model_id: &str, file_path: &str) -> Result<(), String> {
    let path = PathBuf::from(file_path);
    if path.exists() {
        if path.is_dir() {
            fs::remove_dir_all(&path).map_err(|e| format!("Failed to delete folder: {}", e))?;
        } else {
            fs::remove_file(&path).map_err(|e| format!("Failed to delete file: {}", e))?;
        }
    }
    if let Ok(mut map) = state.model_overrides.lock() {
        map.remove(model_id);
    }
    let _ = state.save_model_overrides();
    let _ = crate::llama_swap::write_config_yaml(state);
    Ok(())
}

pub fn detect_existing_model_dirs(state: &AppState) -> Vec<DetectedModelDir> {
    let settings = state.settings.lock().map(|g| g.clone()).unwrap_or_default();
    let existing: HashSet<String> = std::iter::once(settings.models_dir.to_ascii_lowercase())
        .chain(
            settings
                .extra_model_dirs
                .iter()
                .map(|s| s.to_ascii_lowercase()),
        )
        .collect();

    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let local_app = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));

    let candidates = vec![
        ("Hugging Face Cache", home.join(".cache").join("huggingface").join("hub")),
        ("LM Studio Models", home.join(".lmstudio").join("models")),
        ("Lemonade Models", local_app.join("lemonade_server")),
        ("Ollama Models", home.join(".ollama").join("models")),
    ];

    candidates
        .into_iter()
        .map(|(label, path)| {
            let p_str = path.to_string_lossy().to_string();
            let already_added = existing.contains(&p_str.to_ascii_lowercase());
            DetectedModelDir {
                label: label.to_string(),
                exists: path.exists(),
                path: p_str,
                already_added,
            }
        })
        .collect()
}

#[derive(Deserialize)]
struct HfApiModel {
    id: String,
    author: Option<String>,
    downloads: Option<u64>,
    likes: Option<u64>,
    pipeline_tag: Option<String>,
    tags: Option<Vec<String>>,
    #[serde(rename = "lastModified")]
    last_modified: Option<String>,
    siblings: Option<Vec<HfSibling>>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
    size: Option<u64>,
}

pub async fn search_huggingface(
    state: &AppState,
    query: &str,
    format_filter: &str, // "gguf" | "onnx" | "whisper" | "all"
    sort: &str,          // "downloads" | "likes" | "lastModified"
    limit: u32,
) -> Result<Vec<HfModelSummary>, String> {
    let mut url = format!(
        "https://huggingface.co/api/models?limit={}&sort={}&direction=-1",
        limit.min(50),
        sort
    );
    if !query.trim().is_empty() {
        url.push_str(&format!("&search={}", urlencoding(query.trim())));
    }
    match format_filter {
        "gguf" => url.push_str("&filter=gguf"),
        "onnx" => url.push_str("&filter=onnx"),
        "whisper" => {
            if query.trim().is_empty() {
                url.push_str("&search=whisper%20ggml");
            }
        }
        _ => {}
    }

    let token = state
        .settings
        .lock()
        .ok()
        .map(|s| s.hf_token.clone())
        .unwrap_or_default();

    let mut req = state.http_client.get(&url);
    if !token.trim().is_empty() {
        req = req.bearer_auth(token.trim());
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Hugging Face search failed: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned {}", resp.status()));
    }

    let items: Vec<HfApiModel> = resp.json().await.map_err(|e| e.to_string())?;
    let summaries = items
        .into_iter()
        .map(|m| {
            let tags = m.tags.unwrap_or_default();
            let (inferred_backend, inferred_task) =
                infer_hf_backend_and_task(&m.id, m.pipeline_tag.as_deref(), &tags);
            let author = m.author.unwrap_or_else(|| {
                m.id.split('/').next().unwrap_or("community").to_string()
            });
            HfModelSummary {
                id: m.id,
                author,
                downloads: m.downloads.unwrap_or(0),
                likes: m.likes.unwrap_or(0),
                pipeline_tag: m.pipeline_tag,
                tags: tags.into_iter().take(12).collect(),
                last_modified: m.last_modified,
                inferred_backend,
                inferred_task,
            }
        })
        .collect();

    Ok(summaries)
}

pub async fn get_hf_model_detail(state: &AppState, repo_id: &str) -> Result<HfModelDetail, String> {
    let url = format!("https://huggingface.co/api/models/{}?blobs=true", repo_id);
    let token = state
        .settings
        .lock()
        .ok()
        .map(|s| s.hf_token.clone())
        .unwrap_or_default();

    let mut req = state.http_client.get(&url);
    if !token.trim().is_empty() {
        req = req.bearer_auth(token.trim());
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Failed to fetch model details: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned {}", resp.status()));
    }

    let m: HfApiModel = resp.json().await.map_err(|e| e.to_string())?;
    let tags = m.tags.unwrap_or_default();
    let (inferred_backend, inferred_task) =
        infer_hf_backend_and_task(&m.id, m.pipeline_tag.as_deref(), &tags);
    let author = m
        .author
        .unwrap_or_else(|| m.id.split('/').next().unwrap_or("community").to_string());

    let mut files: Vec<HfFileEntry> = m
        .siblings
        .unwrap_or_default()
        .into_iter()
        .filter(|s| {
            let lower = s.rfilename.to_ascii_lowercase();
            lower.ends_with(".gguf")
                || lower.ends_with(".onnx")
                || (lower.ends_with(".bin") && (lower.contains("ggml") || lower.contains("whisper")))
        })
        .map(|s| {
            let quant = extract_quantization(&s.rfilename);
            let recommended = quant
                .as_deref()
                .map(|q| q.eq_ignore_ascii_case("Q4_K_M") || q.eq_ignore_ascii_case("Q5_K_M"))
                .unwrap_or(false);
            HfFileEntry {
                rfilename: s.rfilename,
                size: s.size.unwrap_or(0),
                quantization: quant,
                recommended,
            }
        })
        .collect();

    files.sort_by(|a, b| {
        b.recommended
            .cmp(&a.recommended)
            .then_with(|| a.size.cmp(&b.size))
    });

    Ok(HfModelDetail {
        id: m.id,
        author,
        downloads: m.downloads.unwrap_or(0),
        likes: m.likes.unwrap_or(0),
        pipeline_tag: m.pipeline_tag,
        tags: tags.into_iter().take(16).collect(),
        inferred_backend,
        inferred_task,
        files,
    })
}

pub async fn download_hf_file(
    app: &AppHandle,
    state: &AppState,
    repo_id: &str,
    filename: &str,
    expected_size: u64,
) -> Result<String, String> {
    let (models_dir, hf_token) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.models_dir.clone(), s.hf_token.clone())
    };

    let safe_repo = repo_id.replace('/', "__");
    let dest_dir = PathBuf::from(&models_dir).join(&safe_repo);
    fs::create_dir_all(&dest_dir).map_err(|e| e.to_string())?;

    let leaf_name = Path::new(filename)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| filename.to_string());
    let dest_path = dest_dir.join(&leaf_name);
    let temp_path = dest_dir.join(format!("{}.part", leaf_name));

    let dl_id = format!("model:{}/{}", repo_id, filename);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    if let Ok(mut map) = state.active_downloads.lock() {
        map.insert(dl_id.clone(), cancel_flag.clone());
    }

    let url = format!("https://huggingface.co/{}/resolve/main/{}", repo_id, filename);
    let label = format!("{} ({})", leaf_name, repo_id);

    let res = download_file_stream(
        app,
        &state.http_client,
        &url,
        &temp_path,
        Some(&hf_token),
        &dl_id,
        "model",
        &label,
        0,
        expected_size,
        &cancel_flag,
    )
    .await;

    if let Ok(mut map) = state.active_downloads.lock() {
        map.remove(&dl_id);
    }

    match res {
        Ok(bytes) => {
            fs::rename(&temp_path, &dest_path)
                .map_err(|e| format!("Failed to finalize model file: {}", e))?;
            let _ = app.emit(
                "download-progress",
                DownloadProgressEvent {
                    id: dl_id,
                    kind: "model".to_string(),
                    label,
                    downloaded_bytes: bytes,
                    total_bytes: if expected_size > 0 { expected_size } else { bytes },
                    status: "done".to_string(),
                    error: None,
                },
            );
            let _ = crate::llama_swap::write_config_yaml(state);
            Ok(dest_path.to_string_lossy().to_string())
        }
        Err(err) => {
            let _ = fs::remove_file(&temp_path);
            let _ = app.emit(
                "download-progress",
                DownloadProgressEvent {
                    id: dl_id,
                    kind: "model".to_string(),
                    label,
                    downloaded_bytes: 0,
                    total_bytes: expected_size,
                    status: "error".to_string(),
                    error: Some(err.clone()),
                },
            );
            Err(err)
        }
    }
}

fn infer_gguf_backend_and_task(lower: &str) -> (&'static str, &'static str) {
    if lower.contains("flux") || lower.contains("sdxl") || lower.contains("sd3") || lower.contains("stable-diffusion") {
        ("stable-diffusion.cpp", "image")
    } else if lower.contains("embed") || lower.contains("bge-") || lower.contains("nomic-embed") || lower.contains("rerank") {
        ("llama.cpp", "embed")
    } else if lower.contains("vl") || lower.contains("vision") || lower.contains("llava") {
        ("llama.cpp", "vision")
    } else {
        ("llama.cpp", "chat")
    }
}

fn infer_hf_backend_and_task(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    tags: &[String],
) -> (String, String) {
    let id_lower = repo_id.to_ascii_lowercase();
    let has_onnx = tags.iter().any(|t| t.eq_ignore_ascii_case("onnx")) || id_lower.contains("onnx");
    let has_whisper = id_lower.contains("whisper")
        || tags.iter().any(|t| t.eq_ignore_ascii_case("whisper"));

    let backend = if has_whisper && !has_onnx {
        "whisper.cpp"
    } else if has_onnx {
        "onnxruntime-genai"
    } else if id_lower.contains("flux") || id_lower.contains("sdxl") || id_lower.contains("sd3") {
        "stable-diffusion.cpp"
    } else {
        "llama.cpp"
    };

    let task = match pipeline_tag {
        Some("automatic-speech-recognition") | Some("text-to-speech") | Some("audio-classification") => "audio",
        Some("text-to-image") | Some("image-to-image") => "image",
        Some("feature-extraction") | Some("sentence-similarity") => "embed",
        Some("image-text-to-text") => "vision",
        _ => {
            if has_whisper {
                "audio"
            } else {
                "chat"
            }
        }
    };

    (backend.to_string(), task.to_string())
}

fn extract_quantization(filename: &str) -> Option<String> {
    let re = Regex::new(r"(?i)(IQ[1-4]_[A-Z0-9]+|Q[2-8]_[0-9A-Z_]+|BF16|F16|F32)").ok()?;
    re.find(filename).map(|m| m.as_str().to_ascii_uppercase())
}

pub fn sanitize_model_id(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

fn dir_size(dir: &Path) -> u64 {
    WalkDir::new(dir)
        .max_depth(3)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(|e| e.metadata().map(|m| m.len()).unwrap_or(0))
        .sum()
}

fn urlencoding(input: &str) -> String {
    let mut encoded = String::new();
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(b as char);
            }
            b' ' => encoded.push_str("%20"),
            _ => encoded.push_str(&format!("%{:02X}", b)),
        }
    }
    encoded
}
