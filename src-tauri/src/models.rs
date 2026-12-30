use crate::backends::{download_file_stream, BACKEND_CATALOG};
use crate::state::{AppState, DownloadProgressEvent, ModelOverride};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use tauri::{AppHandle, Emitter};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct MmprojCandidate {
    pub path: String,
    pub file_name: String,
    pub size_bytes: u64,
}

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
    pub parallel_slots: Option<u32>,
    pub ctx_size: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub gpu_fit_mode: String,
    pub kv_cache_preset: Option<String>,
    pub mmproj_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rustingstrata: Option<crate::state::RustingStrataOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basalt: Option<crate::state::BasaltOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audiocpp: Option<crate::state::AudioCppOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_audio_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_audio_task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_audio_variant: Option<String>,
    pub detected_mmproj_path: Option<String>,
    pub detected_mmproj_size_bytes: u64,
    pub available_mmproj_files: Vec<MmprojCandidate>,
    pub gguf_meta: Option<crate::capabilities::GgufMemoryMeta>,
    pub extra_args: String,
    pub ttl_secs: Option<u32>,
    pub custom_cmd: Option<String>,
    pub concurrency: String,
    pub preload_on_start: bool,
    pub has_installed_backend: bool,
    pub routable: bool,
    pub backend_note: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfSearchFilters {
    /// "any" | "moe" | "dense"
    #[serde(default)]
    pub architecture_mode: Option<String>,
    /// Minimum parameter count in billions (e.g. 4.0)
    #[serde(default)]
    pub min_params_b: Option<f64>,
    /// Maximum parameter count in billions (e.g. 35.0)
    #[serde(default)]
    pub max_params_b: Option<f64>,
    /// Minimum context length in tokens (e.g. 32768, 131072)
    #[serde(default)]
    pub min_context: Option<u64>,
    /// Optional author/org filter (e.g. "unsloth", "bartowski")
    #[serde(default)]
    pub author: Option<String>,
    /// Exclude gated models
    #[serde(default)]
    pub hide_gated: bool,
    /// Only include models updated within the last N days
    #[serde(default)]
    pub updated_within_days: Option<u32>,
    /// Only include models with thinking / reasoning support
    #[serde(default)]
    pub require_thinking: bool,
    /// Only include models with tool-calling support
    #[serde(default)]
    pub require_tools: bool,
}

impl HfSearchFilters {
    fn has_post_filters(&self, format_filter: &str) -> bool {
        let is_gguf_scope = matches!(format_filter, "gguf" | "all");
        let arch_active = is_gguf_scope
            && matches!(
                self.architecture_mode.as_deref(),
                Some("moe") | Some("dense")
            );
        self.hide_gated
            || self.updated_within_days.is_some()
            || arch_active
            || (is_gguf_scope && self.min_context.is_some())
            || (is_gguf_scope && self.require_thinking)
            || (is_gguf_scope && self.require_tools)
    }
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
    #[serde(default)]
    pub gated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_moe: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default)]
    pub supports_thinking: bool,
    #[serde(default)]
    pub supports_tools: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfFileEntry {
    pub rfilename: String,
    pub size: u64,
    pub quantization: Option<String>,
    pub recommended: bool,
    /// "model" | "mmproj" | "auxiliary"
    pub file_role: String,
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
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub access_blocked: bool,
    pub gguf_meta: Option<crate::capabilities::GgufMemoryMeta>,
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

pub use crate::inventory::{invalidate, scan_local_models, Inventory};
pub fn save_model_override(state: &AppState, ov: ModelOverride) -> Result<(), String> {
    if ov.parallel_slots == Some(0) {
        return Err("Parallel slots must be positive".into());
    }
    let id = ov.id.clone();
    state.update(&state.model_overrides, "models.json", |map| {
        map.insert(ov.id.clone(), ov);
    })?;
    if let Ok(mut cache) = state.model_capabilities_cache.lock() {
        cache.remove(&id);
    }
    crate::llama_swap::write_config_yaml(state)?;
    Ok(())
}

fn deletion_target(model: &LocalModel, roots: &[PathBuf]) -> Result<PathBuf, String> {
    let path = Path::new(&model.file_path);
    let real = path.canonicalize().map_err(|e| e.to_string())?;
    let root = Path::new(&model.source_dir)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !real.starts_with(&root)
        || real == root
        || roots
            .iter()
            .filter_map(|r| r.canonicalize().ok())
            .any(|r| r.starts_with(&real))
        || path.is_symlink()
    {
        return Err("Refusing to delete a library root or linked model".into());
    }
    if model.format == "ONNX (Sherpa)" {
        if path.join(".tonic-managed").is_file() {
            verify_bundle(path)?;
            return Ok(path.to_owned());
        }
        for entry in fs::read_dir(path).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if !entry.file_type().map_err(|e| e.to_string())?.is_file()
                || !(name == ".tonic-managed" || name == "tokens.txt" || name.ends_with(".onnx"))
            {
                return Err(format!(
                    "Folder contains other files ({name}). Manage it in Explorer instead."
                ));
            }
        }
    } else if model.format == "Safetensors (audio.cpp)" {
        if path.join(".tonic-managed").is_file() {
            verify_bundle(path)?;
            return Ok(path.to_owned());
        }
        for entry in WalkDir::new(path).min_depth(1).max_depth(3) {
            let entry = entry.map_err(|e| e.to_string())?;
            if entry.file_type().is_dir() {
                continue;
            }
            if !entry.file_type().is_file() {
                return Err(
                    "Folder contains links or special files. Manage it in Explorer instead.".into(),
                );
            }
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let allowed = name == ".tonic-managed"
                || name == ".gitattributes"
                || name.ends_with(".safetensors")
                || name.ends_with(".json")
                || name.ends_with(".yaml")
                || name.ends_with(".yml")
                || name.ends_with(".txt")
                || name.ends_with(".md")
                || name.ends_with(".model")
                || name.ends_with(".tiktoken")
                || name.ends_with(".bin");
            if !allowed {
                return Err(format!(
                    "Folder contains other files ({name}). Manage it in Explorer instead."
                ));
            }
        }
    } else if !real.is_file() {
        return Err("Expected a model file".into());
    }
    Ok(path.to_owned())
}
pub fn delete_local_model(state: &AppState, model_id: &str, file_path: &str) -> Result<(), String> {
    invalidate(state);
    let model = scan_local_models(state)
        .into_iter()
        .find(|m| m.id == model_id && m.file_path == file_path)
        .ok_or("Model changed. Refresh the library before deleting.")?;
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let roots = std::iter::once(settings.models_dir)
        .chain(settings.extra_model_dirs)
        .filter(|r| !r.trim().is_empty())
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let path = deletion_target(&model, &roots)?;
    let parts = if model.format == "GGUF" || model.format == "Basalt" {
        crate::inventory::model_parts(
            &path,
            &path
                .file_name()
                .ok_or("Missing model filename")?
                .to_string_lossy(),
        )
        .ok_or("Invalid split model")?
    } else {
        vec![path.clone()]
    };
    let mut reservations = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        let real = part.canonicalize().map_err(|e| e.to_string())?;
        if part.is_symlink()
            || real.parent() != path.canonicalize().map_err(|e| e.to_string())?.parent()
            || (parts.len() > 1 && !real.is_file())
        {
            return Err("Model part changed. Refresh the library before deleting.".into());
        }
        reservations.push(
            state
                .active_downloads
                .reserve(&format!("delete:{model_id}:{index}"), &real)?,
        );
    }
    trash::delete_all(&parts)
        .map_err(|e| format!("Cannot move {} to the Recycle Bin: {e}", path.display()))?;
    invalidate(state);
    state.update(&state.model_overrides, "models.json", |map| {
        map.remove(model_id);
    })?;
    crate::llama_swap::write_config_yaml(state)?;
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
        (
            "Hugging Face Cache",
            home.join(".cache").join("huggingface").join("hub"),
        ),
        ("LM Studio Models", home.join(".lmstudio").join("models")),
        ("Lemonade Models", local_app.join("lemonade_server")),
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
    library_name: Option<String>,
    tags: Option<Vec<String>>,
    #[serde(rename = "lastModified")]
    last_modified: Option<String>,
    gated: Option<serde_json::Value>,
    siblings: Option<Vec<HfSibling>>,
    gguf: Option<serde_json::Value>,
    config: Option<serde_json::Value>,
}

fn parse_hf_gated(value: Option<&serde_json::Value>) -> bool {
    match value {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("false")
        }
        _ => false,
    }
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
    size: Option<u64>,
}

pub async fn search_huggingface(
    state: &AppState,
    query: &str,
    format_filter: &str, // "gguf" | "audiocpp" | "onnx" | "whisper" | "all"
    sort: &str,          // "downloads" | "likes" | "lastModified" | "trendingScore"
    limit: u32,
    task_filter: Option<&str>, // "all" | "chat" | "vision" | "stt" | "audio" | "image" | "embed"
    filters: Option<&HfSearchFilters>,
) -> Result<Vec<HfModelSummary>, String> {
    let format_filter = match format_filter.trim() {
        "audio.cpp" | "audio-cpp" | "audiocpp" => "audiocpp",
        other => other,
    };
    let active_filters = filters.cloned().unwrap_or_default();
    let effective_sort = if format_filter == "whisper" && sort == "downloads" {
        "likes"
    } else {
        sort
    };
    let fetch_limit =
        if active_filters.has_post_filters(format_filter) || format_filter == "whisper" {
            limit.saturating_mul(3).clamp(48, 100)
        } else {
            limit.min(100)
        };
    let expand_gguf = matches!(format_filter, "gguf" | "all");
    let url = build_hf_search_url(
        query,
        format_filter,
        effective_sort,
        fetch_limit,
        task_filter,
        &active_filters,
        expand_gguf,
    );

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
        let code = resp.status();
        return Err(match code.as_u16() {
            401 | 403 => format!(
                "Hugging Face authentication failed ({}). Check your HF token in Settings.",
                code
            ),
            429 => "Hugging Face API rate limit reached (429). Wait a moment or add an HF token in Settings.".to_string(),
            _ => format!("Hugging Face API returned {}", code),
        });
    }

    let now = chrono::Utc::now();
    let items: Vec<HfApiModel> = resp.json().await.map_err(|e| e.to_string())?;
    let mut summaries: Vec<HfModelSummary> = items
        .into_iter()
        .map(|m| {
            let tags = m.tags.unwrap_or_default();
            let arch =
                extract_hf_architecture(m.gguf.as_ref(), m.config.as_ref()).map(str::to_string);
            let (inferred_backend, inferred_task) = infer_hf_backend_and_task_with_meta(
                &m.id,
                m.pipeline_tag.as_deref(),
                m.library_name.as_deref(),
                &tags,
                arch.as_deref(),
                None,
            );
            let author = m
                .author
                .unwrap_or_else(|| m.id.split('/').next().unwrap_or("community").to_string());
            let gated = parse_hf_gated(m.gated.as_ref());
            let is_moe = classify_hf_moe(&m.id, arch.as_deref(), &tags);
            let total_params = m
                .gguf
                .as_ref()
                .and_then(|v| v.get("total"))
                .and_then(|v| v.as_u64());
            let context_length = m
                .gguf
                .as_ref()
                .and_then(|v| v.get("context_length"))
                .and_then(|v| v.as_u64());
            let supports_thinking = detect_hf_thinking(&m.id, &tags, m.gguf.as_ref());
            let supports_tools = detect_hf_tools(&tags, m.gguf.as_ref());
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
                gated,
                architecture: arch,
                is_moe,
                total_params,
                context_length,
                supports_thinking,
                supports_tools,
            }
        })
        .filter(|s| {
            if format_filter == "whisper" && s.inferred_backend != "whisper.cpp" {
                return false;
            }
            matches_hf_filters(s, &active_filters, format_filter, now)
        })
        .collect();

    if format_filter == "whisper"
        && active_filters
            .author
            .as_deref()
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(|a| a.eq_ignore_ascii_case("ggerganov"))
            .unwrap_or(true)
        && should_include_official_whisper_repo(query)
        && !summaries
            .iter()
            .any(|s| s.id.eq_ignore_ascii_case("ggerganov/whisper.cpp"))
    {
        let mut official_req = state
            .http_client
            .get("https://huggingface.co/api/models/ggerganov/whisper.cpp");
        if !token.trim().is_empty() {
            official_req = official_req.bearer_auth(token.trim());
        }
        if let Ok(official_resp) = official_req.send().await {
            if official_resp.status().is_success() {
                if let Ok(m) = official_resp.json::<HfApiModel>().await {
                    let tags = m.tags.unwrap_or_default();
                    let arch = extract_hf_architecture(m.gguf.as_ref(), m.config.as_ref())
                        .map(str::to_string);
                    let sibling_names: Option<Vec<&str>> = m
                        .siblings
                        .as_ref()
                        .map(|s| s.iter().map(|f| f.rfilename.as_str()).collect());
                    let (inferred_backend, inferred_task) = infer_hf_backend_and_task_with_meta(
                        &m.id,
                        m.pipeline_tag.as_deref(),
                        m.library_name.as_deref(),
                        &tags,
                        arch.as_deref(),
                        sibling_names.as_deref(),
                    );
                    let author = m.author.unwrap_or_else(|| {
                        m.id.split('/').next().unwrap_or("ggerganov").to_string()
                    });
                    let gated = parse_hf_gated(m.gated.as_ref());
                    let official_summary = HfModelSummary {
                        id: m.id,
                        author,
                        downloads: m.downloads.unwrap_or(0),
                        likes: m.likes.unwrap_or(0),
                        pipeline_tag: m.pipeline_tag,
                        tags: tags.into_iter().take(12).collect(),
                        last_modified: m.last_modified,
                        inferred_backend,
                        inferred_task,
                        gated,
                        architecture: arch,
                        is_moe: None,
                        total_params: None,
                        context_length: None,
                        supports_thinking: false,
                        supports_tools: false,
                    };
                    if matches_hf_filters(&official_summary, &active_filters, format_filter, now) {
                        summaries.insert(0, official_summary);
                    }
                }
            }
        }
    }

    summaries.truncate(limit.min(100) as usize);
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
        let code = resp.status();
        return Err(match code.as_u16() {
            401 | 403 => format!(
                "Access denied ({}). This repository may be gated or private — accept its license on Hugging Face and add an HF token in Settings.",
                code
            ),
            404 => format!("Repository '{}' was not found on Hugging Face (404).", repo_id),
            429 => "Hugging Face API rate limit reached (429). Wait a moment or add an HF token in Settings.".to_string(),
            _ => format!("Hugging Face API returned {}", code),
        });
    }

    let m: HfApiModel = resp.json().await.map_err(|e| e.to_string())?;
    let tags = m.tags.unwrap_or_default();
    let arch = extract_hf_architecture(m.gguf.as_ref(), m.config.as_ref());
    let sibling_names: Option<Vec<&str>> = m
        .siblings
        .as_ref()
        .map(|s| s.iter().map(|f| f.rfilename.as_str()).collect());
    let (inferred_backend, inferred_task) = infer_hf_backend_and_task_with_meta(
        &m.id,
        m.pipeline_tag.as_deref(),
        m.library_name.as_deref(),
        &tags,
        arch,
        sibling_names.as_deref(),
    );
    let author = m
        .author
        .unwrap_or_else(|| m.id.split('/').next().unwrap_or("community").to_string());

    let raw_siblings = m.siblings.unwrap_or_default();
    let mut files: Vec<HfFileEntry> = raw_siblings
        .iter()
        .filter(|s| is_downloadable_hf_file(&s.rfilename, &inferred_backend))
        .map(|s| {
            let file_role = classify_hf_file_role(&s.rfilename).to_string();
            let quant = extract_quantization(&s.rfilename);
            let recommended = file_role == "model"
                && quant
                    .as_deref()
                    .map(|q| q.eq_ignore_ascii_case("Q4_K_M") || q.eq_ignore_ascii_case("Q5_K_M"))
                    .unwrap_or(false);
            HfFileEntry {
                rfilename: s.rfilename.clone(),
                size: s.size.unwrap_or(0),
                quantization: quant,
                recommended,
                file_role,
            }
        })
        .collect();

    if files.is_empty() && inferred_backend == "audio.cpp" {
        let bundle_items: Vec<&HfSibling> = raw_siblings
            .iter()
            .filter(|s| is_audiocpp_safetensors_bundle_file(&s.rfilename))
            .collect();
        let has_config = bundle_items.iter().any(|s| {
            let l = s.rfilename.to_ascii_lowercase();
            l == "config.json"
                || l.ends_with(".json")
                || l.ends_with(".yaml")
                || l.ends_with(".yml")
        });
        let has_weights = bundle_items
            .iter()
            .any(|s| s.rfilename.to_ascii_lowercase().ends_with(".safetensors"));
        if has_config && has_weights {
            let total_size: u64 = bundle_items.iter().map(|s| s.size.unwrap_or(0)).sum();
            files.push(HfFileEntry {
                rfilename: "__hf_bundle__".to_string(),
                size: total_size,
                quantization: Some("Safetensors".to_string()),
                recommended: true,
                file_role: "bundle".to_string(),
            });
        }
    }

    files.sort_by(|a, b| {
        let role_rank = |r: &str| match r {
            "model" => 0u8,
            "mmproj" => 1u8,
            _ => 2u8,
        };
        role_rank(&a.file_role)
            .cmp(&role_rank(&b.file_role))
            .then_with(|| b.recommended.cmp(&a.recommended))
            .then_with(|| a.size.cmp(&b.size))
    });

    let gated = parse_hf_gated(m.gated.as_ref());
    let probe = probe_hf_gguf_meta(
        &state.http_client,
        &m.id,
        &token,
        gated,
        &files,
        m.gguf.as_ref(),
        m.config.as_ref(),
    )
    .await;

    Ok(HfModelDetail {
        id: m.id,
        author,
        downloads: m.downloads.unwrap_or(0),
        likes: m.likes.unwrap_or(0),
        pipeline_tag: m.pipeline_tag,
        tags: tags.into_iter().take(16).collect(),
        inferred_backend,
        inferred_task,
        gated,
        access_blocked: probe.access_blocked,
        gguf_meta: probe.meta,
        files,
    })
}

fn classify_hf_file_role(rfilename: &str) -> &'static str {
    let path_lower = rfilename.replace('\\', "/").to_ascii_lowercase();
    let leaf = path_lower.rsplit('/').next().unwrap_or(&path_lower);
    let in_aux_dir = path_lower.starts_with("mtp/")
        || path_lower.contains("/mtp/")
        || path_lower.starts_with("draft/")
        || path_lower.contains("/draft/");
    if leaf.contains("mmproj") || leaf.contains("projector") {
        "mmproj"
    } else if in_aux_dir
        || leaf.contains("imatrix")
        || leaf.contains("-lora")
        || leaf.contains("_lora")
        || leaf.starts_with("lora")
        || leaf.contains("adapter")
        || leaf.contains("dflash")
        || leaf.contains("-mtp")
        || leaf.contains("_mtp")
        || leaf.starts_with("mtp")
        || leaf.contains("eagle")
        || leaf.contains("medusa")
        || leaf.contains("draft")
    {
        "auxiliary"
    } else {
        "model"
    }
}

fn is_secondary_gguf_shard(rfilename: &str) -> bool {
    let lower = rfilename.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("-of-") {
        let prefix = &lower[..pos];
        if let Some(dash) = prefix.rfind('-') {
            let shard_str = &prefix[dash + 1..];
            if shard_str.len() == 5 && shard_str.chars().all(|c| c.is_ascii_digit()) {
                return shard_str != "00001";
            }
        }
    }
    false
}

struct HfGgufProbeResult {
    meta: Option<crate::capabilities::GgufMemoryMeta>,
    access_blocked: bool,
}

async fn probe_hf_gguf_meta(
    client: &reqwest::Client,
    repo_id: &str,
    hf_token: &str,
    gated: bool,
    files: &[HfFileEntry],
    hf_gguf_json: Option<&serde_json::Value>,
    hf_config_json: Option<&serde_json::Value>,
) -> HfGgufProbeResult {
    // Pick a representative runnable GGUF file (prefer recommended, unsplit/first shard, larger size).
    let sample_file = files
        .iter()
        .filter(|f| {
            f.file_role == "model"
                && f.rfilename.to_ascii_lowercase().ends_with(".gguf")
                && !is_secondary_gguf_shard(&f.rfilename)
        })
        .min_by_key(|f| (!f.recommended, std::cmp::Reverse(f.size)));

    let mut access_blocked = false;
    let mut parsed = if let Some(file) = sample_file {
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, file.rfilename
        );
        let mut req = client
            .get(&url)
            .header(reqwest::header::RANGE, "bytes=0-524287")
            .timeout(std::time::Duration::from_secs(4));
        if !hf_token.trim().is_empty() {
            req = req.bearer_auth(hf_token.trim());
        }
        match req.send().await {
            Ok(mut resp) if resp.status().is_success() => {
                // Some hosts ignore Range. Never buffer an entire weight file for a preview.
                let mut header = Vec::new();
                while header.len() < 524288 {
                    let Ok(Some(chunk)) = resp.chunk().await else {
                        break;
                    };
                    header.extend_from_slice(&chunk[..chunk.len().min(524288 - header.len())]);
                }
                crate::capabilities::read_gguf_memory_meta_from_bytes(&header)
            }
            Ok(resp) if matches!(resp.status().as_u16(), 401 | 403) => {
                access_blocked = true;
                None
            }
            _ => {
                if gated && hf_token.trim().is_empty() {
                    access_blocked = true;
                }
                None
            }
        }
    } else {
        if gated && hf_token.trim().is_empty() {
            access_blocked = true;
        }
        None
    };

    if access_blocked {
        return HfGgufProbeResult {
            meta: None,
            access_blocked: true,
        };
    }

    // Merge fallback metadata from Hugging Face API `gguf` / `config` fields if Range probe missed anything.
    let api_arch = extract_hf_architecture(hf_gguf_json, hf_config_json).map(str::to_string);
    let api_total = hf_gguf_json
        .and_then(|v| v.get("total"))
        .and_then(|v| v.as_u64());
    let api_ctx = hf_gguf_json
        .and_then(|v| v.get("context_length"))
        .and_then(|v| v.as_u64());

    if let Some(ref mut meta) = parsed {
        if meta.architecture.is_none() {
            meta.architecture = api_arch;
        }
        if meta.total_params.is_none() {
            meta.total_params = api_total;
        }
        if meta.context_length.is_none() {
            meta.context_length = api_ctx;
        }
        return HfGgufProbeResult {
            meta: Some(meta.clone()),
            access_blocked: false,
        };
    }

    if api_arch.is_some() || api_total.is_some() || api_ctx.is_some() {
        return HfGgufProbeResult {
            meta: Some(crate::capabilities::GgufMemoryMeta {
                architecture: api_arch,
                context_length: api_ctx,
                total_params: api_total,
                ..Default::default()
            }),
            access_blocked: false,
        };
    }

    HfGgufProbeResult {
        meta: None,
        access_blocked: false,
    }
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

    let valid = |p: &str| {
        !p.is_empty()
            && !p.ends_with(['.', ' '])
            && !p.contains(['\\', ':'])
            && p != "."
            && p != ".."
            && !p.to_ascii_lowercase().starts_with(".tonic-")
    };
    if models_dir.trim().is_empty()
        || !repo_id.split('/').all(valid)
        || !filename.split('/').all(valid)
    {
        return Err("Invalid model path".into());
    }
    let root = PathBuf::from(models_dir);
    let dest_path = root.join(repo_id.replace('/', "__")).join(filename);
    let dest_dir = dest_path.parent().ok_or("Missing destination")?.to_owned();
    fs::create_dir_all(&dest_dir).map_err(|e| e.to_string())?;
    let real = dest_dir.canonicalize().map_err(|e| e.to_string())?;
    if !real.starts_with(root.canonicalize().map_err(|e| e.to_string())?) {
        return Err("Invalid model directory".into());
    }
    let leaf_name = filename.rsplit('/').next().unwrap().to_string();
    let target = match strip_archive_ext(&leaf_name) {
        Some(stem) if valid(&stem) => real.join(stem),
        Some(_) => return Err("Invalid archive name".into()),
        None => real.join(&leaf_name),
    };
    let dl_id = format!("model:{repo_id}/{filename}");
    let job = state.active_downloads.reserve(&dl_id, &target)?;
    let workspace = tempfile::Builder::new()
        .prefix(".tonic-")
        .tempdir_in(&dest_dir)
        .map_err(|e| e.to_string())?;
    let temp_path = workspace.path().join(&leaf_name);
    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo_id, filename
    );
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
        &job.token,
        expected_size,
    )
    .await;

    match res {
        Ok(bytes) => {
            if job.token.is_cancelled() {
                return Err("Download cancelled".into());
            }
            let final_path = if let Some(archive_stem) = strip_archive_ext(&leaf_name) {
                let archive_size = bytes;
                let _ = app.emit(
                    "download-progress",
                    DownloadProgressEvent {
                        id: dl_id.clone(),
                        kind: "model".to_string(),
                        label: label.clone(),
                        downloaded_bytes: 0,
                        total_bytes: archive_size,
                        status: "extracting".to_string(),
                        error: None,
                    },
                );

                let archive_path = temp_path.clone();
                let token = job.token.clone();
                let extract_parent = dest_dir.clone();
                let extract_app = app.clone();
                let extract_dl_id = dl_id.clone();
                let extract_label = label.clone();
                let extracted = tokio::task::spawn_blocking(move || {
                    extract_model_archive(
                        &token,
                        &archive_path,
                        &extract_parent,
                        &archive_stem,
                        |done, total| {
                            let _ = extract_app.emit(
                                "download-progress",
                                DownloadProgressEvent {
                                    id: extract_dl_id.clone(),
                                    kind: "model".to_string(),
                                    label: extract_label.clone(),
                                    downloaded_bytes: done,
                                    total_bytes: total,
                                    status: "extracting".to_string(),
                                    error: None,
                                },
                            );
                        },
                    )
                })
                .await
                .map_err(|e| format!("Archive extraction task failed: {}", e))?;

                extracted?
            } else {
                fs::rename(&temp_path, &dest_path).map_err(|e| e.to_string())?;
                dest_path
            };
            invalidate(state);
            crate::llama_swap::sync_config(state).await?;

            let _ = app.emit(
                "download-progress",
                DownloadProgressEvent {
                    id: dl_id,
                    kind: "model".to_string(),
                    label,
                    downloaded_bytes: bytes,
                    total_bytes: if expected_size > 0 {
                        expected_size
                    } else {
                        bytes
                    },
                    status: "done".to_string(),
                    error: None,
                },
            );

            Ok(final_path.to_string_lossy().to_string())
        }
        Err(err) => Err(err),
    }
}

pub fn is_audiocpp_safetensors_bundle_file(rfilename: &str) -> bool {
    let norm = rfilename.replace('\\', "/");
    if norm.starts_with('.') || norm.contains("/.") {
        return false;
    }
    let lower = norm.to_ascii_lowercase();
    let leaf = lower.rsplit('/').next().unwrap_or(&lower);
    if leaf.starts_with("readme")
        || leaf.starts_with("license")
        || leaf.starts_with("notice")
        || leaf.ends_with(".md")
        || leaf.ends_with(".png")
        || leaf.ends_with(".jpg")
        || leaf.ends_with(".jpeg")
        || leaf.ends_with(".webp")
        || leaf.ends_with(".wav")
        || leaf.ends_with(".mp3")
        || leaf.ends_with(".flac")
    {
        return false;
    }
    lower.ends_with(".safetensors")
        || lower.ends_with(".json")
        || lower.ends_with(".yaml")
        || lower.ends_with(".yml")
        || lower.ends_with(".txt")
        || lower.ends_with(".model")
        || lower.ends_with(".tiktoken")
}

pub async fn download_hf_repo_bundle(
    app: &AppHandle,
    state: &AppState,
    repo_id: &str,
) -> Result<String, String> {
    let (models_dir, hf_token) = {
        let s = state.settings.lock().map_err(|e| e.to_string())?;
        (s.models_dir.clone(), s.hf_token.clone())
    };
    let valid = |p: &str| {
        !p.is_empty()
            && !p.ends_with(['.', ' '])
            && !p.contains(['\\', ':'])
            && p != "."
            && p != ".."
            && !p.to_ascii_lowercase().starts_with(".tonic-")
    };
    if models_dir.trim().is_empty() || !repo_id.split('/').all(valid) {
        return Err("Invalid model repository path".into());
    }

    let url = format!("https://huggingface.co/api/models/{}?blobs=true", repo_id);
    let mut req = state.http_client.get(&url);
    if !hf_token.trim().is_empty() {
        req = req.bearer_auth(hf_token.trim());
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Failed to fetch repository file list: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned {}", resp.status()));
    }
    let meta: HfApiModel = resp.json().await.map_err(|e| e.to_string())?;
    let files: Vec<HfSibling> = meta
        .siblings
        .unwrap_or_default()
        .into_iter()
        .filter(|s| {
            is_audiocpp_safetensors_bundle_file(&s.rfilename) && s.rfilename.split('/').all(valid)
        })
        .collect();
    let has_config = files.iter().any(|f| {
        let l = f.rfilename.to_ascii_lowercase();
        l == "config.json" || l.ends_with(".json") || l.ends_with(".yaml") || l.ends_with(".yml")
    });
    if !has_config
        || !files
            .iter()
            .any(|f| f.rfilename.to_ascii_lowercase().ends_with(".safetensors"))
    {
        return Err("Repository does not contain a runnable Safetensors audio.cpp bundle.".into());
    }

    let root = PathBuf::from(&models_dir);
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let real_root = root.canonicalize().map_err(|e| e.to_string())?;
    let folder_name = repo_id
        .rsplit('/')
        .next()
        .filter(|s| valid(s))
        .map(str::to_string)
        .unwrap_or_else(|| repo_id.replace('/', "__"));
    let final_dir = real_root.join(&folder_name);
    if !final_dir.starts_with(&real_root) {
        return Err("Invalid destination directory".into());
    }

    let dl_id = format!("model:{repo_id}/__hf_bundle__");
    let job = state.active_downloads.reserve(&dl_id, &final_dir)?;
    if final_dir.try_exists().map_err(|e| e.to_string())? {
        verify_bundle(&final_dir)?;
    }

    let workspace = tempfile::Builder::new()
        .prefix(".tonic-")
        .tempdir_in(&real_root)
        .map_err(|e| e.to_string())?;
    let stage_dir = workspace.path().join("bundle");
    fs::create_dir_all(&stage_dir).map_err(|e| e.to_string())?;

    let total_bytes: u64 = files.iter().map(|f| f.size.unwrap_or(0)).sum();
    let label = format!("{} (Safetensors bundle)", repo_id);
    let mut completed_bytes: u64 = 0;

    for sibling in &files {
        if job.token.is_cancelled() {
            return Err("Download cancelled".into());
        }
        let dest = stage_dir.join(&sibling.rfilename);
        let file_url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, sibling.rfilename
        );
        let expected = sibling.size.unwrap_or(0);
        let written = download_file_stream(
            app,
            &state.http_client,
            &file_url,
            &dest,
            Some(&hf_token),
            &dl_id,
            "model",
            &label,
            completed_bytes,
            total_bytes,
            &job.token,
            expected,
        )
        .await?;
        completed_bytes = completed_bytes.saturating_add(written);
    }

    if job.token.is_cancelled() {
        return Err("Download cancelled".into());
    }
    let stage_for_commit = stage_dir.clone();
    let final_for_commit = final_dir.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let _workspace = workspace;
        let manifest =
            serde_json::to_vec(&bundle_files(&stage_for_commit)?).map_err(|e| e.to_string())?;
        fs::write(stage_for_commit.join(".tonic-managed"), manifest).map_err(|e| e.to_string())?;
        crate::persistence::activate(&stage_for_commit, &final_for_commit, || Ok(()))
    })
    .await
    .map_err(|e| format!("Bundle activation task failed: {}", e))??;

    invalidate(state);
    crate::llama_swap::sync_config(state).await?;

    let _ = app.emit(
        "download-progress",
        DownloadProgressEvent {
            id: dl_id,
            kind: "model".to_string(),
            label,
            downloaded_bytes: completed_bytes,
            total_bytes: if total_bytes > 0 {
                total_bytes
            } else {
                completed_bytes
            },
            status: "done".to_string(),
            error: None,
        },
    );

    Ok(final_dir.to_string_lossy().to_string())
}

pub(crate) fn compute_model_routability(
    state: &AppState,
    backend_id: &str,
    has_installed_backend: bool,
    custom_cmd: Option<&str>,
) -> (bool, Option<String>) {
    if custom_cmd.map(|s| !s.trim().is_empty()).unwrap_or(false) {
        return (true, None);
    }

    if let Ok(customs) = state.custom_backends.lock() {
        if customs.iter().any(|c| c.id == backend_id) {
            return (has_installed_backend, None);
        }
    }

    if let Some(spec) = BACKEND_CATALOG.iter().find(|b| b.id == backend_id) {
        return (
            spec.routable && has_installed_backend,
            spec.runtime_note.map(|s| s.to_string()),
        );
    }

    (false, None)
}

pub async fn test_hf_token(state: &AppState, token: &str) -> Result<String, String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err("Enter a Hugging Face token first.".to_string());
    }
    let resp = state
        .http_client
        .get("https://huggingface.co/api/whoami-v2")
        .bearer_auth(trimmed)
        .timeout(std::time::Duration::from_secs(12))
        .send()
        .await
        .map_err(|e| format!("Network error contacting Hugging Face: {}", e))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Token rejected by Hugging Face (HTTP {}).",
            resp.status().as_u16()
        ));
    }

    let json: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid response from Hugging Face: {}", e))?;
    let name = json
        .get("name")
        .and_then(|v| v.as_str())
        .or_else(|| json.get("fullname").and_then(|v| v.as_str()))
        .unwrap_or("authenticated user");

    Ok(format!("Valid token for {}", name))
}

pub(crate) fn infer_gguf_backend_and_task(lower: &str) -> (&'static str, &'static str) {
    if lower.contains("flux")
        || lower.contains("sdxl")
        || lower.contains("sd3")
        || lower.contains("stable-diffusion")
    {
        ("stable-diffusion.cpp", "image")
    } else if lower.contains("embed")
        || lower.contains("bge-")
        || lower.contains("nomic-embed")
        || lower.contains("rerank")
    {
        ("llama.cpp", "embed")
    } else if lower.contains("vl") || lower.contains("vision") || lower.contains("llava") {
        ("llama.cpp", "vision")
    } else {
        ("llama.cpp", "chat")
    }
}

fn format_hf_param_b(value_b: f64) -> Option<String> {
    if !value_b.is_finite() || value_b <= 0.0 {
        return None;
    }
    let rounded = (value_b * 10.0).round() / 10.0;
    if (rounded - rounded.round()).abs() < 1e-6 {
        Some(format!("{}B", rounded.round() as u64))
    } else {
        Some(format!("{:.1}B", rounded))
    }
}

fn build_hf_num_parameters(min_b: Option<f64>, max_b: Option<f64>) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(min_str) = min_b.and_then(format_hf_param_b) {
        parts.push(format!("min:{}", min_str));
    }
    if let Some(max_str) = max_b.and_then(format_hf_param_b) {
        parts.push(format!("max:{}", max_str));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(","))
    }
}

fn build_hf_search_url(
    query: &str,
    format_filter: &str,
    effective_sort: &str,
    fetch_limit: u32,
    task_filter: Option<&str>,
    filters: &HfSearchFilters,
    expand_gguf: bool,
) -> String {
    let mut url = format!(
        "https://huggingface.co/api/models?limit={}&sort={}&direction=-1&expand[]=author&expand[]=downloads&expand[]=likes&expand[]=pipeline_tag&expand[]=library_name&expand[]=tags&expand[]=lastModified&expand[]=gated",
        fetch_limit.min(100),
        effective_sort
    );
    if expand_gguf {
        url.push_str("&expand[]=gguf");
    }
    if let Some(search_term) = build_hf_search_query(query, format_filter) {
        url.push_str(&format!("&search={}", urlencoding(&search_term)));
    }
    match format_filter {
        "gguf" => url.push_str("&filter=gguf"),
        "onnx" => url.push_str("&filter=onnx"),
        "audiocpp" => url.push_str("&author=audio-cpp"),
        _ => {}
    }
    if format_filter != "audiocpp" {
        if let Some(author) = filters
            .author
            .as_deref()
            .map(str::trim)
            .filter(|a| !a.is_empty())
        {
            url.push_str(&format!("&author={}", urlencoding(author)));
        }
    }
    if matches!(format_filter, "gguf" | "all") {
        if let Some(num_params) =
            build_hf_num_parameters(filters.min_params_b, filters.max_params_b)
        {
            url.push_str(&format!("&num_parameters={}", urlencoding(&num_params)));
        }
    }
    if let Some(pipeline_tag) = hf_pipeline_tag_for_task(task_filter, format_filter) {
        url.push_str(&format!("&pipeline_tag={}", pipeline_tag));
    }
    url
}

fn classify_hf_moe(repo_id: &str, architecture: Option<&str>, tags: &[String]) -> Option<bool> {
    if let Some(arch) = architecture {
        let a = arch.trim().to_ascii_lowercase();
        if !a.is_empty() {
            let is_known_moe_arch = a.contains("moe")
                || a.ends_with("exp")
                || matches!(
                    a.as_str(),
                    "deepseek2"
                        | "deepseek_v2"
                        | "deepseek_v3"
                        | "mixtral"
                        | "dbrx"
                        | "arctic"
                        | "grok"
                        | "gptoss"
                        | "gpt_oss"
                        | "dots1"
                        | "llama4"
                        | "minimax_m2"
                );
            if is_known_moe_arch {
                return Some(true);
            }
        }
    }

    if tags.iter().any(|t| {
        let tl = t.to_ascii_lowercase();
        tl == "moe" || tl == "mixture-of-experts"
    }) {
        return Some(true);
    }

    static MOE_NAME_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = MOE_NAME_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[-_./])(?:a\d+(?:\.\d+)?b|\d+x\d+(?:\.\d+)?[bm]|moe)(?:$|[-_./])")
            .expect("valid MoE regex")
    });
    if re.is_match(repo_id) {
        return Some(true);
    }

    if architecture.map(|a| !a.trim().is_empty()).unwrap_or(false) {
        Some(false)
    } else {
        None
    }
}

fn detect_hf_thinking(repo_id: &str, tags: &[String], gguf: Option<&serde_json::Value>) -> bool {
    if let Some(tpl) = gguf
        .and_then(|v| v.get("chat_template"))
        .and_then(|v| v.as_str())
    {
        let lower = tpl.to_ascii_lowercase();
        if lower.contains("<think>")
            || lower.contains("enable_thinking")
            || lower.contains("reasoning_content")
            || lower.contains("render_reasoning")
            || lower.contains("<|thought|>")
        {
            return true;
        }
    }
    if tags.iter().any(|t| {
        let tl = t.to_ascii_lowercase();
        tl == "thinking" || tl == "reasoning" || tl == "deepseek-r1"
    }) {
        return true;
    }
    let id_lower = repo_id.to_ascii_lowercase();
    id_lower.contains("-r1")
        || id_lower.contains("qwq")
        || id_lower.contains("thinking")
        || id_lower.contains("reasoning")
}

fn detect_hf_tools(tags: &[String], gguf: Option<&serde_json::Value>) -> bool {
    if let Some(tpl) = gguf
        .and_then(|v| v.get("chat_template"))
        .and_then(|v| v.as_str())
    {
        let lower = tpl.to_ascii_lowercase();
        if lower.contains("tool_call")
            || lower.contains("tool_calls")
            || lower.contains("render_tools")
            || (lower.contains("tools") && lower.contains("function"))
        {
            return true;
        }
    }
    tags.iter().any(|t| {
        let tl = t.to_ascii_lowercase();
        tl == "tool-use" || tl == "function-calling" || tl == "tools"
    })
}

fn matches_hf_filters(
    summary: &HfModelSummary,
    filters: &HfSearchFilters,
    format_filter: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> bool {
    if filters.hide_gated && summary.gated {
        return false;
    }
    if let Some(days) = filters.updated_within_days {
        if days > 0 {
            let Some(modified_str) = summary.last_modified.as_deref() else {
                return false;
            };
            let Ok(modified) = chrono::DateTime::parse_from_rfc3339(modified_str) else {
                return false;
            };
            let age = now.signed_duration_since(modified.with_timezone(&chrono::Utc));
            if age > chrono::Duration::days(days as i64) {
                return false;
            }
        }
    }
    if matches!(format_filter, "gguf" | "all") {
        match filters.architecture_mode.as_deref() {
            Some("moe") if summary.is_moe != Some(true) => return false,
            Some("dense") if summary.is_moe != Some(false) => return false,
            _ => {}
        }
        if let Some(min_ctx) = filters.min_context {
            if summary.context_length.map(|c| c < min_ctx).unwrap_or(true) {
                return false;
            }
        }
        if filters.require_thinking && !summary.supports_thinking {
            return false;
        }
        if filters.require_tools && !summary.supports_tools {
            return false;
        }
    }
    true
}

fn hf_pipeline_tag_for_task(
    task_filter: Option<&str>,
    format_filter: &str,
) -> Option<&'static str> {
    match task_filter.map(str::trim) {
        Some("chat") => Some("text-generation"),
        Some("vision") => Some("image-text-to-text"),
        Some("image") => Some("text-to-image"),
        Some("embed") => Some("feature-extraction"),
        Some("tts") => Some("text-to-speech"),
        Some("stt") if format_filter != "whisper" => Some("automatic-speech-recognition"),
        Some("audio") if format_filter != "whisper" && format_filter != "audiocpp" => {
            Some("automatic-speech-recognition")
        }
        _ => None,
    }
}

fn build_hf_search_query(query: &str, format_filter: &str) -> Option<String> {
    let trimmed = query.trim();
    if format_filter == "basalt" {
        if trimmed.is_empty() {
            return Some("Basalt".to_string());
        }
        let lower = trimmed.to_ascii_lowercase();
        return if lower.contains("basalt") {
            Some(trimmed.to_string())
        } else {
            Some(format!("{} Basalt", trimmed))
        };
    }
    if format_filter == "whisper" {
        if trimmed.is_empty() {
            return Some("whisper ggml".to_string());
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("ggml") || lower.contains("whisper.cpp") {
            Some(trimmed.to_string())
        } else if lower.contains("whisper") {
            Some(format!("{} ggml", trimmed))
        } else {
            Some(format!("whisper ggml {}", trimmed))
        }
    } else if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn should_include_official_whisper_repo(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    const OFFICIAL_TOKENS: &[&str] = &[
        "whisper",
        "ggml",
        "ggerganov",
        "turbo",
        "large",
        "medium",
        "small",
        "base",
        "tiny",
        "v3",
        "v2",
        "v1",
        "en",
    ];
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|tok| !tok.is_empty())
        .all(|tok| {
            tok == "whisper.cpp"
                || OFFICIAL_TOKENS.contains(&tok)
                || tok.starts_with("q4")
                || tok.starts_with("q5")
                || tok.starts_with("q8")
        })
}

fn extract_hf_architecture<'a>(
    gguf: Option<&'a serde_json::Value>,
    config: Option<&'a serde_json::Value>,
) -> Option<&'a str> {
    gguf.and_then(|v| v.get("architecture"))
        .and_then(|v| v.as_str())
        .or_else(|| {
            config
                .and_then(|v| v.get("model_type"))
                .and_then(|v| v.as_str())
        })
}

#[cfg(test)]
fn infer_hf_backend_and_task(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    library_name: Option<&str>,
    tags: &[String],
) -> (String, String) {
    infer_hf_backend_and_task_with_meta(repo_id, pipeline_tag, library_name, tags, None, None)
}

fn infer_hf_backend_and_task_with_meta(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    library_name: Option<&str>,
    tags: &[String],
    architecture: Option<&str>,
    siblings: Option<&[&str]>,
) -> (String, String) {
    let id_lower = repo_id.to_ascii_lowercase();
    let (owner_lower, repo_lower) = match id_lower.split_once('/') {
        Some((owner, repo)) => (owner, repo),
        None => ("", id_lower.as_str()),
    };

    let arch_lower = architecture.map(|a| a.to_ascii_lowercase());
    let has_non_whisper_arch = arch_lower
        .as_deref()
        .map(|a| !a.is_empty() && !a.starts_with("whisper"))
        .unwrap_or(false);
    let is_whisper_arch = arch_lower
        .as_deref()
        .map(|a| a.starts_with("whisper"))
        .unwrap_or(false);
    let is_sd_arch = arch_lower
        .as_deref()
        .map(|a| {
            a.contains("flux")
                || a.contains("sdxl")
                || a.contains("sd3")
                || a.contains("stable-diffusion")
        })
        .unwrap_or(false);
    let is_non_audio_pipeline = matches!(
        pipeline_tag,
        Some("text-generation")
            | Some("text2text-generation")
            | Some("conversational")
            | Some("feature-extraction")
            | Some("sentence-similarity")
            | Some("text-to-image")
            | Some("image-to-image")
            | Some("image-text-to-text")
            | Some("fill-mask")
            | Some("token-classification")
            | Some("text-classification")
            | Some("question-answering")
            | Some("summarization")
            | Some("translation")
    );

    let has_basalt_files = siblings
        .map(|files| {
            files
                .iter()
                .any(|f| f.to_ascii_lowercase().ends_with(".basalt"))
        })
        .unwrap_or(false);
    let has_basalt = has_basalt_files
        || repo_lower.ends_with("-basalt")
        || repo_lower.ends_with("_basalt")
        || repo_lower.contains("-basalt-");
    if has_basalt {
        let is_vision = matches!(pipeline_tag, Some("image-text-to-text"));
        return (
            "basalt-ampere".to_string(),
            if is_vision { "vision" } else { "chat" }.to_string(),
        );
    }

    let has_gguf_files = siblings
        .map(|files| {
            files
                .iter()
                .any(|f| f.to_ascii_lowercase().ends_with(".gguf"))
        })
        .unwrap_or(false);
    let has_whisper_ggml_files = siblings
        .map(|files| {
            files.iter().any(|f| {
                let fl = f.to_ascii_lowercase();
                fl.ends_with(".bin") && (fl.contains("ggml") || fl.contains("whisper"))
            })
        })
        .unwrap_or(false);
    let has_sherpa_files = siblings
        .map(|files| {
            files.iter().any(|f| {
                let fl = f.to_ascii_lowercase();
                strip_archive_ext(&fl).is_some() && fl.contains("sherpa-onnx")
            })
        })
        .unwrap_or(false);
    let has_onnx_files = siblings
        .map(|files| {
            files
                .iter()
                .any(|f| f.to_ascii_lowercase().ends_with(".onnx"))
        })
        .unwrap_or(false);

    let has_sherpa = repo_lower.contains("sherpa-onnx")
        || has_sherpa_files
        || library_name
            .map(|l| l.eq_ignore_ascii_case("sherpa-onnx"))
            .unwrap_or(false)
        || tags.iter().any(|t| t.eq_ignore_ascii_case("sherpa-onnx"));
    let has_onnx = has_onnx_files
        || tags.iter().any(|t| t.eq_ignore_ascii_case("onnx"))
        || repo_lower.contains("onnx");
    let has_whisper = !has_non_whisper_arch
        && !is_non_audio_pipeline
        && (is_whisper_arch
            || has_whisper_ggml_files
            || repo_lower.contains("whisper")
            || tags.iter().any(|t| t.eq_ignore_ascii_case("whisper")));
    let is_mlx = owner_lower == "mlx-community"
        || repo_lower.ends_with("-mlx")
        || repo_lower.contains("-mlx-")
        || library_name
            .map(|l| l.eq_ignore_ascii_case("mlx"))
            .unwrap_or(false)
        || tags.iter().any(|t| t.eq_ignore_ascii_case("mlx"));
    let is_ct2 = repo_lower.contains("faster-whisper")
        || repo_lower.ends_with("-ct2")
        || repo_lower.contains("-ct2-")
        || repo_lower.contains("ctranslate2")
        || library_name
            .map(|l| l.eq_ignore_ascii_case("ctranslate2"))
            .unwrap_or(false)
        || tags.iter().any(|t| t.eq_ignore_ascii_case("ctranslate2"));
    let has_gguf = has_gguf_files
        || repo_lower.contains("gguf")
        || tags.iter().any(|t| t.eq_ignore_ascii_case("gguf"));
    let has_whisper_ggml = has_whisper_ggml_files
        || repo_lower.contains("whisper.cpp")
        || repo_lower.contains("ggml")
        || tags.iter().any(|t| t.eq_ignore_ascii_case("ggml"));
    let has_transformers = library_name
        .map(|l| l.eq_ignore_ascii_case("transformers"))
        .unwrap_or(false)
        || tags.iter().any(|t| t.eq_ignore_ascii_case("transformers"));
    let has_safetensors = tags.iter().any(|t| t.eq_ignore_ascii_case("safetensors"));
    let has_diffusers = library_name
        .map(|l| l.eq_ignore_ascii_case("diffusers"))
        .unwrap_or(false)
        || tags.iter().any(|t| t.eq_ignore_ascii_case("diffusers"));
    let is_transformers_only = has_transformers || has_safetensors;
    let is_sd_repo = is_sd_arch
        || repo_lower.contains("flux")
        || repo_lower.contains("sdxl")
        || repo_lower.contains("sd3")
        || repo_lower.contains("stable-diffusion");

    let is_audiocpp_org_or_tag = owner_lower == "audio-cpp"
        || tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("audio.cpp") || t.eq_ignore_ascii_case("audiocpp"))
        || arch_lower.as_deref() == Some("audiocpp");
    let is_audiocpp_known_name = [
        "qwen3-tts",
        "qwen3_tts",
        "qwen3-asr",
        "qwen3_asr",
        "kokoro",
        "pocket-tts",
        "pocket_tts",
        "chatterbox",
        "cosyvoice",
        "indextts",
        "index-tts",
        "voxcpm",
        "f5-tts",
        "f5_tts",
        "irodori-tts",
        "irodori_tts",
        "breezetts",
        "breeze-tts",
        "chotu-tts",
        "chotu_tts",
        "vibevoice",
        "zonos",
        "soprano-tts",
        "soprano_tts",
        "supertonic",
        "neutts",
        "outetts",
        "voxtral-tts",
        "moss-tts",
        "kitten-tts",
        "kittentts",
        "fish-speech",
        "fish_audio",
        "longcat-audiodit",
        "xtts",
    ]
    .iter()
    .any(|kw| {
        repo_lower.contains(kw)
            || arch_lower.as_deref().is_some_and(|a| a.contains(kw))
            || tags.iter().any(|t| t.to_ascii_lowercase().contains(kw))
    });
    let is_tts_gguf = pipeline_tag == Some("text-to-speech") && has_gguf;
    let is_audiocpp_native_family =
        !is_mlx && !is_ct2 && !has_onnx && (is_audiocpp_known_name || is_tts_gguf);

    let backend = if has_sherpa {
        "sherpa-onnx"
    } else if is_mlx {
        "mlx"
    } else if is_ct2 {
        "ctranslate2"
    } else if is_audiocpp_org_or_tag || is_audiocpp_native_family {
        "audio.cpp"
    } else if has_whisper && !has_onnx {
        if has_gguf {
            "whisper-gguf"
        } else if has_whisper_ggml {
            "whisper.cpp"
        } else if is_transformers_only {
            "transformers"
        } else {
            "whisper.cpp"
        }
    } else if has_onnx {
        "onnx"
    } else if has_gguf {
        if is_sd_repo {
            "stable-diffusion.cpp"
        } else {
            "llama.cpp"
        }
    } else if has_diffusers {
        "diffusers"
    } else if has_transformers {
        "transformers"
    } else if has_safetensors {
        "safetensors"
    } else if is_sd_repo {
        "stable-diffusion.cpp"
    } else {
        "llama.cpp"
    };

    let task = match pipeline_tag {
        Some("text-to-speech") => "tts",
        Some("automatic-speech-recognition") => "stt",
        Some("audio-classification") | Some("text-to-audio") | Some("audio-to-audio") => "audio",
        Some("text-to-image") | Some("image-to-image") => "image",
        Some("feature-extraction") | Some("sentence-similarity") => "embed",
        Some("image-text-to-text") => "vision",
        _ => {
            if has_sherpa || has_whisper {
                "stt"
            } else if backend == "audio.cpp" {
                if repo_lower.contains("tts")
                    || arch_lower.as_deref().is_some_and(|a| a.contains("tts"))
                    || tags
                        .iter()
                        .any(|t| t.eq_ignore_ascii_case("text-to-speech"))
                {
                    "tts"
                } else if repo_lower.contains("asr")
                    || arch_lower.as_deref().is_some_and(|a| a.contains("asr"))
                {
                    "stt"
                } else {
                    "audio"
                }
            } else if is_sd_repo {
                "image"
            } else {
                "chat"
            }
        }
    };

    (backend.to_string(), task.to_string())
}

fn strip_archive_ext(filename: &str) -> Option<String> {
    let lower = filename.to_ascii_lowercase();
    for ext in [".tar.bz2", ".tbz2", ".tar.gz", ".tgz"] {
        if lower.ends_with(ext) && filename.len() > ext.len() {
            return Some(filename[..filename.len() - ext.len()].to_string());
        }
    }
    None
}

fn is_downloadable_hf_file(rfilename: &str, inferred_backend: &str) -> bool {
    let lower = rfilename.to_ascii_lowercase();
    if matches!(inferred_backend, "mlx" | "ctranslate2" | "whisper-gguf") {
        return false;
    }

    if inferred_backend == "whisper.cpp" {
        return lower.ends_with(".bin") && (lower.contains("ggml") || lower.contains("whisper"));
    }

    if lower.ends_with(".basalt")
        || (lower.ends_with(".gguf")
            && (inferred_backend == "llama.cpp"
                || inferred_backend == "audio.cpp"
                || !lower.contains("whisper")))
        || lower.ends_with(".onnx")
        || (lower.ends_with(".bin") && (lower.contains("ggml") || lower.contains("whisper")))
    {
        return true;
    }

    if strip_archive_ext(&lower).is_some() {
        let is_non_windows = lower.contains("coreml")
            || lower.contains("apple")
            || lower.contains("macos")
            || lower.contains("ios")
            || lower.contains("android");
        let is_onnx_archive = inferred_backend == "sherpa-onnx"
            || lower.contains("sherpa-onnx")
            || lower.contains("onnx");
        return is_onnx_archive && !is_non_windows;
    }

    false
}

fn bundle_files(dir: &Path) -> Result<std::collections::BTreeMap<PathBuf, u64>, String> {
    let mut files = std::collections::BTreeMap::new();
    for entry in WalkDir::new(dir).min_depth(1) {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.file_type().is_dir() {
            continue;
        }
        if !entry.file_type().is_file() {
            return Err("Unsupported linked model file".into());
        }
        let relative = entry.path().strip_prefix(dir).map_err(|e| e.to_string())?;
        if relative != Path::new(".tonic-managed") {
            files.insert(
                relative.to_owned(),
                entry.metadata().map_err(|e| e.to_string())?.len(),
            );
        }
    }
    Ok(files)
}
fn verify_bundle(dir: &Path) -> Result<(), String> {
    let manifest = fs::read(dir.join(".tonic-managed"))
        .map_err(|_| "This folder is unmanaged. Manage it in Explorer instead.")?;
    let files: std::collections::BTreeMap<PathBuf, u64> =
        serde_json::from_slice(&manifest).map_err(|e| e.to_string())?;
    if files != bundle_files(dir)? {
        return Err("Model folder contents changed. Manage it in Explorer instead.".into());
    }
    Ok(())
}
fn extract_model_archive<F>(
    token: &tokio_util::sync::CancellationToken,
    archive_path: &Path,
    dest_dir: &Path,
    archive_stem: &str,
    on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(u64, u64),
{
    let temp = tempfile::Builder::new()
        .prefix(".tonic-")
        .tempdir_in(dest_dir)
        .map_err(|e| e.to_string())?;
    let stage_dir = temp.path().join("model");
    fs::create_dir(&stage_dir).map_err(|e| e.to_string())?;
    crate::archives::extract_archive_with_progress(token, archive_path, &stage_dir, on_progress)?;
    if token.is_cancelled() {
        return Err("Download cancelled".into());
    }
    let entries: Vec<PathBuf> = fs::read_dir(&stage_dir)
        .map_err(|e| format!("Failed to inspect extracted archive: {}", e))?
        .flatten()
        .map(|e| e.path())
        .collect();

    let final_dir = dest_dir.join(archive_stem);

    let stage = if entries.len() == 1 && entries[0].is_dir() {
        &entries[0]
    } else {
        &stage_dir
    };
    if !WalkDir::new(stage).into_iter().flatten().any(|e| {
        e.file_type().is_file()
            && e.path()
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
            && e.path()
                .parent()
                .is_some_and(|p| p.join("tokens.txt").is_file())
    }) {
        return Err("Missing ONNX model or tokens.txt".into());
    }
    if final_dir.try_exists().map_err(|e| e.to_string())? {
        verify_bundle(&final_dir)?;
    }
    let manifest = serde_json::to_vec(&bundle_files(stage)?).map_err(|e| e.to_string())?;
    fs::write(stage.join(".tonic-managed"), manifest).map_err(|e| e.to_string())?;
    if token.is_cancelled() {
        return Err("Download cancelled".into());
    }
    crate::persistence::activate(stage, &final_dir, || Ok(()))?;
    Ok(final_dir)
}

pub(crate) fn extract_quantization(filename: &str) -> Option<String> {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:^|[^a-z0-9])(PTQ[12]_[0-9A-Z_]+|PQ[12]_[0-9A-Z_]+|TQ[12]_[0-9A-Z_]+|IQ[1-4]_[A-Z0-9]+|Q[1-8]_[0-9A-Z_]+|MXFP[48](?:_MOE)?|BF16|FP16|FP32|F16|F32|INT8|INT4)(?:$|[^a-z0-9])",
        )
        .expect("quantization pattern")
    });
    re.captures(filename)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_ascii_uppercase())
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

pub(crate) fn dir_size(dir: &Path) -> u64 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_sherpa_onnx_backend_before_generic_onnx() {
        let tags = vec![
            "asr".to_string(),
            "onnx".to_string(),
            "sherpa-onnx".to_string(),
        ];
        let (backend, task) = infer_hf_backend_and_task(
            "OpenWhispr/ribbon-1",
            Some("automatic-speech-recognition"),
            Some("sherpa-onnx"),
            &tags,
        );
        assert_eq!(backend, "sherpa-onnx");
        assert_eq!(task, "stt");
    }

    #[test]
    fn filters_ribbon_repo_files_to_sherpa_archives() {
        let files = [
            "README.md",
            "clean/clean_mode_adapter.safetensors",
            "coreml/openwhispr-ribbon-1-coreml.zip",
            "coreml/openwhispr-ribbon-1-coreml.zip.sha256",
            "onnx/manifest.json",
            "onnx/sherpa-onnx-ribbon-1-int8.tar.bz2",
            "onnx/sherpa-onnx-ribbon-1-clean-int8.tar.bz2",
            "ribbon-1.nemo",
        ];
        let kept: Vec<&str> = files
            .into_iter()
            .filter(|f| is_downloadable_hf_file(f, "sherpa-onnx"))
            .collect();
        assert_eq!(
            kept,
            vec![
                "onnx/sherpa-onnx-ribbon-1-int8.tar.bz2",
                "onnx/sherpa-onnx-ribbon-1-clean-int8.tar.bz2",
            ]
        );
    }

    #[test]
    fn extracts_gguf_and_onnx_quantizations() {
        assert_eq!(
            extract_quantization("Qwen2.5-7B-Instruct-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            extract_quantization("onnx/sherpa-onnx-ribbon-1-int8.tar.bz2").as_deref(),
            Some("INT8")
        );
        assert_eq!(
            extract_quantization("model-fp16.onnx").as_deref(),
            Some("FP16")
        );
        assert_eq!(
            extract_quantization("Ternary-Bonsai-2-27B-PTQ1_0.gguf").as_deref(),
            Some("PTQ1_0")
        );
        assert_eq!(
            extract_quantization("Ternary-Bonsai-2-27B-PQ2_0.gguf").as_deref(),
            Some("PQ2_0")
        );
        assert_eq!(
            extract_quantization("BitNet-b1.58-TQ1_0.gguf").as_deref(),
            Some("TQ1_0")
        );
        assert_eq!(
            extract_quantization("Qwen4-35B-A3B-MXFP4_MOE.gguf").as_deref(),
            Some("MXFP4_MOE")
        );
    }

    #[test]
    fn strips_supported_archive_extensions() {
        assert_eq!(
            strip_archive_ext("sherpa-onnx-ribbon-1-int8.tar.bz2").as_deref(),
            Some("sherpa-onnx-ribbon-1-int8")
        );
        assert_eq!(strip_archive_ext("model.tar.gz").as_deref(), Some("model"));
        assert_eq!(strip_archive_ext("model.gguf"), None);
    }

    #[test]
    fn builds_whisper_scoped_search_queries() {
        assert_eq!(
            build_hf_search_query("", "whisper").as_deref(),
            Some("whisper ggml")
        );
        assert_eq!(
            build_hf_search_query("turbo", "whisper").as_deref(),
            Some("whisper ggml turbo")
        );
        assert_eq!(
            build_hf_search_query("whisper-large-v3-turbo", "whisper").as_deref(),
            Some("whisper-large-v3-turbo ggml")
        );
        assert_eq!(
            build_hf_search_query("ggerganov/whisper.cpp", "whisper").as_deref(),
            Some("ggerganov/whisper.cpp")
        );
        assert_eq!(
            build_hf_search_query("qwen", "gguf").as_deref(),
            Some("qwen")
        );
        assert_eq!(
            build_hf_search_query("vibevoice", "audiocpp").as_deref(),
            Some("vibevoice")
        );
        assert_eq!(build_hf_search_query("", "audiocpp"), None);
        assert_eq!(build_hf_search_query("", "all"), None);
    }

    #[test]
    fn maps_task_filter_to_hf_pipeline_tag() {
        assert_eq!(
            hf_pipeline_tag_for_task(Some("chat"), "gguf"),
            Some("text-generation")
        );
        assert_eq!(
            hf_pipeline_tag_for_task(Some("vision"), "gguf"),
            Some("image-text-to-text")
        );
        assert_eq!(
            hf_pipeline_tag_for_task(Some("image"), "gguf"),
            Some("text-to-image")
        );
        assert_eq!(
            hf_pipeline_tag_for_task(Some("embed"), "gguf"),
            Some("feature-extraction")
        );
        assert_eq!(
            hf_pipeline_tag_for_task(Some("tts"), "gguf"),
            Some("text-to-speech")
        );
        assert_eq!(
            hf_pipeline_tag_for_task(Some("stt"), "onnx"),
            Some("automatic-speech-recognition")
        );
        assert_eq!(
            hf_pipeline_tag_for_task(Some("stt"), "audiocpp"),
            Some("automatic-speech-recognition")
        );
        assert_eq!(hf_pipeline_tag_for_task(Some("stt"), "whisper"), None);
        assert_eq!(
            hf_pipeline_tag_for_task(Some("audio"), "onnx"),
            Some("automatic-speech-recognition")
        );
        assert_eq!(hf_pipeline_tag_for_task(Some("audio"), "whisper"), None);
        assert_eq!(hf_pipeline_tag_for_task(Some("audio"), "audiocpp"), None);
        assert_eq!(hf_pipeline_tag_for_task(Some("all"), "gguf"), None);
        assert_eq!(hf_pipeline_tag_for_task(None, "gguf"), None);
    }

    #[test]
    fn distinguishes_whisper_cpp_from_incompatible_whisper_repos() {
        let (backend, task) = infer_hf_backend_and_task(
            "openai/whisper-large-v3-turbo",
            Some("automatic-speech-recognition"),
            Some("transformers"),
            &[
                "transformers".to_string(),
                "safetensors".to_string(),
                "whisper".to_string(),
            ],
        );
        assert_eq!(backend, "transformers");
        assert_eq!(task, "stt");

        let (backend, _) = infer_hf_backend_and_task(
            "dropbox-dash/faster-whisper-large-v3-turbo",
            Some("automatic-speech-recognition"),
            Some("ctranslate2"),
            &["ctranslate2".to_string(), "whisper".to_string()],
        );
        assert_eq!(backend, "ctranslate2");

        let (backend, _) = infer_hf_backend_and_task(
            "mlx-community/whisper-large-v3-turbo",
            Some("automatic-speech-recognition"),
            Some("mlx"),
            &["mlx".to_string(), "whisper".to_string()],
        );
        assert_eq!(backend, "mlx");

        let (backend, _) = infer_hf_backend_and_task(
            "handy-computer/whisper-large-v3-turbo-gguf",
            Some("automatic-speech-recognition"),
            None,
            &["gguf".to_string(), "whisper".to_string()],
        );
        assert_eq!(backend, "whisper-gguf");

        let (backend, task) = infer_hf_backend_and_task("ggerganov/whisper.cpp", None, None, &[]);
        assert_eq!(backend, "whisper.cpp");
        assert_eq!(task, "stt");
    }

    #[test]
    fn does_not_misclassify_whisper_org_llms_as_whisper_gguf() {
        let (backend, task) = infer_hf_backend_and_task(
            "superwhisper/s1-mini-GGUF",
            None,
            None,
            &["gguf".to_string()],
        );
        assert_eq!(backend, "llama.cpp");
        assert_eq!(task, "chat");
        assert!(is_downloadable_hf_file("s1-mini-Q4_K_M.gguf", &backend));

        let (backend, task) = infer_hf_backend_and_task(
            "superwhisper/s1-mini",
            Some("text-generation"),
            Some("transformers"),
            &["transformers".to_string(), "safetensors".to_string()],
        );
        assert_eq!(backend, "transformers");
        assert_eq!(task, "chat");

        // Explicit non-whisper GGUF architecture and text-generation pipeline override whisper tags/names
        let (backend, task) = infer_hf_backend_and_task_with_meta(
            "someone/whisper-cleaner-GGUF",
            Some("text-generation"),
            None,
            &["gguf".to_string(), "whisper".to_string()],
            Some("qwen3"),
            Some(&["whisper-cleaner-Q4_K_M.gguf"]),
        );
        assert_eq!(backend, "llama.cpp");
        assert_eq!(task, "chat");
        assert!(is_downloadable_hf_file(
            "whisper-cleaner-Q4_K_M.gguf",
            &backend
        ));
    }

    #[test]
    fn rejects_whisper_gguf_and_accepts_whisper_ggml_bin() {
        assert!(!is_downloadable_hf_file(
            "whisper-large-v3-turbo-Q4_K_M.gguf",
            "whisper-gguf"
        ));
        assert!(!is_downloadable_hf_file(
            "whisper-large-v3-turbo-Q4_K_M.gguf",
            "whisper.cpp"
        ));
        assert!(is_downloadable_hf_file(
            "ggml-large-v3-turbo-q5_0.bin",
            "whisper.cpp"
        ));
    }

    #[test]
    fn includes_official_whisper_repo_for_standard_queries() {
        assert!(should_include_official_whisper_repo(""));
        assert!(should_include_official_whisper_repo("turbo"));
        assert!(should_include_official_whisper_repo("large-v3-turbo"));
        assert!(should_include_official_whisper_repo(
            "ggerganov/whisper.cpp"
        ));
        assert!(!should_include_official_whisper_repo("kotoba japanese"));
    }

    #[test]
    fn does_not_label_safetensors_or_transformers_repos_as_llama_cpp() {
        let (backend, task) = infer_hf_backend_and_task(
            "moondream/parakeet-redux",
            Some("automatic-speech-recognition"),
            None,
            &["safetensors".to_string(), "parakeet_tdt".to_string()],
        );
        assert_eq!(backend, "safetensors");
        assert_eq!(task, "stt");

        let (backend, task) = infer_hf_backend_and_task(
            "meta-llama/Llama-3.1-8B-Instruct",
            Some("text-generation"),
            Some("transformers"),
            &["transformers".to_string(), "safetensors".to_string()],
        );
        assert_eq!(backend, "transformers");
        assert_eq!(task, "chat");

        let (backend, task) = infer_hf_backend_and_task(
            "black-forest-labs/FLUX.1-dev",
            Some("text-to-image"),
            Some("diffusers"),
            &["diffusers".to_string(), "safetensors".to_string()],
        );
        assert_eq!(backend, "diffusers");
        assert_eq!(task, "image");

        let (backend, _) = infer_hf_backend_and_task(
            "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            Some("text-generation"),
            None,
            &["gguf".to_string(), "transformers".to_string()],
        );
        assert_eq!(backend, "llama.cpp");

        let (backend, _) = infer_hf_backend_and_task(
            "city96/FLUX.1-dev-gguf",
            Some("text-to-image"),
            None,
            &["gguf".to_string()],
        );
        assert_eq!(backend, "stable-diffusion.cpp");
    }

    #[test]
    fn parses_hf_gated_field_variants() {
        assert!(!parse_hf_gated(None));
        assert!(!parse_hf_gated(Some(&serde_json::json!(false))));
        assert!(!parse_hf_gated(Some(&serde_json::json!("false"))));
        assert!(!parse_hf_gated(Some(&serde_json::json!(""))));
        assert!(parse_hf_gated(Some(&serde_json::json!(true))));
        assert!(parse_hf_gated(Some(&serde_json::json!("auto"))));
        assert!(parse_hf_gated(Some(&serde_json::json!("manual"))));
    }

    #[test]
    fn infers_audiocpp_for_qwen3_tts_safetensors_and_audiocpp_gguf_repos() {
        let (backend, task) = infer_hf_backend_and_task_with_meta(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            Some("text-to-speech"),
            None,
            &[
                "safetensors".to_string(),
                "qwen3_tts".to_string(),
                "text-to-speech".to_string(),
            ],
            Some("qwen3_tts"),
            Some(&[
                "config.json",
                "model.safetensors",
                "speech_tokenizer/model.safetensors",
            ]),
        );
        assert_eq!(backend, "audio.cpp");
        assert_eq!(task, "tts");

        let (backend, task) = infer_hf_backend_and_task_with_meta(
            "audio-cpp/audio.cpp-gguf",
            Some("text-to-speech"),
            None,
            &["audio.cpp".to_string(), "gguf".to_string()],
            None,
            Some(&[
                "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
            ]),
        );
        assert_eq!(backend, "audio.cpp");
        assert_eq!(task, "tts");
        assert!(is_downloadable_hf_file(
            "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
            &backend
        ));
        assert!(is_audiocpp_safetensors_bundle_file("config.json"));
        assert!(is_audiocpp_safetensors_bundle_file(
            "speech_tokenizer/model.safetensors"
        ));
        assert!(!is_audiocpp_safetensors_bundle_file("README.md"));
        assert!(!is_audiocpp_safetensors_bundle_file(".gitattributes"));
    }

    #[test]
    fn classifies_hf_moe_and_dense_models() {
        assert_eq!(
            classify_hf_moe("unsloth/Qwen4-35B-A3B-GGUF", Some("qwen4exp"), &[]),
            Some(true)
        );
        assert_eq!(
            classify_hf_moe("bartowski/Mixtral-8x7B-Instruct-v0.1-GGUF", None, &[]),
            Some(true)
        );
        assert_eq!(
            classify_hf_moe("unsloth/DeepSeek-V3-GGUF", Some("deepseek2"), &[]),
            Some(true)
        );
        assert_eq!(
            classify_hf_moe("unsloth/Qwen3.8-27B-GGUF", Some("qwen35"), &[]),
            Some(false)
        );
        assert_eq!(classify_hf_moe("some/unknown-repo", None, &[]), None);
    }

    #[test]
    fn builds_hf_search_url_with_server_side_filters() {
        let filters = HfSearchFilters {
            min_params_b: Some(4.0),
            max_params_b: Some(35.5),
            author: Some("unsloth".to_string()),
            ..Default::default()
        };
        let url = build_hf_search_url(
            "qwen",
            "gguf",
            "downloads",
            48,
            Some("chat"),
            &filters,
            true,
        );
        assert!(url.contains("expand[]=gguf"));
        assert!(url.contains("author=unsloth"));
        assert!(url.contains("num_parameters=min%3A4B%2Cmax%3A35.5B"));
        assert!(url.contains("pipeline_tag=text-generation"));
    }

    #[test]
    fn detects_hf_thinking_and_tools_and_applies_post_filters() {
        let gguf = serde_json::json!({
            "chat_template": "{% if enable_thinking %}<think>{% endif %}{% for tc in message.tool_calls %}<tool_call>{% endfor %}"
        });
        assert!(detect_hf_thinking("unsloth/Test-GGUF", &[], Some(&gguf)));
        assert!(detect_hf_tools(&[], Some(&gguf)));

        let now = chrono::DateTime::parse_from_rfc3339("2026-12-28T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let summary = HfModelSummary {
            id: "unsloth/Qwen4-35B-A3B-GGUF".to_string(),
            author: "unsloth".to_string(),
            downloads: 1000,
            likes: 100,
            pipeline_tag: Some("text-generation".to_string()),
            tags: vec![],
            last_modified: Some("2026-12-20T00:00:00Z".to_string()),
            inferred_backend: "llama.cpp".to_string(),
            inferred_task: "chat".to_string(),
            gated: false,
            architecture: Some("qwen4exp".to_string()),
            is_moe: Some(true),
            total_params: Some(35_000_000_000),
            context_length: Some(262_144),
            supports_thinking: true,
            supports_tools: true,
        };

        let moe_filters = HfSearchFilters {
            architecture_mode: Some("moe".to_string()),
            min_context: Some(131_072),
            hide_gated: true,
            updated_within_days: Some(30),
            require_thinking: true,
            require_tools: true,
            ..Default::default()
        };
        assert!(matches_hf_filters(&summary, &moe_filters, "gguf", now));

        let dense_filters = HfSearchFilters {
            architecture_mode: Some("dense".to_string()),
            ..Default::default()
        };
        assert!(!matches_hf_filters(&summary, &dense_filters, "gguf", now));
    }
}
