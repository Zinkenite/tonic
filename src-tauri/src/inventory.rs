use crate::capabilities::{read_gguf_memory_meta, GgufMemoryMeta};
use crate::models::sanitize_model_id;
use crate::{
    backends::find_installed_binary_for_backend,
    models::{
        compute_model_routability, dir_size, extract_quantization, infer_gguf_backend_and_task,
        DraftCandidate, LocalModel, MmprojCandidate,
    },
    state::AppState,
};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
};
use walkdir::WalkDir;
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

    let items = {
        let mut cache = state.inventory.lock().unwrap_or_else(|e| e.into_inner());
        if cache
            .as_ref()
            .is_none_or(|i| i.roots != dirs_to_scan || i.at.elapsed().as_secs() >= 60)
        {
            let items = discover(state, &dirs_to_scan);
            *cache = Some(Inventory {
                roots: dirs_to_scan,
                at: std::time::Instant::now(),
                items: Arc::new(items),
            });
            state.model_capabilities_cache.lock().unwrap().clear();
        }
        cache.as_ref().unwrap().items.clone()
    };
    let mut results = Vec::with_capacity(items.len());
    for item in items.iter() {
        let id = item.id.clone();
        let (default_backend, default_task) = match item.format {
            "GGUF" => {
                if let Some((_, ref audio_task, _)) = item.detected_audio {
                    ("audio.cpp", tonic_task_for_audio_task(audio_task))
                } else {
                    infer_gguf_backend_and_task(&item.name.to_ascii_lowercase())
                }
            }
            "GGML" => ("whisper.cpp", "stt"),
            "Safetensors (audio.cpp)" => {
                let task = item
                    .detected_audio
                    .as_ref()
                    .map(|(_, t, _)| tonic_task_for_audio_task(t))
                    .unwrap_or("tts");
                ("audio.cpp", task)
            }
            _ => ("sherpa-onnx", "stt"),
        };
        let ov = overrides.get(&id);
        let backend_id = ov
            .and_then(|o| o.backend_id.clone())
            .unwrap_or_else(|| default_backend.to_string());
        let task = ov
            .and_then(|o| o.task.clone())
            .unwrap_or_else(|| default_task.to_string());
        let variant_id = ov.and_then(|o| o.variant_id.clone());
        let has_installed_backend =
            find_installed_binary_for_backend(state, &backend_id, variant_id.as_deref()).is_some();
        let custom_cmd = ov.and_then(|o| o.custom_cmd.clone());
        let audiocpp = ov
            .and_then(|o| o.audiocpp.as_ref())
            .and_then(|opts| opts.normalized());
        let detected_audio_family = item
            .detected_audio
            .as_ref()
            .map(|(f, _, _)| f.as_str())
            .filter(|f| !f.trim().is_empty())
            .map(str::to_string);
        let detected_audio_task = item.detected_audio.as_ref().map(|(_, t, _)| t.clone());
        let detected_audio_variant = item.detected_audio.as_ref().and_then(|(_, _, v)| v.clone());
        let (mut routable, mut backend_note) = compute_model_routability(
            state,
            &backend_id,
            has_installed_backend,
            custom_cmd.as_deref(),
        );
        if backend_id == "audio.cpp"
            && routable
            && custom_cmd.as_deref().is_none_or(|c| c.trim().is_empty())
            && audiocpp
                .as_ref()
                .and_then(|o| o.family.as_deref())
                .is_none()
            && detected_audio_family.is_none()
        {
            routable = false;
            backend_note = Some(
                "Select an audio.cpp model family in Configuration to enable routing.".to_string(),
            );
        }

        results.push(LocalModel {
            id: id.clone(),
            name: item.name.clone(),
            file_path: item.path.clone(),
            size_bytes: item.size,
            backend_id,
            task,
            quantization: item.quant.clone(),
            format: item.format.to_string(),
            source_dir: item.root.clone(),
            favorite: ov.map(|o| o.favorite).unwrap_or(false),
            variant_id,
            parallel_slots: ov.and_then(|o| o.parallel_slots),
            ctx_size: ov.and_then(|o| o.ctx_size),
            gpu_layers: ov.and_then(|o| o.gpu_layers),
            gpu_fit_mode: normalize_gpu_fit_mode(ov.and_then(|o| o.gpu_fit_mode.as_deref())),
            kv_cache_preset: normalize_kv_cache_preset(
                ov.and_then(|o| o.kv_cache_preset.as_deref()),
            ),
            mmproj_path: ov.and_then(|o| o.mmproj_path.clone()),
            rustingstrata: ov
                .and_then(|o| o.rustingstrata.as_ref())
                .and_then(|opts| opts.normalized()),
            betelgeuse: ov
                .and_then(|o| o.betelgeuse.as_ref())
                .and_then(|opts| opts.normalized()),
            audiocpp,
            detected_audio_family,
            detected_audio_task,
            detected_audio_variant,
            detected_mmproj_path: item.detected_mmproj_path.clone(),
            detected_mmproj_size_bytes: item.detected_mmproj_size_bytes,
            available_mmproj_files: item.available_mmproj_files.clone(),
            detected_draft_path: item.detected_draft_path.clone(),
            detected_draft_kind: item.detected_draft_kind.clone(),
            available_draft_files: item.available_draft_files.clone(),
            gguf_meta: item.gguf_meta.clone(),
            extra_args: ov.map(|o| o.extra_args.clone()).unwrap_or_default(),
            ttl_secs: ov.and_then(|o| o.ttl_secs),
            custom_cmd,
            concurrency: normalize_model_concurrency(ov.and_then(|o| o.concurrency.as_deref())),
            preload_on_start: ov.map(|o| o.preload_on_start).unwrap_or(false),
            has_installed_backend,
            routable,
            backend_note,
        });
    }
    results
}

pub struct Inventory {
    roots: Vec<PathBuf>,
    at: std::time::Instant,
    items: Arc<Vec<Found>>,
}
struct Found {
    id: String,
    name: String,
    path: String,
    root: String,
    size: u64,
    format: &'static str,
    quant: Option<String>,
    detected_audio: Option<(String, String, Option<String>)>,
    detected_mmproj_path: Option<String>,
    detected_mmproj_size_bytes: u64,
    available_mmproj_files: Vec<MmprojCandidate>,
    detected_draft_path: Option<String>,
    detected_draft_kind: Option<String>,
    available_draft_files: Vec<DraftCandidate>,
    gguf_meta: Option<GgufMemoryMeta>,
}
pub fn invalidate(state: &AppState) {
    *state.inventory.lock().unwrap() = None;
    state.model_capabilities_cache.lock().unwrap().clear();
}

pub fn resolve_effective_mmproj<'a>(
    override_path: Option<&'a str>,
    detected_path: Option<&'a str>,
) -> Option<&'a str> {
    match override_path {
        Some(p) if p.trim().is_empty() => None,
        Some(p) => Some(p.trim()),
        None => detected_path.filter(|p| !p.trim().is_empty()),
    }
}

fn tokenize_model_stem(stem: &str) -> Vec<String> {
    stem.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| {
            !tok.is_empty()
                && !matches!(
                    *tok,
                    "gguf"
                        | "mmproj"
                        | "model"
                        | "f16"
                        | "fp16"
                        | "bf16"
                        | "f32"
                        | "q4"
                        | "q5"
                        | "q6"
                        | "q8"
                        | "k"
                        | "m"
                        | "s"
                        | "l"
                        | "xl"
                        | "xs"
                        | "0"
                        | "1"
                        | "iq4"
                        | "iq3"
                        | "iq2"
                        | "ud"
                )
        })
        .map(str::to_string)
        .collect()
}

/// Only expose the entry point of a complete split model.
pub(crate) fn model_parts(path: &Path, filename: &str) -> Option<Vec<PathBuf>> {
    static SPLIT: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re =
        SPLIT.get_or_init(|| regex::Regex::new(r"(?i)-([0-9]{5})-of-([0-9]{5})\.gguf$").unwrap());
    let Some(parts) = re.captures(filename) else {
        return Some(vec![path.to_owned()]);
    };
    let count = parts[2].parse::<usize>().ok()?;
    if &parts[1] != "00001" || count == 0 {
        return None;
    }
    let digits = parts.get(1)?.range();
    Some(
        (1..=count)
            .map(|i| {
                let mut name = filename.to_owned();
                name.replace_range(digits.clone(), &format!("{i:05}"));
                path.with_file_name(name)
            })
            .collect(),
    )
}

fn model_bytes(path: &Path, filename: &str) -> Option<u64> {
    let parts = model_parts(path, filename)?;
    let split = parts.len() > 1;
    parts.into_iter().try_fold(0u64, |sum, part| {
        let meta = part.metadata().ok()?;
        if !meta.is_file() || (split && meta.len() == 0) {
            return None;
        }
        sum.checked_add(meta.len())
    })
}

fn mmproj_precision_rank(file_name_lower: &str) -> u8 {
    if file_name_lower.contains("f16") || file_name_lower.contains("fp16") {
        0
    } else if file_name_lower.contains("bf16") {
        1
    } else if file_name_lower.contains("f32") {
        2
    } else if file_name_lower.contains("q8") {
        3
    } else {
        4
    }
}

pub fn select_best_mmproj(
    model_stem: &str,
    sibling_model_stems: &[String],
    dir_mmprojs: &[MmprojCandidate],
) -> Option<MmprojCandidate> {
    if dir_mmprojs.is_empty() {
        return None;
    }

    let model_tokens = tokenize_model_stem(model_stem);
    let model_token_set: HashSet<&str> = model_tokens.iter().map(String::as_str).collect();
    let model_prefix = model_tokens.first().map(String::as_str).unwrap_or("");

    // Score each mmproj by token overlap with the model stem.
    let mut scored: Vec<(usize, u8, u64, &MmprojCandidate)> = dir_mmprojs
        .iter()
        .map(|cand| {
            let lower = cand.file_name.to_ascii_lowercase();
            let cand_stem = Path::new(&cand.file_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&cand.file_name);
            let cand_tokens = tokenize_model_stem(cand_stem);
            let overlap = cand_tokens
                .iter()
                .filter(|t| model_token_set.contains(t.as_str()))
                .count();
            let prefix_bonus = if !model_prefix.is_empty()
                && model_prefix.len() >= 4
                && cand_tokens.iter().any(|t| t == model_prefix)
            {
                1
            } else {
                0
            };
            (
                overlap + prefix_bonus,
                mmproj_precision_rank(&lower),
                cand.size_bytes,
                cand,
            )
        })
        .collect();

    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.file_name.cmp(&b.3.file_name))
    });

    // Strong name match: at least 2 meaningful overlapping points (e.g. prefix + family token)
    if let Some(&(score, _, _, best)) = scored.first() {
        if score >= 2 {
            return Some(best.clone());
        }
    }

    // Otherwise, only auto-pair when the directory contains a single model or multiple quants
    // of the same model family (all stems share the same first meaningful token).
    let single_family_dir = if sibling_model_stems.len() <= 1 {
        true
    } else {
        let first_tok = sibling_model_stems
            .first()
            .and_then(|s| tokenize_model_stem(s).into_iter().next());
        first_tok.is_some_and(|ft| {
            ft.len() >= 3
                && sibling_model_stems
                    .iter()
                    .all(|s| tokenize_model_stem(s).first() == Some(&ft))
        })
    };

    if single_family_dir {
        scored.first().map(|(_, _, _, best)| (*best).clone())
    } else {
        None
    }
}

fn discover(state: &AppState, roots: &[PathBuf]) -> Vec<Found> {
    let mut seen = HashSet::new();
    let mut folders = HashSet::new();
    let mut safetensors_folders: HashSet<PathBuf> = HashSet::new();
    let mut items = Vec::new();
    let mut mmprojs_by_dir: HashMap<PathBuf, Vec<MmprojCandidate>> = HashMap::new();
    let mut drafts_by_dir: HashMap<PathBuf, Vec<DraftCandidate>> = HashMap::new();
    let mut gguf_stems_by_dir: HashMap<PathBuf, Vec<String>> = HashMap::new();

    for root in roots {
        for entry in WalkDir::new(root)
            .max_depth(6)
            .into_iter()
            .filter_entry(|e| !e.file_name().to_string_lossy().starts_with(".tonic-"))
            .flatten()
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            let filename = entry.file_name().to_string_lossy();
            let lower = filename.to_ascii_lowercase();

            if lower.ends_with(".gguf") && lower.contains("mmproj") {
                if let Some(parent) = path.parent() {
                    let size = entry.metadata().map(|m| m.len()).unwrap_or_default();
                    mmprojs_by_dir
                        .entry(parent.to_owned())
                        .or_default()
                        .push(MmprojCandidate {
                            path: path.to_string_lossy().into_owned(),
                            file_name: filename.into_owned(),
                            size_bytes: size,
                        });
                }
                continue;
            }

            if lower.ends_with(".gguf") {
                if let Some(draft_kind) = detect_betelgeuse_draft_kind(&lower) {
                    if let Some(parent) = path.parent() {
                        let size = entry.metadata().map(|m| m.len()).unwrap_or_default();
                        let cand = DraftCandidate {
                            path: path.to_string_lossy().into_owned(),
                            file_name: filename.into_owned(),
                            size_bytes: size,
                            kind: draft_kind.to_string(),
                        };
                        drafts_by_dir
                            .entry(parent.to_owned())
                            .or_default()
                            .push(cand.clone());
                        // Also register drafts located under a `drafts/` subfolder with the parent model dir
                        if parent
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| {
                                n.eq_ignore_ascii_case("drafts") || n.eq_ignore_ascii_case("draft")
                            })
                        {
                            if let Some(grandparent) = parent.parent() {
                                drafts_by_dir
                                    .entry(grandparent.to_owned())
                                    .or_default()
                                    .push(cand);
                            }
                        }
                    }
                    continue;
                }
            }

            let (target, format, size, quant, pre_detected_audio) = if lower.ends_with(".onnx") {
                let Some(parent) = path.parent() else {
                    continue;
                };
                if !folders.insert(parent.to_owned()) || !parent.join("tokens.txt").is_file() {
                    continue;
                }
                (parent, "ONNX (Sherpa)", dir_size(parent), None, None)
            } else if lower.ends_with(".safetensors") {
                let Some(parent) = path.parent() else {
                    continue;
                };
                if parent
                    .ancestors()
                    .any(|anc| safetensors_folders.contains(anc))
                {
                    continue;
                }
                let Some(detected) = detect_audiocpp_safetensors_dir(parent) else {
                    continue;
                };
                safetensors_folders.insert(parent.to_owned());
                (
                    parent,
                    "Safetensors (audio.cpp)",
                    dir_size(parent),
                    Some("Safetensors".to_string()),
                    Some(detected),
                )
            } else {
                let format = if lower.ends_with(".gguf") {
                    "GGUF"
                } else if lower.ends_with(".bin")
                    && (lower.contains("ggml") || lower.contains("whisper"))
                {
                    "GGML"
                } else {
                    continue;
                };
                let Some(size) = model_bytes(path, &filename) else {
                    continue;
                };
                if format == "GGML" && size < 10_000_000 {
                    continue;
                }
                (path, format, size, extract_quantization(&filename), None)
            };
            let name = if target == path {
                target.file_stem()
            } else {
                target.file_name()
            }
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
            let id = sanitize_model_id(&name);
            if id.is_empty() || !seen.insert(id.clone()) {
                state.push_log(
                    "warn",
                    format!(
                        "Skipped duplicate or empty model ID '{id}' at {}",
                        target.display()
                    ),
                );
                continue;
            }
            if format == "GGUF" {
                if let Some(parent) = target.parent() {
                    gguf_stems_by_dir
                        .entry(parent.to_owned())
                        .or_default()
                        .push(name.clone());
                }
            }
            let gguf_meta = if format == "GGUF" {
                read_gguf_memory_meta(target)
            } else {
                None
            };
            let detected_audio = pre_detected_audio.or_else(|| {
                if format == "GGUF" {
                    detect_audiocpp_from_gguf(&name, gguf_meta.as_ref())
                } else {
                    None
                }
            });
            items.push(Found {
                id,
                name,
                path: target.to_string_lossy().into_owned(),
                root: root.to_string_lossy().into_owned(),
                size,
                format,
                quant,
                detected_audio,
                detected_mmproj_path: None,
                detected_mmproj_size_bytes: 0,
                available_mmproj_files: Vec::new(),
                detected_draft_path: None,
                detected_draft_kind: None,
                available_draft_files: Vec::new(),
                gguf_meta,
            });
        }
    }

    // Attach sibling mmproj candidates & best auto-paired projector to GGUF models
    for list in mmprojs_by_dir.values_mut() {
        list.sort_by(|a, b| {
            mmproj_precision_rank(&a.file_name.to_ascii_lowercase())
                .cmp(&mmproj_precision_rank(&b.file_name.to_ascii_lowercase()))
                .then_with(|| a.file_name.cmp(&b.file_name))
        });
    }
    for list in drafts_by_dir.values_mut() {
        list.sort_by(|a, b| {
            draft_priority_rank(&a.file_name.to_ascii_lowercase(), &a.kind)
                .cmp(&draft_priority_rank(
                    &b.file_name.to_ascii_lowercase(),
                    &b.kind,
                ))
                .then_with(|| a.file_name.cmp(&b.file_name))
        });
    }
    for item in &mut items {
        if item.format != "GGUF" {
            continue;
        }
        let Some(parent) = Path::new(&item.path).parent() else {
            continue;
        };
        if let Some(candidates) = mmprojs_by_dir.get(parent) {
            item.available_mmproj_files = candidates.clone();
            let sibling_stems = gguf_stems_by_dir
                .get(parent)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if let Some(best) = select_best_mmproj(&item.name, sibling_stems, candidates) {
                item.detected_mmproj_path = Some(best.path);
                item.detected_mmproj_size_bytes = best.size_bytes;
            }
        }
        if let Some(draft_candidates) = drafts_by_dir.get(parent) {
            item.available_draft_files = draft_candidates.clone();
            if let Some(best) = select_best_draft(&item.name, draft_candidates) {
                item.detected_draft_path = Some(best.path);
                item.detected_draft_kind = Some(best.kind);
            }
        }
    }

    items.sort_by_cached_key(|m| m.name.to_ascii_lowercase());
    items
}

fn normalize_model_concurrency(raw: Option<&str>) -> String {
    match raw {
        Some("coexist") => "coexist".to_string(),
        Some("exclusive") => "exclusive".to_string(),
        _ => "auto".to_string(),
    }
}

fn normalize_gpu_fit_mode(raw: Option<&str>) -> String {
    match raw {
        Some("off") => "off".to_string(),
        _ => "auto".to_string(),
    }
}

fn detect_betelgeuse_draft_kind(file_name_lower: &str) -> Option<&'static str> {
    if file_name_lower.contains("dflash") || file_name_lower.contains("sagittarius") {
        Some("dflash2")
    } else if file_name_lower.contains("solospec") {
        Some("solospec")
    } else {
        None
    }
}

fn draft_priority_rank(file_name_lower: &str, kind: &str) -> u8 {
    match kind {
        "dflash2" if file_name_lower.contains("mix") => 0,
        "dflash2" => 1,
        "solospec" => 2,
        _ => 3,
    }
}

fn select_best_draft(model_stem: &str, candidates: &[DraftCandidate]) -> Option<DraftCandidate> {
    if candidates.is_empty() {
        return None;
    }
    let model_lower = model_stem.to_ascii_lowercase();
    let is_glimmer = model_lower.contains("glimmer");
    let is_qwen4 = model_lower.contains("qwen4");

    candidates
        .iter()
        .filter(|c| {
            let cl = c.file_name.to_ascii_lowercase();
            if is_glimmer {
                cl.contains("glimmer") || !cl.contains("qwen")
            } else if is_qwen4 {
                cl.contains("qwen4") || cl.contains("sagittarius") || !cl.contains("glimmer")
            } else {
                true
            }
        })
        .min_by_key(|c| {
            let cl = c.file_name.to_ascii_lowercase();
            let family_match = if (is_glimmer && cl.contains("glimmer"))
                || (is_qwen4 && (cl.contains("qwen4") || cl.contains("sagittarius")))
            {
                0u8
            } else {
                1u8
            };
            (
                family_match,
                draft_priority_rank(&cl, &c.kind),
                c.size_bytes,
            )
        })
        .cloned()
}

fn normalize_kv_cache_preset(raw: Option<&str>) -> Option<String> {
    match raw {
        Some("q8_0") => Some("q8_0".to_string()),
        Some("q5") => Some("q5".to_string()),
        Some("q4_0") => Some("q4_0".to_string()),
        Some("q2") => Some("q2".to_string()),
        Some("nvfp4") => Some("nvfp4".to_string()),
        Some("turbo4") => Some("turbo4".to_string()),
        Some("turbo4-3") => Some("turbo4-3".to_string()),
        Some("turbo3") => Some("turbo3".to_string()),
        Some("turbo4-2") => Some("turbo4-2".to_string()),
        Some("turbo3-2") => Some("turbo3-2".to_string()),
        Some("turbo2") => Some("turbo2".to_string()),
        _ => None,
    }
}

pub(crate) fn tonic_task_for_audio_task(audio_task: &str) -> &'static str {
    match audio_task.to_ascii_lowercase().as_str() {
        "tts" | "clone" | "clon" | "design" => "tts",
        "asr" | "stt" | "transcribe" => "stt",
        _ => "audio",
    }
}

fn infer_audio_variant_from_name(lower: &str) -> Option<String> {
    if lower.contains("customvoice")
        || lower.contains("custom_voice")
        || lower.contains("custom-voice")
    {
        Some("custom_voice".to_string())
    } else if lower.contains("voicedesign")
        || lower.contains("voice_design")
        || lower.contains("voice-design")
    {
        Some("voice_design".to_string())
    } else if lower.contains("-base") || lower.contains("_base") {
        Some("base".to_string())
    } else {
        None
    }
}

fn infer_audio_task_from_family_or_category(family: &str, category: Option<&str>) -> String {
    if let Some(cat) = category {
        match cat.to_ascii_lowercase().as_str() {
            "tts" | "speech" | "voice_cloning" => return "tts".to_string(),
            "asr" | "stt" | "transcription" => return "asr".to_string(),
            other if !other.is_empty() => return other.to_string(),
            _ => {}
        }
    }
    let fl = family.to_ascii_lowercase();
    if fl.contains("tts")
        || fl.contains("kokoro")
        || fl.contains("cosyvoice")
        || fl.contains("fish")
        || fl.contains("chatterbox")
        || fl.contains("voxcpm")
        || fl.contains("zonos")
        || fl.contains("orpheus")
        || fl.contains("dia")
        || fl.contains("piper")
    {
        "tts".to_string()
    } else if fl.contains("asr")
        || fl.contains("whisper")
        || fl.contains("transcribe")
        || fl.contains("parakeet")
    {
        "asr".to_string()
    } else {
        "tts".to_string()
    }
}

pub(crate) fn infer_audiocpp_family_from_name(lower: &str) -> Option<(&'static str, &'static str)> {
    if lower.contains("qwen3-tts") || lower.contains("qwen3_tts") {
        Some(("qwen3_tts", "tts"))
    } else if lower.contains("qwen3-asr") || lower.contains("qwen3_asr") {
        Some(("qwen3_asr", "asr"))
    } else if lower.contains("kokoro") {
        Some(("kokoro_tts", "tts"))
    } else if lower.contains("pocket-tts") || lower.contains("pocket_tts") {
        Some(("pocket_tts", "tts"))
    } else if lower.contains("chatterbox") {
        if lower.contains("turbo") {
            Some(("chatterbox_turbo", "tts"))
        } else {
            Some(("chatterbox", "tts"))
        }
    } else if lower.contains("cosyvoice") {
        Some(("cosyvoice3", "tts"))
    } else if lower.contains("irodori-tts") || lower.contains("irodori_tts") {
        if lower.contains("v5") {
            Some(("irodori_tts_v5", "tts"))
        } else {
            Some(("irodori_tts", "tts"))
        }
    } else if lower.contains("indextts") || lower.contains("index-tts") {
        Some(("index_tts2", "tts"))
    } else if lower.contains("voxcpm") {
        if lower.contains("2") {
            Some(("voxcpm2", "tts"))
        } else {
            Some(("voxcpm1", "tts"))
        }
    } else if lower.contains("f5-tts") || lower.contains("f5_tts") {
        Some(("f5_tts", "tts"))
    } else if lower.contains("chotu-tts") || lower.contains("chotu_tts") {
        Some(("chotu_tts", "tts"))
    } else if lower.contains("breezetts") || lower.contains("breeze-tts") {
        Some(("breeze_tts", "tts"))
    } else if lower.contains("vibevoice") {
        if lower.contains("asr") {
            Some(("vibevoice_asr", "asr"))
        } else {
            Some(("vibevoice", "tts"))
        }
    } else if lower.contains("zonos") {
        if lower.contains("3") {
            Some(("zonos3", "tts"))
        } else {
            Some(("zonos2", "tts"))
        }
    } else if lower.contains("fish-speech") || lower.contains("fish_audio") {
        Some(("fish_audio", "tts"))
    } else if lower.contains("soprano") {
        Some(("soprano_tts", "tts"))
    } else if lower.contains("supertonic") {
        Some(("supertonic", "tts"))
    } else if lower.contains("neutts") {
        Some(("neutts", "tts"))
    } else if lower.contains("outetts") {
        Some(("outetts", "tts"))
    } else if lower.contains("voxtral-tts") || lower.contains("voxtral_tts") {
        Some(("voxtral_tts", "tts"))
    } else if lower.contains("moss-tts") || lower.contains("moss_tts") {
        Some(("moss_tts_local", "tts"))
    } else if lower.contains("kitten-tts") || lower.contains("kittentts") {
        Some(("kitten_tts", "tts"))
    } else if lower.contains("longcat-audiodit") || lower.contains("longcat_audiodit") {
        Some(("longcat_audiodit2", "tts"))
    } else if lower.contains("xtts") {
        Some(("xtts_v2", "tts"))
    } else {
        None
    }
}

pub(crate) fn detect_audiocpp_from_gguf(
    name: &str,
    meta: Option<&GgufMemoryMeta>,
) -> Option<(String, String, Option<String>)> {
    let lower = name.to_ascii_lowercase();
    let variant = infer_audio_variant_from_name(&lower);

    if let Some(m) = meta {
        if let Some(family) = m
            .audiocpp_family
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let task =
                infer_audio_task_from_family_or_category(family, m.audiocpp_category.as_deref());
            return Some((family.to_string(), task, variant));
        }
    }

    if let Some((family, task)) = infer_audiocpp_family_from_name(&lower) {
        return Some((family.to_string(), task.to_string(), variant));
    }

    if meta
        .and_then(|m| m.architecture.as_deref())
        .is_some_and(|a| a.eq_ignore_ascii_case("audiocpp"))
    {
        return Some((String::new(), "tts".to_string(), variant));
    }

    None
}

pub(crate) fn detect_audiocpp_safetensors_dir(
    dir: &Path,
) -> Option<(String, String, Option<String>)> {
    let dir_name_lower = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let config_path = dir.join("config.json");
    if let Ok(meta) = std::fs::metadata(&config_path) {
        if meta.is_file() && meta.len() <= 512 * 1024 {
            if let Ok(raw) = std::fs::read_to_string(&config_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(spec_family) = val
                        .get("audiocpp_model_spec")
                        .or_else(|| val.get("model_spec"))
                        .and_then(|v| v.get("family"))
                        .and_then(|v| v.as_str())
                    {
                        let cat = val
                            .get("audiocpp_model_spec")
                            .or_else(|| val.get("model_spec"))
                            .and_then(|v| v.get("category"))
                            .and_then(|v| v.as_str());
                        let task = infer_audio_task_from_family_or_category(spec_family, cat);
                        let variant = val
                            .get("tts_model_type")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        return Some((spec_family.to_string(), task, variant));
                    }

                    if let Some(model_type) = val.get("model_type").and_then(|v| v.as_str()) {
                        match model_type.to_ascii_lowercase().as_str() {
                            "qwen3_tts" => {
                                let variant = val
                                    .get("tts_model_type")
                                    .and_then(|v| v.as_str())
                                    .map(str::to_string)
                                    .or_else(|| infer_audio_variant_from_name(&dir_name_lower));
                                return Some(("qwen3_tts".to_string(), "tts".to_string(), variant));
                            }
                            "qwen3_asr" => {
                                return Some(("qwen3_asr".to_string(), "asr".to_string(), None));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    // Fallback: recognize supported audio.cpp Safetensors folders by directory name
    // (skipping internal subdirectories like speech_tokenizer).
    if dir_name_lower.contains("tokenizer") || dir_name_lower.contains("vocoder") {
        return None;
    }
    infer_audiocpp_family_from_name(&dir_name_lower).map(|(family, task)| {
        (
            family.to_string(),
            task.to_string(),
            infer_audio_variant_from_name(&dir_name_lower),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_model_requires_every_part_and_counts_once() {
        let dir = tempfile::tempdir().unwrap();
        let first = "a-00001-of-00002.gguf";
        let second = "a-00002-of-00002.gguf";
        let path = dir.path().join(first);
        std::fs::write(&path, [1, 2, 3]).unwrap();
        assert_eq!(model_bytes(&path, first), None);
        std::fs::write(dir.path().join(second), [4]).unwrap();
        assert_eq!(model_bytes(&path, first), Some(4));
        assert_eq!(model_bytes(&dir.path().join(second), second), None);
    }

    fn cand(name: &str, size: u64) -> MmprojCandidate {
        MmprojCandidate {
            path: format!("C:\\models\\{name}"),
            file_name: name.to_string(),
            size_bytes: size,
        }
    }

    #[test]
    fn selects_mmproj_safely_in_single_and_shared_dirs() {
        let single_dir = vec![
            cand("mmproj-model-q8_0.gguf", 400),
            cand("mmproj-model-f16.gguf", 800),
        ];
        // Single model in dir prefers f16 over q8_0
        let best = select_best_mmproj(
            "Qwen2.5-VL-7B-Q4_K_M",
            &["Qwen2.5-VL-7B-Q4_K_M".into()],
            &single_dir,
        )
        .unwrap();
        assert_eq!(best.file_name, "mmproj-model-f16.gguf");

        // Flat shared dir with unrelated models refuses generic mmproj
        let unrelated = select_best_mmproj(
            "Llama-3-8B-Q4_K_M",
            &["Llama-3-8B-Q4_K_M".into(), "Qwen2.5-VL-7B-Q4_K_M".into()],
            &single_dir,
        );
        assert!(unrelated.is_none());

        // Flat shared dir WITH name-matched mmproj pairs accurately
        let named = vec![
            cand("Qwen2.5-VL-7B-mmproj-f16.gguf", 800),
            cand("Gemma3-12B-mmproj-bf16.gguf", 900),
        ];
        let matched = select_best_mmproj(
            "Qwen2.5-VL-7B-Q4_K_M",
            &["Llama-3-8B-Q4_K_M".into(), "Qwen2.5-VL-7B-Q4_K_M".into()],
            &named,
        )
        .unwrap();
        assert_eq!(matched.file_name, "Qwen2.5-VL-7B-mmproj-f16.gguf");
    }

    #[test]
    fn resolves_mmproj_override_auto_and_disabled() {
        assert_eq!(
            resolve_effective_mmproj(None, Some("C:\\m\\mmproj.gguf")),
            Some("C:\\m\\mmproj.gguf")
        );
        assert_eq!(
            resolve_effective_mmproj(Some(""), Some("C:\\m\\mmproj.gguf")),
            None
        );
        assert_eq!(
            resolve_effective_mmproj(Some("C:\\custom\\proj.gguf"), Some("C:\\m\\mmproj.gguf")),
            Some("C:\\custom\\proj.gguf")
        );
    }

    #[test]
    fn detects_audiocpp_gguf_and_qwen3_tts_safetensors_dir() {
        let meta = GgufMemoryMeta {
            architecture: Some("audiocpp".into()),
            audiocpp_family: Some("qwen3_tts".into()),
            audiocpp_category: Some("tts".into()),
            ..Default::default()
        };
        let detected =
            detect_audiocpp_from_gguf("qwen3-tts-12hz-1.7b-customvoice-q8_0", Some(&meta)).unwrap();
        assert_eq!(detected.0, "qwen3_tts");
        assert_eq!(detected.1, "tts");
        assert_eq!(detected.2.as_deref(), Some("custom_voice"));

        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("Qwen3-TTS-12Hz-1.7B-CustomVoice");
        let tok_dir = model_dir.join("speech_tokenizer");
        std::fs::create_dir_all(&tok_dir).unwrap();
        std::fs::write(
            model_dir.join("config.json"),
            r#"{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}"#,
        )
        .unwrap();
        std::fs::write(model_dir.join("model.safetensors"), b"stub").unwrap();
        std::fs::write(
            tok_dir.join("config.json"),
            r#"{"model_type":"qwen3_tts_tokenizer_12hz"}"#,
        )
        .unwrap();
        std::fs::write(tok_dir.join("model.safetensors"), b"stub").unwrap();

        let sf = detect_audiocpp_safetensors_dir(&model_dir).unwrap();
        assert_eq!(sf.0, "qwen3_tts");
        assert_eq!(sf.1, "tts");
        assert_eq!(sf.2.as_deref(), Some("custom_voice"));
        assert!(detect_audiocpp_safetensors_dir(&tok_dir).is_none());
    }

    #[test]
    fn pairs_betelgeuse_drafts_in_subfolder_and_prefers_mix() {
        let candidates = vec![
            DraftCandidate {
                path: "C:\\m\\drafts\\Muse-Glimmer-SoloSpec-F16.gguf".into(),
                file_name: "Muse-Glimmer-SoloSpec-F16.gguf".into(),
                size_bytes: 235_000_000,
                kind: "solospec".into(),
            },
            DraftCandidate {
                path: "C:\\m\\drafts\\Muse-Glimmer-DFlash-32223.gguf".into(),
                file_name: "Muse-Glimmer-DFlash-32223.gguf".into(),
                size_bytes: 1_190_000_000,
                kind: "dflash2".into(),
            },
            DraftCandidate {
                path: "C:\\m\\drafts\\Muse-Glimmer-DFlash-mix.gguf".into(),
                file_name: "Muse-Glimmer-DFlash-mix.gguf".into(),
                size_bytes: 1_110_000_000,
                kind: "dflash2".into(),
            },
        ];
        assert_eq!(
            detect_betelgeuse_draft_kind("muse-glimmer-dflash-mix.gguf"),
            Some("dflash2")
        );
        assert_eq!(
            detect_betelgeuse_draft_kind("muse-glimmer-solospec-f16.gguf"),
            Some("solospec")
        );
        assert_eq!(
            detect_betelgeuse_draft_kind("qwen4-35b-a3b-ud-iq4_xs.gguf"),
            None
        );
        let best = select_best_draft("Muse-Glimmer-1.5-30B-FQ4-G256", &candidates).unwrap();
        assert_eq!(best.file_name, "Muse-Glimmer-DFlash-mix.gguf");
        assert_eq!(best.kind, "dflash2");
    }
}
