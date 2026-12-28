use crate::llama_swap;
use crate::models::scan_local_models;
use crate::state::AppState;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;
use std::sync::OnceLock;

const CANONICAL_EFFORT_ORDER: &[&str] = &[
    "off", "none", "minimal", "low", "medium", "high", "xhigh", "max",
];

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelDefaultSampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilities {
    pub model_id: String,
    /// "live" (from llama-server /props) | "gguf" (parsed from GGUF header) | "unknown"
    pub source: String,
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    pub supports_thinking: bool,
    pub supports_enable_thinking: bool,
    pub supports_reasoning_effort: bool,
    pub reasoning_effort_levels: Vec<String>,
    pub reasoning_effort_rejected: Vec<String>,
    pub supports_system_role: bool,
    pub supports_vision: bool,
    pub default_sampling: ModelDefaultSampling,
}

impl ModelCapabilities {
    pub fn unknown(model_id: &str) -> Self {
        Self {
            model_id: model_id.to_string(),
            source: "unknown".to_string(),
            architecture: None,
            context_length: None,
            supports_thinking: false,
            supports_enable_thinking: false,
            supports_reasoning_effort: false,
            reasoning_effort_levels: Vec::new(),
            reasoning_effort_rejected: Vec::new(),
            supports_system_role: true,
            supports_vision: false,
            default_sampling: ModelDefaultSampling::default(),
        }
    }

    pub fn is_effort_supported(&self, level: &str) -> bool {
        if !self.supports_reasoning_effort {
            return false;
        }
        let normalized = level.trim().to_ascii_lowercase();
        if self
            .reasoning_effort_rejected
            .iter()
            .any(|r| r.eq_ignore_ascii_case(&normalized))
        {
            return false;
        }
        if !self.reasoning_effort_levels.is_empty() {
            return self
                .reasoning_effort_levels
                .iter()
                .any(|l| l.eq_ignore_ascii_case(&normalized));
        }
        true
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct AudioCppSpecMeta {
    #[serde(default)]
    pub tasks: Vec<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub request_options: Vec<String>,
    #[serde(default)]
    pub required_options: Vec<String>,
    #[serde(default)]
    pub languages: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GgufMemoryMeta {
    #[serde(default)]
    pub tensors: Option<tensors::Layout>,
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u32>,
    /// Exact FP16 KV-cache bytes per context token across all layers, when computable.
    pub kv_bytes_per_token_f16: Option<u64>,
    pub sliding_window: Option<u64>,
    #[serde(default)]
    pub embedding_length: Option<u64>,
    #[serde(default)]
    pub feed_forward_length: Option<u64>,
    #[serde(default)]
    pub expert_count: Option<u32>,
    #[serde(default)]
    pub expert_used_count: Option<u32>,
    #[serde(default)]
    pub expert_feed_forward_length: Option<u64>,
    #[serde(default)]
    pub expert_shared_feed_forward_length: Option<u64>,
    #[serde(default)]
    pub loop_count: Option<u32>,
    #[serde(default)]
    pub loop_start: Option<u32>,
    #[serde(default)]
    pub loop_end: Option<u32>,
    #[serde(default)]
    pub recurrent_layer_count: Option<u32>,
    #[serde(default)]
    pub total_params: Option<u64>,
    #[serde(default)]
    pub active_params_per_token: Option<u64>,
    #[serde(default)]
    pub routed_expert_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audiocpp_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audiocpp_category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audiocpp_spec: Option<AudioCppSpecMeta>,
}

#[derive(Debug, Default)]
struct GgufHeaderMeta {
    layout: Option<tensors::Layout>,
    file_type: Option<u64>,
    alignment: Option<u64>,
    architecture: Option<String>,
    audiocpp_family: Option<String>,
    audiocpp_category: Option<String>,
    audiocpp_spec: Option<AudioCppSpecMeta>,
    parameter_count: Option<u64>,
    context_length: Option<u64>,
    chat_template: Option<String>,
    block_count: Option<u32>,
    embedding_length: Option<u64>,
    feed_forward_length: Option<u64>,
    head_count: Option<u64>,
    head_count_kv: Option<u64>,
    head_count_kv_sum: Option<u64>,
    key_length: Option<u64>,
    value_length: Option<u64>,
    sliding_window: Option<u64>,
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    expert_feed_forward_length: Option<u64>,
    expert_shared_feed_forward_length: Option<u64>,
    loop_count: Option<u32>,
    loop_start: Option<u32>,
    loop_end: Option<u32>,
    recurrent_layer_count: Option<u32>,
    nextn_predict_layers: Option<u32>,
    vocab_size: Option<u64>,
}

pub fn compute_kv_bytes_per_token_f16(
    block_count: Option<u32>,
    embedding_length: Option<u64>,
    head_count: Option<u64>,
    head_count_kv: Option<u64>,
    head_count_kv_sum: Option<u64>,
    key_length: Option<u64>,
    value_length: Option<u64>,
) -> Option<u64> {
    let default_head_dim = match (embedding_length, head_count) {
        (Some(embd), Some(heads)) if heads > 0 && embd >= heads => Some(embd / heads),
        _ => None,
    };
    let dk = key_length.or(default_head_dim)?;
    let dv = value_length.or(key_length).or(default_head_dim)?;
    if dk == 0 || dv == 0 {
        return None;
    }

    let total_kv_heads = if let Some(sum) = head_count_kv_sum.filter(|&s| s > 0) {
        sum
    } else {
        let layers = block_count.filter(|&l| l > 0)? as u64;
        let kv_heads = head_count_kv.or(head_count).filter(|&h| h > 0)?;
        layers.checked_mul(kv_heads)?
    };

    // FP16 uses 2 bytes per element across K (dk) and V (dv)
    total_kv_heads
        .checked_mul(dk.checked_add(dv)?)?
        .checked_mul(2)
}

fn read_u8_le<R: Read>(r: &mut R) -> std::io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_u16_le<R: Read>(r: &mut R) -> std::io::Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_u32_le<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_gguf_int<R: Read + Seek>(r: &mut R, vtype: u32) -> std::io::Result<Option<u64>> {
    match vtype {
        0 => Ok(Some(read_u8_le(r)? as u64)),
        1 => Ok(Some((read_u8_le(r)? as i8).max(0) as u64)),
        2 => Ok(Some(read_u16_le(r)? as u64)),
        3 => Ok(Some((read_u16_le(r)? as i16).max(0) as u64)),
        4 => Ok(Some(read_u32_le(r)? as u64)),
        5 => Ok(Some((read_u32_le(r)? as i32).max(0) as u64)),
        10 => Ok(Some(read_u64_le(r)?)),
        11 => Ok(Some((read_u64_le(r)? as i64).max(0) as u64)),
        _ => {
            skip_gguf_value(r, vtype)?;
            Ok(None)
        }
    }
}

fn read_gguf_int_or_sum<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
) -> std::io::Result<(Option<u64>, Option<u64>)> {
    if vtype == 9 {
        let elem_type = read_u32_le(r)?;
        let count = read_u64_le(r)?;
        // Cap array scan to reasonable layer counts to avoid huge reads
        if count <= 1024 && matches!(elem_type, 0 | 1 | 2 | 3 | 4 | 5 | 10 | 11) {
            let mut sum: u64 = 0;
            for _ in 0..count {
                if let Some(v) = read_gguf_int(r, elem_type)? {
                    sum = sum.saturating_add(v);
                }
            }
            return Ok((None, Some(sum)));
        }
        if let Some(sz) = gguf_scalar_size(elem_type) {
            let total = (sz as u64).saturating_mul(count);
            r.seek_relative(total as i64)?;
        } else if elem_type == 8 {
            for _ in 0..count {
                skip_gguf_string(r)?;
            }
        } else {
            for _ in 0..count {
                skip_gguf_value(r, elem_type)?;
            }
        }
        return Ok((None, None));
    }
    Ok((read_gguf_int(r, vtype)?, None))
}

fn read_gguf_string<R: Read>(r: &mut R, max_len: usize) -> std::io::Result<Option<String>> {
    let len = read_u64_le(r)? as usize;
    if len > max_len {
        return Ok(None);
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn skip_gguf_string<R: Read + Seek>(r: &mut R) -> std::io::Result<()> {
    let len = read_u64_le(r)?;
    r.seek_relative(len as i64)
}

fn gguf_scalar_size(vtype: u32) -> Option<i64> {
    match vtype {
        0 | 1 | 7 => Some(1), // UINT8, INT8, BOOL
        2 | 3 => Some(2),     // UINT16, INT16
        4..=6 => Some(4),     // UINT32, INT32, FLOAT32
        10..=12 => Some(8),   // UINT64, INT64, FLOAT64
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32) -> std::io::Result<()> {
    if let Some(sz) = gguf_scalar_size(vtype) {
        return r.seek_relative(sz);
    }
    match vtype {
        8 => skip_gguf_string(r),
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            if let Some(sz) = gguf_scalar_size(elem_type) {
                let total = (sz as u64).saturating_mul(count);
                r.seek_relative(total as i64)
            } else if elem_type == 8 {
                for _ in 0..count {
                    skip_gguf_string(r)?;
                }
                Ok(())
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type)?;
                }
                Ok(())
            }
        }
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unsupported GGUF value type {}", vtype),
        )),
    }
}

fn read_gguf_bool_true_count<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
) -> std::io::Result<Option<u32>> {
    if vtype == 9 {
        let elem_type = read_u32_le(r)?;
        let count = read_u64_le(r)?;
        if elem_type == 7 && count <= 1024 {
            let mut trues = 0u32;
            for _ in 0..count {
                if read_u8_le(r)? != 0 {
                    trues += 1;
                }
            }
            return Ok(Some(trues));
        }
        if let Some(sz) = gguf_scalar_size(elem_type) {
            let total = (sz as u64).saturating_mul(count);
            r.seek_relative(total as i64)?;
        } else if elem_type == 8 {
            for _ in 0..count {
                skip_gguf_string(r)?;
            }
        } else {
            for _ in 0..count {
                skip_gguf_value(r, elem_type)?;
            }
        }
        return Ok(None);
    }
    skip_gguf_value(r, vtype)?;
    Ok(None)
}

fn read_gguf_array_len_and_skip<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
) -> std::io::Result<Option<u64>> {
    if vtype == 9 {
        let elem_type = read_u32_le(r)?;
        let count = read_u64_le(r)?;
        if let Some(sz) = gguf_scalar_size(elem_type) {
            let total = (sz as u64).saturating_mul(count);
            r.seek_relative(total as i64)?;
        } else if elem_type == 8 {
            for _ in 0..count {
                skip_gguf_string(r)?;
            }
        } else {
            for _ in 0..count {
                skip_gguf_value(r, elem_type)?;
            }
        }
        return Ok(Some(count));
    }
    skip_gguf_value(r, vtype)?;
    Ok(None)
}

fn read_gguf_header_meta_from_reader<R: Read + Seek>(
    reader: &mut R,
    include_chat_template: bool,
) -> Option<GgufHeaderMeta> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }

    let _version = read_u32_le(reader).ok()?;
    let _tensor_count = read_u64_le(reader).ok()?;
    let kv_count = read_u64_le(reader).ok()?;

    let mut meta = GgufHeaderMeta::default();

    for _ in 0..kv_count {
        let Some(key) = read_gguf_string(reader, 4096).ok().flatten() else {
            break;
        };
        let Ok(vtype) = read_u32_le(reader) else {
            break;
        };

        if key == "general.file_type" {
            meta.file_type = read_gguf_int(reader, vtype).ok().flatten();
        } else if key == "general.alignment" {
            meta.alignment = read_gguf_int(reader, vtype).ok().flatten();
        } else if key == "general.architecture" && vtype == 8 {
            meta.architecture = read_gguf_string(reader, 256).ok().flatten();
        } else if key == "audiocpp.model_spec.family" && vtype == 8 {
            meta.audiocpp_family = read_gguf_string(reader, 256).ok().flatten();
        } else if key == "audiocpp.model_spec.json" && vtype == 8 {
            if let Some(raw_spec) = read_gguf_string(reader, 256 * 1024).ok().flatten() {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_spec) {
                    if meta.audiocpp_family.is_none() {
                        meta.audiocpp_family = val
                            .get("family")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                    }
                    if meta.audiocpp_category.is_none() {
                        meta.audiocpp_category = val
                            .get("category")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                    }
                    meta.audiocpp_spec = Some(parse_audiocpp_spec_meta(&val));
                }
            }
        } else if key == "general.parameter_count" {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.parameter_count = v.or(meta.parameter_count),
                Err(_) => break,
            }
        } else if include_chat_template && key == "tokenizer.chat_template" && vtype == 8 {
            meta.chat_template = read_gguf_string(reader, 512 * 1024).ok().flatten();
        } else if key == "tokenizer.ggml.tokens" {
            match read_gguf_array_len_and_skip(reader, vtype) {
                Ok(v) => meta.vocab_size = meta.vocab_size.or(v),
                Err(_) => break,
            }
        } else if key.ends_with(".vocab_size") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.vocab_size = v.or(meta.vocab_size),
                Err(_) => break,
            }
        } else if key.ends_with(".context_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.context_length = v.or(meta.context_length),
                Err(_) => break,
            }
        } else if key.ends_with(".block_count") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.block_count = v.map(|n| n as u32).or(meta.block_count),
                Err(_) => break,
            }
        } else if key.ends_with(".embedding_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.embedding_length = v.or(meta.embedding_length),
                Err(_) => break,
            }
        } else if key.ends_with(".expert_feed_forward_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.expert_feed_forward_length = v.or(meta.expert_feed_forward_length),
                Err(_) => break,
            }
        } else if key.ends_with(".expert_shared_feed_forward_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => {
                    meta.expert_shared_feed_forward_length =
                        v.or(meta.expert_shared_feed_forward_length);
                }
                Err(_) => break,
            }
        } else if key.ends_with(".feed_forward_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.feed_forward_length = v.or(meta.feed_forward_length),
                Err(_) => break,
            }
        } else if key.ends_with(".expert_count") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.expert_count = v.map(|n| n as u32).or(meta.expert_count),
                Err(_) => break,
            }
        } else if key.ends_with(".expert_used_count") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.expert_used_count = v.map(|n| n as u32).or(meta.expert_used_count),
                Err(_) => break,
            }
        } else if key.ends_with(".loop.count") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.loop_count = v.map(|n| n as u32).or(meta.loop_count),
                Err(_) => break,
            }
        } else if key.ends_with(".loop.start") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.loop_start = v.map(|n| n as u32).or(meta.loop_start),
                Err(_) => break,
            }
        } else if key.ends_with(".loop.end") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.loop_end = v.map(|n| n as u32).or(meta.loop_end),
                Err(_) => break,
            }
        } else if key.ends_with(".nextn_predict_layers") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => {
                    meta.nextn_predict_layers = v.map(|n| n as u32).or(meta.nextn_predict_layers);
                }
                Err(_) => break,
            }
        } else if key.ends_with(".attention.recurrent_layers") {
            match read_gguf_bool_true_count(reader, vtype) {
                Ok(v) => meta.recurrent_layer_count = v.or(meta.recurrent_layer_count),
                Err(_) => break,
            }
        } else if key.ends_with(".attention.head_count") {
            match read_gguf_int_or_sum(reader, vtype) {
                Ok((scalar, sum)) => {
                    if scalar.is_some() {
                        meta.head_count = scalar;
                    } else if let (Some(total), Some(blocks)) =
                        (sum, meta.block_count.filter(|&b| b > 0))
                    {
                        meta.head_count = Some((total / blocks as u64).max(1));
                    }
                }
                Err(_) => break,
            }
        } else if key.ends_with(".attention.head_count_kv") {
            match read_gguf_int_or_sum(reader, vtype) {
                Ok((scalar, sum)) => {
                    if scalar.is_some() {
                        meta.head_count_kv = scalar;
                    }
                    if sum.is_some() {
                        meta.head_count_kv_sum = sum;
                    }
                }
                Err(_) => break,
            }
        } else if key.ends_with(".attention.key_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.key_length = v.or(meta.key_length),
                Err(_) => break,
            }
        } else if key.ends_with(".attention.value_length") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.value_length = v.or(meta.value_length),
                Err(_) => break,
            }
        } else if key.ends_with(".attention.sliding_window") {
            match read_gguf_int(reader, vtype) {
                Ok(v) => meta.sliding_window = v.or(meta.sliding_window),
                Err(_) => break,
            }
        } else if skip_gguf_value(reader, vtype).is_err() {
            break;
        }
    }

    if !include_chat_template {
        meta.layout = tensors::inspect(
            reader,
            _tensor_count,
            meta.alignment.unwrap_or(32),
            meta.file_type,
        );
    }
    Some(meta)
}
mod tensors;

fn parse_audiocpp_spec_meta(val: &serde_json::Value) -> AudioCppSpecMeta {
    let mut out = AudioCppSpecMeta::default();

    if let Some(arr) = val.get("tasks").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let lower = s.to_ascii_lowercase();
                if !out.tasks.contains(&lower) {
                    out.tasks.push(lower);
                }
            }
        }
    }

    if let Some(obj) = val.get("capabilities").and_then(|v| v.as_object()) {
        for vals in obj.values() {
            if let Some(arr) = vals.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        let lower = s.to_ascii_lowercase();
                        if !out.capabilities.contains(&lower) {
                            out.capabilities.push(lower);
                        }
                    }
                }
            }
        }
    }

    if let Some(arr) = val
        .get("options")
        .and_then(|o| o.get("request"))
        .and_then(|v| v.as_array())
    {
        for item in arr {
            let Some(name) = item
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if !out.request_options.contains(&lower) {
                out.request_options.push(lower.clone());
            }
            if item.get("required").and_then(|v| v.as_bool()) == Some(true)
                && !out.required_options.contains(&lower)
            {
                out.required_options.push(lower);
            }
        }
    }

    if let Some(arr) = val.get("languages").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            // Skip descriptive summaries such as "80+ languages"
            if s.contains(' ') || s.contains('+') {
                continue;
            }
            if !out.languages.iter().any(|l| l.eq_ignore_ascii_case(s)) {
                out.languages.push(s.to_string());
            }
        }
    }

    out
}

fn read_gguf_header_meta_opts(path: &Path, include_chat_template: bool) -> Option<GgufHeaderMeta> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    read_gguf_header_meta_from_reader(&mut reader, include_chat_template)
}

fn read_gguf_header_meta(path: &Path) -> Option<GgufHeaderMeta> {
    read_gguf_header_meta_opts(path, true)
}

/// Estimates total parameters, active parameters per token, and routed-expert parameter fraction
/// directly from GGUF architectural dimensions.
pub fn estimate_params_and_active(
    meta: &GgufMemoryMeta,
    nextn_predict_layers: Option<u32>,
    vocab_size: Option<u64>,
    head_count: Option<u64>,
    head_count_kv: Option<u64>,
    key_length: Option<u64>,
    value_length: Option<u64>,
) -> (Option<u64>, Option<u64>, Option<f64>) {
    let total_blocks = match meta.block_count.filter(|&b| b > 0) {
        Some(b) => b as u64,
        None => return (meta.total_params, meta.active_params_per_token, None),
    };
    let active_blocks = total_blocks
        .saturating_sub(nextn_predict_layers.unwrap_or(0) as u64)
        .max(1);
    let d_model = match meta.embedding_length.filter(|&d| d > 0) {
        Some(d) => d,
        None => return (meta.total_params, meta.active_params_per_token, None),
    };

    // Estimate per-layer attention/SSM projection parameters (Q, K, V, O).
    let heads = head_count.unwrap_or(16).max(1);
    let kv_heads = head_count_kv.unwrap_or(heads).min(heads).max(1);
    let head_dim = key_length.unwrap_or((d_model / heads).max(64));
    let val_dim = value_length.unwrap_or(head_dim);
    let attn_per_layer = d_model
        .saturating_mul(heads.saturating_mul(head_dim)) // Q
        .saturating_add(d_model.saturating_mul(kv_heads.saturating_mul(head_dim))) // K
        .saturating_add(d_model.saturating_mul(kv_heads.saturating_mul(val_dim))) // V
        .saturating_add(heads.saturating_mul(val_dim).saturating_mul(d_model)); // O

    // Embedding + LM head (use vocab_size if known, else typical 152k fallback).
    let vocab = vocab_size.unwrap_or(151_936);
    let embed_and_head = 2u64.saturating_mul(vocab).saturating_mul(d_model);

    // Loop multiplier: if blocks [loop_start..loop_end) execute `loop_count` times per token.
    let loop_count = meta.loop_count.filter(|&c| c > 1).unwrap_or(1) as u64;
    let looped_blocks = if loop_count > 1 {
        let start = meta.loop_start.unwrap_or(0) as u64;
        let end = meta
            .loop_end
            .map(|e| e as u64)
            .unwrap_or(active_blocks)
            .min(active_blocks);
        end.saturating_sub(start)
    } else {
        0
    };
    let effective_layer_passes = active_blocks
        .saturating_sub(looped_blocks)
        .saturating_add(looped_blocks.saturating_mul(loop_count));

    let expert_count = meta.expert_count.filter(|&e| e > 1).map(|e| e as u64);
    if let Some(n_exp) = expert_count {
        let n_used = meta
            .expert_used_count
            .filter(|&u| u > 0)
            .map(|u| (u as u64).min(n_exp))
            .unwrap_or(2);
        let exp_ffn = meta
            .expert_feed_forward_length
            .or(meta.feed_forward_length)
            .unwrap_or(d_model / 2);
        let shared_ffn = meta.expert_shared_feed_forward_length.unwrap_or(0);

        // SwiGLU FFN has 3 matrices: gate, up, down -> 3 * d_model * ffn_dim
        let one_expert_params = 3u64.saturating_mul(d_model).saturating_mul(exp_ffn);
        let shared_ffn_params = 3u64.saturating_mul(d_model).saturating_mul(shared_ffn);
        let router_params = d_model.saturating_mul(n_exp);

        let routed_total = total_blocks
            .saturating_mul(n_exp)
            .saturating_mul(one_expert_params);
        let non_routed_per_layer = attn_per_layer
            .saturating_add(shared_ffn_params)
            .saturating_add(router_params);
        let est_total = embed_and_head
            .saturating_add(total_blocks.saturating_mul(non_routed_per_layer))
            .saturating_add(routed_total);
        let total_params = meta.total_params.or(Some(est_total));

        let active_per_layer =
            non_routed_per_layer.saturating_add(n_used.saturating_mul(one_expert_params));
        let active_params =
            embed_and_head.saturating_add(effective_layer_passes.saturating_mul(active_per_layer));

        let denom = est_total.max(1) as f64;
        let routed_fraction = (routed_total as f64 / denom).clamp(0.0, 0.99);
        (total_params, Some(active_params), Some(routed_fraction))
    } else {
        let ffn_dim = meta.feed_forward_length.unwrap_or(d_model * 3);
        let ffn_per_layer = 3u64.saturating_mul(d_model).saturating_mul(ffn_dim);
        let per_layer = attn_per_layer.saturating_add(ffn_per_layer);
        let est_total = embed_and_head.saturating_add(total_blocks.saturating_mul(per_layer));
        let total_params = meta.total_params.or(Some(est_total));
        let active_params = if loop_count > 1 {
            embed_and_head.saturating_add(effective_layer_passes.saturating_mul(per_layer))
        } else {
            total_params.unwrap_or(est_total)
        };
        (total_params, Some(active_params), Some(0.0))
    }
}

fn build_gguf_memory_meta(meta: GgufHeaderMeta) -> GgufMemoryMeta {
    let effective_kv_blocks = match (meta.block_count, meta.recurrent_layer_count) {
        (Some(total), Some(rec)) if rec < total => Some(total - rec),
        (b, _) => b,
    };
    let kv_bytes_per_token_f16 = compute_kv_bytes_per_token_f16(
        effective_kv_blocks,
        meta.embedding_length,
        meta.head_count,
        meta.head_count_kv,
        meta.head_count_kv_sum,
        meta.key_length,
        meta.value_length,
    );
    let mut out = GgufMemoryMeta {
        tensors: meta.layout,
        architecture: meta.architecture,
        context_length: meta.context_length,
        block_count: meta.block_count,
        kv_bytes_per_token_f16,
        sliding_window: meta.sliding_window,
        embedding_length: meta.embedding_length,
        feed_forward_length: meta.feed_forward_length,
        expert_count: meta.expert_count,
        expert_used_count: meta.expert_used_count,
        expert_feed_forward_length: meta.expert_feed_forward_length,
        expert_shared_feed_forward_length: meta.expert_shared_feed_forward_length,
        loop_count: meta.loop_count,
        loop_start: meta.loop_start,
        loop_end: meta.loop_end,
        recurrent_layer_count: meta.recurrent_layer_count,
        total_params: meta.parameter_count,
        active_params_per_token: None,
        routed_expert_fraction: None,
        audiocpp_family: meta.audiocpp_family,
        audiocpp_category: meta.audiocpp_category,
        audiocpp_spec: meta.audiocpp_spec,
    };
    let (total_params, active_params, routed_fraction) = estimate_params_and_active(
        &out,
        meta.nextn_predict_layers,
        meta.vocab_size,
        meta.head_count,
        meta.head_count_kv,
        meta.key_length,
        meta.value_length,
    );
    if out.recurrent_layer_count.is_some() && out.recurrent_layer_count == out.block_count {
        out.kv_bytes_per_token_f16 = Some(0);
    }
    out.total_params = total_params;
    out.active_params_per_token = active_params;
    out.routed_expert_fraction = routed_fraction;
    out
}

pub fn read_gguf_memory_meta(path: &Path) -> Option<GgufMemoryMeta> {
    let meta = read_gguf_header_meta_opts(path, false)?;
    Some(build_gguf_memory_meta(meta))
}

pub fn read_gguf_memory_meta_from_bytes(bytes: &[u8]) -> Option<GgufMemoryMeta> {
    let mut cursor = Cursor::new(bytes);
    let meta = read_gguf_header_meta_from_reader(&mut cursor, false)?;
    if meta.architecture.is_none() && meta.block_count.is_none() && meta.embedding_length.is_none()
    {
        return None;
    }
    Some(build_gguf_memory_meta(meta))
}

fn extract_effort_levels_from_template(template: &str) -> Vec<String> {
    static MAP_RE: OnceLock<Regex> = OnceLock::new();
    static KEY_RE: OnceLock<Regex> = OnceLock::new();
    static IN_LIST_RE: OnceLock<Regex> = OnceLock::new();
    static CMP_RE: OnceLock<Regex> = OnceLock::new();

    let map_re = MAP_RE
        .get_or_init(|| Regex::new(r"(?is)(?:reasoning_)?effort_map\s*=\s*\{([^}]+)\}").unwrap());
    let key_re = KEY_RE.get_or_init(|| Regex::new(r#"['"]([a-zA-Z0-9_-]+)['"]\s*:"#).unwrap());
    let in_list_re = IN_LIST_RE.get_or_init(|| {
        Regex::new(r"(?is)reasoning_effort\s+(?:not\s+)?in\s*[\[\(]([^\]\)]+)[\]\)]").unwrap()
    });
    let cmp_re = CMP_RE.get_or_init(|| {
        Regex::new(r#"(?is)reasoning_effort\s*==\s*['"]([a-zA-Z0-9_-]+)['"]"#).unwrap()
    });

    let mut found: HashSet<String> = HashSet::new();

    // 1. Look for effort_map / reasoning_effort_map dictionary keys
    for cap in map_re.captures_iter(template) {
        if let Some(body) = cap.get(1) {
            for kcap in key_re.captures_iter(body.as_str()) {
                if let Some(k) = kcap.get(1) {
                    let lower = k.as_str().to_ascii_lowercase();
                    if CANONICAL_EFFORT_ORDER.contains(&lower.as_str()) {
                        found.insert(lower);
                    }
                }
            }
        }
    }

    // 2. Look for `reasoning_effort in ['low', 'medium', 'high']`
    if found.is_empty() {
        static QUOTED_RE: OnceLock<Regex> = OnceLock::new();
        let quoted_re =
            QUOTED_RE.get_or_init(|| Regex::new(r#"['"]([a-zA-Z0-9_-]+)['"]"#).unwrap());
        for cap in in_list_re.captures_iter(template) {
            if let Some(body) = cap.get(1) {
                for qcap in quoted_re.captures_iter(body.as_str()) {
                    if let Some(k) = qcap.get(1) {
                        let lower = k.as_str().to_ascii_lowercase();
                        if CANONICAL_EFFORT_ORDER.contains(&lower.as_str()) {
                            found.insert(lower);
                        }
                    }
                }
            }
        }
    }

    // 3. Look for direct comparisons `reasoning_effort == 'low'`
    if found.is_empty() {
        for cap in cmp_re.captures_iter(template) {
            if let Some(k) = cap.get(1) {
                let lower = k.as_str().to_ascii_lowercase();
                if CANONICAL_EFFORT_ORDER.contains(&lower.as_str()) {
                    found.insert(lower);
                }
            }
        }
    }

    // Return in canonical lowest-to-highest order
    CANONICAL_EFFORT_ORDER
        .iter()
        .filter(|lvl| found.contains(**lvl))
        .map(|s| s.to_string())
        .collect()
}

pub fn analyze_chat_template(model_id: &str, template: &str) -> ModelCapabilities {
    static ENABLE_THINKING_RE: OnceLock<Regex> = OnceLock::new();
    static REASONING_EFFORT_RE: OnceLock<Regex> = OnceLock::new();

    let enable_re = ENABLE_THINKING_RE.get_or_init(|| Regex::new(r"\benable_thinking\b").unwrap());
    let effort_re =
        REASONING_EFFORT_RE.get_or_init(|| Regex::new(r"\breasoning_effort\b").unwrap());

    let supports_enable_thinking = enable_re.is_match(template);
    let supports_reasoning_effort = effort_re.is_match(template);

    let mut reasoning_effort_levels = if supports_reasoning_effort {
        extract_effort_levels_from_template(template)
    } else {
        Vec::new()
    };

    let mut reasoning_effort_rejected = Vec::new();
    if supports_reasoning_effort {
        if !reasoning_effort_levels.is_empty() {
            if !reasoning_effort_levels.iter().any(|l| l == "none")
                && template.contains("raise_exception")
            {
                reasoning_effort_rejected.push("none".to_string());
            }
        } else {
            // Template mentions reasoning_effort without a recognizable static map/list
            reasoning_effort_levels =
                vec!["low".to_string(), "medium".to_string(), "high".to_string()];
        }
    }

    let supports_thinking = supports_enable_thinking
        || supports_reasoning_effort
        || template.contains("<think>")
        || template.contains("</think>")
        || template.contains("reasoning_content")
        || template.contains("content_thinking");

    let supports_vision = template.contains("<|vision_start|>")
        || template.contains("<|content_image|>")
        || template.contains("<|patch|>")
        || template.contains("image_url");

    ModelCapabilities {
        model_id: model_id.to_string(),
        source: "gguf".to_string(),
        architecture: None,
        context_length: None,
        supports_thinking,
        supports_enable_thinking,
        supports_reasoning_effort,
        reasoning_effort_levels,
        reasoning_effort_rejected,
        supports_system_role: true,
        supports_vision,
        default_sampling: ModelDefaultSampling::default(),
    }
}

fn inspect_gguf_capabilities(model_id: &str, file_path: &str, task: &str) -> ModelCapabilities {
    let mut caps = ModelCapabilities::unknown(model_id);
    caps.supports_vision = task == "vision";

    if !file_path.to_ascii_lowercase().ends_with(".gguf") {
        return caps;
    }

    let Some(meta) = read_gguf_header_meta(Path::new(file_path)) else {
        return caps;
    };

    if let Some(template) = &meta.chat_template {
        caps = analyze_chat_template(model_id, template);
    } else {
        caps.source = "gguf".to_string();
    }

    caps.architecture = meta.architecture;
    caps.context_length = meta.context_length;
    if task == "vision" {
        caps.supports_vision = true;
    }
    caps
}

fn clean_f64(val: Option<&serde_json::Value>) -> Option<f64> {
    let n = val?.as_f64()?;
    if !n.is_finite() {
        return None;
    }
    // Round float32 noise like 0.800000011920929 -> 0.8
    Some((n * 1000.0).round() / 1000.0)
}

pub fn merge_live_props(base: &ModelCapabilities, props: &serde_json::Value) -> ModelCapabilities {
    let mut out = base.clone();
    out.source = "live".to_string();

    if let Some(caps) = props.get("chat_template_caps") {
        if let Some(v) = caps.get("supports_system_role").and_then(|v| v.as_bool()) {
            out.supports_system_role = v;
        }
        if let Some(v) = caps
            .get("supports_reasoning_effort")
            .and_then(|v| v.as_bool())
        {
            out.supports_reasoning_effort = v;
        }
        if let Some(arr) = caps
            .get("reasoning_effort_levels")
            .and_then(|v| v.as_array())
        {
            let levels: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            if out.supports_reasoning_effort || !levels.is_empty() {
                out.reasoning_effort_levels = levels;
                if !out.reasoning_effort_levels.is_empty() {
                    out.supports_reasoning_effort = true;
                }
            }
        }
        if let Some(arr) = caps
            .get("reasoning_effort_rejected")
            .and_then(|v| v.as_array())
        {
            out.reasoning_effort_rejected = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
        }
    }

    if let Some(modalities) = props.get("modalities") {
        if let Some(v) = modalities.get("vision").and_then(|v| v.as_bool()) {
            out.supports_vision = v;
        }
    }

    if let Some(dgs) = props.get("default_generation_settings") {
        if let Some(n_ctx) = dgs.get("n_ctx").and_then(|v| v.as_u64()) {
            if n_ctx > 0 {
                out.context_length = Some(n_ctx);
            }
        }
        if let Some(params) = dgs.get("params") {
            out.default_sampling = ModelDefaultSampling {
                temperature: clean_f64(params.get("temperature")),
                top_p: clean_f64(params.get("top_p")),
                min_p: clean_f64(params.get("min_p")),
                top_k: params
                    .get("top_k")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32),
                repeat_penalty: clean_f64(params.get("repeat_penalty")),
                presence_penalty: clean_f64(params.get("presence_penalty")),
            };
        }
    }

    if out.supports_reasoning_effort || out.supports_enable_thinking {
        out.supports_thinking = true;
    }

    out
}

pub async fn get_model_capabilities(state: &AppState, model_id: &str) -> ModelCapabilities {
    if model_id.trim().is_empty() {
        return ModelCapabilities::unknown(model_id);
    }

    // Check if the model is currently running in llama-swap (never trigger an on-demand load).
    let router = llama_swap::get_router_status(state).await;
    with_status(state, model_id, &router).await
}
pub async fn with_status(
    state: &AppState,
    model_id: &str,
    router: &llama_swap::RouterStatus,
) -> ModelCapabilities {
    let is_running = router.running
        && router
            .running_model_states
            .iter()
            .any(|m| m.id == model_id && m.state == "ready");

    // Check cache first
    let cached = state.model_capabilities_cache.lock().ok().and_then(|m| {
        m.get(model_id)
            .filter(|(at, c)| at.elapsed().as_secs() < 60 && (c.source != "live" || is_running))
            .map(|(_, c)| c.clone())
    });

    if let Some(ref c) = cached {
        if c.source == "live" || !is_running {
            return c.clone();
        }
    }

    // Build offline GGUF baseline if we don't have one yet
    let base = if let Some(c) = cached {
        c
    } else {
        let owned = state.clone();
        let id = model_id.to_owned();
        tokio::task::spawn_blocking(move || {
            let state = &owned;
            let model_id = id.as_str();
            let local_models = scan_local_models(state);
            if let Some(m) = local_models.into_iter().find(|m| m.id == model_id) {
                let mut caps = inspect_gguf_capabilities(model_id, &m.file_path, &m.task);
                if crate::inventory::resolve_effective_mmproj(
                    m.mmproj_path.as_deref(),
                    m.detected_mmproj_path.as_deref(),
                )
                .is_some()
                {
                    caps.supports_vision = true;
                }
                caps
            } else {
                ModelCapabilities::unknown(model_id)
            }
        })
        .await
        .unwrap_or_else(|_| ModelCapabilities::unknown(model_id))
    };

    // Upgrade with live /upstream/<model_id>/props when already running
    let result = if is_running {
        let (host, port) = state
            .settings
            .lock()
            .map(|s| (s.listen_host.clone(), s.listen_port))
            .unwrap_or_else(|_| ("127.0.0.1".to_string(), 8080));
        let url = format!(
            "http://{}:{}/upstream/{}/props",
            llama_swap::local_connect_host(&host),
            port,
            model_id
        );
        match state
            .http_client
            .get(&url)
            .timeout(std::time::Duration::from_secs(2))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<serde_json::Value>().await {
                    Ok(props) => merge_live_props(&base, &props),
                    Err(_) => base,
                }
            }
            _ => base,
        }
    } else {
        base
    };

    if let Ok(mut cache) = state.model_capabilities_cache.lock() {
        cache.insert(
            model_id.to_string(),
            (std::time::Instant::now(), result.clone()),
        );
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_qwen35_enable_thinking_template() {
        let tpl = r#"
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
"#;
        let caps = analyze_chat_template("qwen35", tpl);
        assert!(caps.supports_thinking);
        assert!(caps.supports_enable_thinking);
        assert!(!caps.supports_reasoning_effort);
        assert!(caps.reasoning_effort_levels.is_empty());
    }

    #[test]
    fn analyzes_inkling2_reasoning_effort_template() {
        let tpl = r#"
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " ~ eff -}}
"#;
        let caps = analyze_chat_template("inkling2", tpl);
        assert!(caps.supports_thinking);
        assert!(!caps.supports_enable_thinking);
        assert!(caps.supports_reasoning_effort);
        assert_eq!(
            caps.reasoning_effort_levels,
            vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        );
        assert!(caps.is_effort_supported("none"));
        assert!(caps.is_effort_supported("medium"));
    }

    #[test]
    fn analyzes_muse_glimmer_template_rejecting_none() {
        let tpl = r#"
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}
{%- endif -%}
"#;
        let caps = analyze_chat_template("muse-glimmer", tpl);
        assert!(caps.supports_thinking);
        assert!(!caps.supports_enable_thinking);
        assert!(caps.supports_reasoning_effort);
        assert_eq!(
            caps.reasoning_effort_levels,
            vec!["low", "medium", "high", "xhigh"]
        );
        assert_eq!(caps.reasoning_effort_rejected, vec!["none"]);
        assert!(!caps.is_effort_supported("none"));
        assert!(caps.is_effort_supported("low"));
    }

    #[test]
    fn analyzes_qwen4_enable_thinking_and_off_effort_template() {
        let tpl = r#"
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
"#;
        let caps = analyze_chat_template("qwen4", tpl);
        assert!(caps.supports_thinking);
        assert!(caps.supports_enable_thinking);
        assert!(caps.supports_reasoning_effort);
        assert_eq!(
            caps.reasoning_effort_levels,
            vec!["off", "low", "high", "xhigh"]
        );
        assert_eq!(caps.reasoning_effort_rejected, vec!["none"]);
        assert!(caps.is_effort_supported("off"));
        assert!(!caps.is_effort_supported("none"));
    }

    #[test]
    fn analyzes_non_thinking_chatml_template() {
        let tpl = r#"
{%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endfor %}
"#;
        let caps = analyze_chat_template("plain-chatml", tpl);
        assert!(!caps.supports_thinking);
        assert!(!caps.supports_enable_thinking);
        assert!(!caps.supports_reasoning_effort);
    }

    #[test]
    fn merges_live_props_into_gguf_capabilities() {
        let base = ModelCapabilities {
            model_id: "muse".to_string(),
            source: "gguf".to_string(),
            architecture: Some("muse-glimmer".to_string()),
            context_length: Some(32768),
            supports_thinking: true,
            supports_enable_thinking: false,
            supports_reasoning_effort: true,
            reasoning_effort_levels: vec!["low".into(), "high".into()],
            reasoning_effort_rejected: vec![],
            supports_system_role: true,
            supports_vision: false,
            default_sampling: ModelDefaultSampling::default(),
        };

        let props = serde_json::json!({
            "chat_template_caps": {
                "supports_system_role": true,
                "supports_reasoning_effort": true,
                "reasoning_effort_levels": ["low", "medium", "high", "xhigh"],
                "reasoning_effort_rejected": ["none"]
            },
            "modalities": { "vision": true },
            "default_generation_settings": {
                "n_ctx": 131072,
                "params": {
                    "temperature": 0.800000011920929,
                    "top_p": 0.949999988079071,
                    "min_p": 0.05000000074505806,
                    "top_k": 40,
                    "repeat_penalty": 1.0,
                    "presence_penalty": 0.0
                }
            }
        });

        let merged = merge_live_props(&base, &props);
        assert_eq!(merged.source, "live");
        assert_eq!(merged.context_length, Some(131072));
        assert!(merged.supports_vision);
        assert_eq!(
            merged.reasoning_effort_levels,
            vec!["low", "medium", "high", "xhigh"]
        );
        assert_eq!(merged.reasoning_effort_rejected, vec!["none"]);
        assert_eq!(merged.default_sampling.temperature, Some(0.8));
        assert_eq!(merged.default_sampling.top_p, Some(0.95));
        assert_eq!(merged.default_sampling.min_p, Some(0.05));
        assert_eq!(merged.default_sampling.top_k, Some(40));
    }

    #[test]
    fn computes_exact_kv_bytes_per_token_f16() {
        // Llama-3 8B: 32 layers, 32 heads, 8 KV heads, 4096 embd -> head_dim 128 -> 128 KiB/tok
        assert_eq!(
            compute_kv_bytes_per_token_f16(
                Some(32),
                Some(4096),
                Some(32),
                Some(8),
                None,
                None,
                None
            ),
            Some(131_072)
        );
        // Qwen2.5 7B: 28 layers, 28 heads, 4 KV heads, 3584 embd -> head_dim 128 -> 56 KiB/tok
        assert_eq!(
            compute_kv_bytes_per_token_f16(
                Some(28),
                Some(3584),
                Some(28),
                Some(4),
                None,
                None,
                None
            ),
            Some(57_344)
        );
        // Llama-3.3 70B: 80 layers, 64 heads, 8 KV heads, 8192 embd -> 320 KiB/tok
        assert_eq!(
            compute_kv_bytes_per_token_f16(
                Some(80),
                Some(8192),
                Some(64),
                Some(8),
                None,
                None,
                None
            ),
            Some(327_680)
        );
        // Hybrid variable KV-head array: total 100 KV heads across layers, explicit dk=128 dv=64
        assert_eq!(
            compute_kv_bytes_per_token_f16(
                Some(32),
                None,
                None,
                None,
                Some(100),
                Some(128),
                Some(64)
            ),
            Some(100 * (128 + 64) * 2)
        );
    }

    #[test]
    fn estimates_dense_moe_and_looped_active_params() {
        // Qwen4-35B-A3B style MoE: 41 blocks (1 nextn), d=2048, 256 experts (8 used), exp_ffn=512
        let qwen_moe = GgufMemoryMeta {
            architecture: Some("qwen4exp".into()),
            block_count: Some(41),
            embedding_length: Some(2048),
            expert_count: Some(256),
            expert_used_count: Some(8),
            expert_feed_forward_length: Some(512),
            expert_shared_feed_forward_length: Some(512),
            ..Default::default()
        };
        let (total, active, routed_frac) = estimate_params_and_active(
            &qwen_moe,
            Some(1),
            Some(151_936),
            Some(16),
            Some(2),
            None,
            None,
        );
        let total = total.unwrap();
        let active = active.unwrap();
        let routed_frac = routed_frac.unwrap();
        assert!(total > 30_000_000_000 && total < 40_000_000_000);
        assert!(active > 1_500_000_000 && active < 3_500_000_000);
        assert!(routed_frac > 0.85);

        // Muse-Glimmer 30B Dense: 52 blocks, d=6656, ffn=19968
        let dense_30b = GgufMemoryMeta {
            architecture: Some("muse-glimmer".into()),
            block_count: Some(52),
            embedding_length: Some(6656),
            feed_forward_length: Some(19968),
            ..Default::default()
        };
        let (d_total, d_active, d_frac) = estimate_params_and_active(
            &dense_30b,
            None,
            Some(151_936),
            Some(32),
            Some(2),
            None,
            None,
        );
        assert_eq!(d_total, d_active);
        assert_eq!(d_frac, Some(0.0));
        assert!(d_total.unwrap() > 25_000_000_000);

        // Inkling-2-Mini Looped MoE: 24 blocks, loop [6..18) x3 -> 48 effective layers
        let looped_moe = GgufMemoryMeta {
            architecture: Some("inkling2_loop".into()),
            block_count: Some(24),
            embedding_length: Some(2304),
            expert_count: Some(128),
            expert_used_count: Some(8),
            expert_feed_forward_length: Some(1152),
            loop_count: Some(3),
            loop_start: Some(6),
            loop_end: Some(18),
            ..Default::default()
        };
        let (l_total, l_active, l_frac) = estimate_params_and_active(
            &looped_moe,
            None,
            Some(201_024),
            Some(24),
            Some(8),
            Some(128),
            Some(128),
        );
        assert!(l_total.unwrap() > 20_000_000_000);
        assert!(l_active.unwrap() > 3_500_000_000);
        assert!(l_frac.unwrap() > 0.8);
    }

    #[test]
    fn parses_gguf_memory_meta_from_bytes() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&6u64.to_le_bytes()); // kv_count

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };
        let push_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };

        push_kv_str(&mut buf, "general.architecture", "qwen3moe");
        push_kv_u32(&mut buf, "qwen3moe.block_count", 48);
        push_kv_u32(&mut buf, "qwen3moe.embedding_length", 2048);
        push_kv_u32(&mut buf, "qwen3moe.expert_count", 128);
        push_kv_u32(&mut buf, "qwen3moe.expert_used_count", 8);
        push_kv_u32(&mut buf, "qwen3moe.expert_feed_forward_length", 768);

        let meta = read_gguf_memory_meta_from_bytes(&buf).expect("should parse synthetic gguf");
        assert_eq!(meta.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(meta.expert_count, Some(128));
        assert_eq!(meta.expert_used_count, Some(8));
        assert!(meta.total_params.unwrap_or(0) > 25_000_000_000);
        assert!(meta.active_params_per_token.unwrap_or(0) < 4_500_000_000);
    }

    #[test]
    fn parses_audiocpp_spec_capabilities_and_request_options() {
        let kokoro: serde_json::Value = serde_json::json!({
            "family": "kokoro_tts",
            "category": "tts",
            "tasks": ["tts"],
            "capabilities": { "tts": ["built_in_voices", "long_form"] },
            "languages": ["en-us", "en-gb", "zh"],
            "options": {
                "request": [
                    { "name": "voice_id", "required": false },
                    { "name": "language", "required": false },
                    { "name": "speed", "required": false }
                ]
            }
        });
        let spec = parse_audiocpp_spec_meta(&kokoro);
        assert_eq!(spec.tasks, vec!["tts"]);
        assert!(spec.capabilities.contains(&"built_in_voices".to_string()));
        assert!(spec.request_options.contains(&"voice_id".to_string()));
        assert!(spec.request_options.contains(&"language".to_string()));
        assert!(!spec.request_options.contains(&"instruct".to_string()));
        assert_eq!(spec.languages, vec!["en-us", "en-gb", "zh"]);

        let f5: serde_json::Value = serde_json::json!({
            "family": "f5_tts",
            "category": "tts",
            "tasks": ["tts", "clone"],
            "capabilities": { "clone": ["speaker_reference"] },
            "languages": ["en", "80+ languages"],
            "options": {
                "request": [
                    { "name": "reference_text", "required": true },
                    { "name": "speed", "required": false }
                ]
            }
        });
        let f5_spec = parse_audiocpp_spec_meta(&f5);
        assert!(f5_spec
            .capabilities
            .contains(&"speaker_reference".to_string()));
        assert_eq!(f5_spec.required_options, vec!["reference_text"]);
        assert_eq!(f5_spec.languages, vec!["en"]);
    }
}
