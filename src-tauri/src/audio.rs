use crate::llama_swap;
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::{Duration, Instant};
use tauri::AppHandle;
use tokio_util::sync::CancellationToken;

const MAX_UPLOAD_BYTES: u64 = 100 * 1024 * 1024;
const AUDIO_REQUEST_TIMEOUT: Duration = Duration::from_secs(240);

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioSpeechTestRequest {
    pub request_id: String,
    pub model_id: String,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub voice_ref: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioSpeechTestResult {
    pub model_id: String,
    pub audio_base64: String,
    pub mime_type: String,
    pub size_bytes: usize,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioTranscriptionTestRequest {
    pub request_id: String,
    pub model_id: String,
    pub file_path: String,
    #[serde(default)]
    pub language: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioTranscriptionTestResult {
    pub model_id: String,
    pub text: String,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioModelLiveInfo {
    pub loaded: bool,
    pub voices: Vec<String>,
    pub request_options: Vec<String>,
    pub required_options: Vec<String>,
    pub languages: Vec<String>,
    pub supports_voice_id: bool,
    pub supports_language: bool,
    pub supports_instruct: bool,
    pub supports_voice_ref: bool,
}

struct PendingAudioGuard {
    state: AppState,
    request_id: String,
}

impl Drop for PendingAudioGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.pending_audio_tests.lock() {
            guard.remove(&self.request_id);
        }
    }
}

fn register_audio_test(
    state: &AppState,
    request_id: &str,
) -> (CancellationToken, PendingAudioGuard) {
    let token = CancellationToken::new();
    if let Ok(mut guard) = state.pending_audio_tests.lock() {
        if let Some(prev) = guard.insert(request_id.to_string(), token.clone()) {
            prev.cancel();
        }
    }
    (
        token,
        PendingAudioGuard {
            state: state.clone(),
            request_id: request_id.to_string(),
        },
    )
}

pub fn cancel_audio_test(state: &AppState, request_id: &str) {
    if let Ok(mut guard) = state.pending_audio_tests.lock() {
        if let Some(token) = guard.remove(request_id) {
            token.cancel();
        }
    }
}

fn router_base_url(state: &AppState) -> String {
    let (host, port) = state
        .settings
        .lock()
        .map(|s| (s.listen_host.clone(), s.listen_port))
        .unwrap_or_else(|_| ("127.0.0.1".to_string(), 8080));
    format!("http://{}:{}", host, port)
}

fn extract_http_error(status: reqwest::StatusCode, body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
        if let Some(msg) = val
            .get("error")
            .and_then(|e| e.get("message").or(Some(e)))
            .and_then(|v| v.as_str())
        {
            return format!("HTTP {}: {}", status.as_u16(), msg);
        }
        if let Some(msg) = val.get("message").and_then(|v| v.as_str()) {
            return format!("HTTP {}: {}", status.as_u16(), msg);
        }
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        format!("Request failed with HTTP {}", status.as_u16())
    } else {
        let preview: String = trimmed.chars().take(320).collect();
        format!("HTTP {}: {}", status.as_u16(), preview)
    }
}

pub async fn test_audio_speech(
    app: &AppHandle,
    state: &AppState,
    req: AudioSpeechTestRequest,
) -> Result<AudioSpeechTestResult, String> {
    let input = req.input.trim();
    if input.is_empty() {
        return Err("Enter some text to synthesize first.".to_string());
    }
    let (token, _guard) = register_audio_test(state, &req.request_id);

    llama_swap::ensure_router_running(app, state).await?;
    if token.is_cancelled() {
        return Err("Speech test cancelled.".to_string());
    }

    let mut body = serde_json::Map::new();
    body.insert(
        "model".into(),
        serde_json::Value::String(req.model_id.clone()),
    );
    body.insert("input".into(), serde_json::Value::String(input.to_string()));
    if let Some(voice) = req
        .voice
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body.insert("voice".into(), serde_json::Value::String(voice.to_string()));
    }
    if let Some(instruct) = req
        .instruct
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body.insert(
            "instruct".into(),
            serde_json::Value::String(instruct.to_string()),
        );
    }
    if let Some(voice_ref) = req
        .voice_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body.insert(
            "voice_ref".into(),
            serde_json::Value::String(voice_ref.to_string()),
        );
    }
    if let Some(ref_text) = req
        .reference_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body.insert(
            "reference_text".into(),
            serde_json::Value::String(ref_text.to_string()),
        );
    }
    if let Some(lang) = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        let mut options = serde_json::Map::new();
        options.insert(
            "language".into(),
            serde_json::Value::String(lang.to_string()),
        );
        body.insert("options".into(), serde_json::Value::Object(options));
    }

    let url = format!("{}/v1/audio/speech", router_base_url(state));
    let started = Instant::now();

    let send_fut = state
        .http_client
        .post(&url)
        .timeout(AUDIO_REQUEST_TIMEOUT)
        .json(&serde_json::Value::Object(body))
        .send();

    let resp = tokio::select! {
        _ = token.cancelled() => return Err("Speech test cancelled.".to_string()),
        res = send_fut => res.map_err(|e| format!("Speech request failed: {}", e))?,
    };

    let status = resp.status();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(';').next().unwrap_or(s).trim().to_string())
        .unwrap_or_else(|| "audio/wav".to_string());

    let bytes = tokio::select! {
        _ = token.cancelled() => return Err("Speech test cancelled.".to_string()),
        res = resp.bytes() => res.map_err(|e| format!("Failed reading speech audio: {}", e))?,
    };

    if !status.is_success() {
        return Err(extract_http_error(status, &bytes));
    }
    if bytes.is_empty() {
        return Err("Server returned an empty audio response.".to_string());
    }

    let latency_ms = started.elapsed().as_millis() as u64;
    let size_bytes = bytes.len();
    let audio_base64 = encode_base64(&bytes);

    Ok(AudioSpeechTestResult {
        model_id: req.model_id,
        audio_base64,
        mime_type: if content_type.starts_with("audio/") {
            content_type
        } else {
            "audio/wav".to_string()
        },
        size_bytes,
        latency_ms,
    })
}

pub async fn test_audio_transcription(
    app: &AppHandle,
    state: &AppState,
    req: AudioTranscriptionTestRequest,
) -> Result<AudioTranscriptionTestResult, String> {
    let path = Path::new(&req.file_path);
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Could not read audio file {}: {}", path.display(), e))?;
    if !meta.is_file() {
        return Err("Selected path is not a file.".to_string());
    }
    if meta.len() == 0 {
        return Err("Selected audio file is empty.".to_string());
    }
    if meta.len() > MAX_UPLOAD_BYTES {
        return Err("Audio file exceeds the 100 MB test upload limit.".to_string());
    }

    let (token, _guard) = register_audio_test(state, &req.request_id);
    llama_swap::ensure_router_running(app, state).await?;
    if token.is_cancelled() {
        return Err("Transcription test cancelled.".to_string());
    }

    let file_bytes = tokio::fs::read(path)
        .await
        .map_err(|e| format!("Failed reading audio file: {}", e))?;
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("audio.wav")
        .replace('"', "_");
    let mime = match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("ogg") => "audio/ogg",
        Some("m4a") => "audio/mp4",
        Some("webm") => "audio/webm",
        _ => "audio/wav",
    };

    let boundary = format!("----TonicAudioBoundary{}", uuid::Uuid::new_v4().simple());
    let mut payload = Vec::with_capacity(file_bytes.len() + 512);
    // model field
    payload.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{}\r\n",
            req.model_id
        )
        .as_bytes(),
    );
    if let Some(lang) = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        payload.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{lang}\r\n"
            )
            .as_bytes(),
        );
    }
    // file field
    payload.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    payload.extend_from_slice(&file_bytes);
    payload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let url = format!("{}/v1/audio/transcriptions", router_base_url(state));
    let started = Instant::now();

    let send_fut = state
        .http_client
        .post(&url)
        .timeout(AUDIO_REQUEST_TIMEOUT)
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(payload)
        .send();

    let resp = tokio::select! {
        _ = token.cancelled() => return Err("Transcription test cancelled.".to_string()),
        res = send_fut => res.map_err(|e| format!("Transcription request failed: {}", e))?,
    };

    let status = resp.status();
    let bytes = tokio::select! {
        _ = token.cancelled() => return Err("Transcription test cancelled.".to_string()),
        res = resp.bytes() => res.map_err(|e| format!("Failed reading transcription: {}", e))?,
    };

    if !status.is_success() {
        return Err(extract_http_error(status, &bytes));
    }

    let raw = String::from_utf8_lossy(&bytes);
    let text = serde_json::from_str::<serde_json::Value>(&raw)
        .ok()
        .and_then(|v| v.get("text").and_then(|t| t.as_str()).map(str::to_string))
        .unwrap_or_else(|| raw.trim().to_string());

    Ok(AudioTranscriptionTestResult {
        model_id: req.model_id,
        text,
        latency_ms: started.elapsed().as_millis() as u64,
    })
}

pub async fn get_audio_model_info(state: &AppState, model_id: &str) -> AudioModelLiveInfo {
    let status = llama_swap::get_router_status(state).await;
    let is_ready = status.running
        && status
            .running_model_states
            .iter()
            .any(|m| m.id == model_id && m.state == "ready");

    if !is_ready {
        return AudioModelLiveInfo {
            loaded: false,
            voices: Vec::new(),
            request_options: Vec::new(),
            required_options: Vec::new(),
            languages: Vec::new(),
            supports_voice_id: false,
            supports_language: false,
            supports_instruct: false,
            supports_voice_ref: false,
        };
    }

    let base = router_base_url(state);
    let mut voices = Vec::new();
    let mut request_options = Vec::new();
    let mut required_options = Vec::new();
    let mut languages = Vec::new();
    let mut supports_voice_id = false;
    let mut supports_language = false;
    let mut supports_instruct = false;
    let mut supports_voice_ref = false;

    let voices_url = format!("{}/upstream/{}/v1/audio/voices", base, model_id);
    if let Ok(resp) = state
        .http_client
        .get(&voices_url)
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<serde_json::Value>().await {
                if let Some(arr) = val
                    .get("voices")
                    .or_else(|| val.get("data"))
                    .and_then(|v| v.as_array())
                {
                    for item in arr {
                        let name = item
                            .as_str()
                            .or_else(|| item.get("id").and_then(|v| v.as_str()))
                            .or_else(|| item.get("name").and_then(|v| v.as_str()));
                        if let Some(n) = name.map(str::trim).filter(|s| !s.is_empty()) {
                            if !voices.iter().any(|existing: &String| existing == n) {
                                voices.push(n.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    let models_url = format!(
        "{}/upstream/{}/v1/models?include_params=true",
        base, model_id
    );
    if let Ok(resp) = state
        .http_client
        .get(&models_url)
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                let lower = text.to_ascii_lowercase();
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                    if let Some(entry) =
                        val.get("data").and_then(|v| v.as_array()).and_then(|arr| {
                            arr.iter()
                                .find(|e| e.get("id").and_then(|id| id.as_str()) == Some(model_id))
                                .or_else(|| arr.first())
                        })
                    {
                        if let Some(params) = entry
                            .get("params")
                            .or_else(|| entry.get("request_options"))
                            .or_else(|| entry.get("options").and_then(|o| o.get("request")))
                            .and_then(|v| v.as_array())
                        {
                            for p in params {
                                if let Some(name) = p.get("name").and_then(|v| v.as_str()) {
                                    let n = name.trim().to_ascii_lowercase();
                                    if !n.is_empty() && !request_options.contains(&n) {
                                        request_options.push(n.clone());
                                    }
                                    if p.get("required").and_then(|v| v.as_bool()) == Some(true)
                                        && !required_options.contains(&n)
                                    {
                                        required_options.push(n);
                                    }
                                }
                            }
                        }
                        if let Some(langs) = entry.get("languages").and_then(|v| v.as_array()) {
                            for l in langs {
                                if let Some(s) = l.as_str().map(str::trim).filter(|s| {
                                    !s.is_empty() && !s.contains(' ') && !s.contains('+')
                                }) {
                                    if !languages.iter().any(|x: &String| x.eq_ignore_ascii_case(s))
                                    {
                                        languages.push(s.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
                supports_voice_id = !voices.is_empty()
                    || request_options.iter().any(|o| o == "voice_id")
                    || lower.contains("built_in_voices");
                supports_language = request_options.iter().any(|o| o == "language");
                supports_instruct = request_options.iter().any(|o| o == "instruct")
                    || lower.contains("\"instruct\"");
                supports_voice_ref =
                    lower.contains("voice_ref") || lower.contains("speaker_reference");
            }
        }
    }

    AudioModelLiveInfo {
        loaded: true,
        voices,
        request_options,
        required_options,
        languages,
        supports_voice_id,
        supports_language,
        supports_instruct,
        supports_voice_ref,
    }
}

pub fn save_audio_bytes(path: &str, audio_base64: &str) -> Result<(), String> {
    let bytes = decode_base64(audio_base64)?;
    std::fs::write(path, bytes).map_err(|e| format!("Failed to save audio file: {}", e))
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 63) as usize] as char);
        out.push(B64_ALPHABET[(n & 63) as usize] as char);
    }
    if rem.len() == 1 {
        let n = (rem[0] as u32) << 16;
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("Invalid base64 length".to_string());
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("Invalid base64 byte: {}", b)),
        }
    };
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrips_binary_payloads() {
        for sample in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00",
        ] {
            let enc = encode_base64(sample);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, sample);
        }
    }
}
