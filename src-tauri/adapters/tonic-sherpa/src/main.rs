//! Standalone HTTP/WebSocket readiness & OpenAI-transcription shim for Sherpa-ONNX.
//!
//! Launched by `llama-swap` as:
//!   `tonic-sherpa.exe --port <PORT> --bin <SHERPA_EXE> -- <SHERPA_ARGS...>`
//!
//! Responsibilities:
//! 1. Spawn `sherpa-onnx-offline-websocket-server.exe` on a private localhost port and bind it to
//!    a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so it never leaks if killed.
//! 2. Serve `GET /health` returning `503` while the upstream is loading weights and `200 OK` once
//!    its TCP port is accepting connections, letting `llama-swap` queue cold-start requests cleanly.
//! 3. Tunnel WebSocket upgrade requests (`Upgrade: websocket`) transparently to the upstream server.
//! 4. Serve OpenAI-compatible `POST /v1/audio/transcriptions` (WAV multipart upload) by speaking
//!    the Sherpa-ONNX offline WebSocket binary protocol to the upstream server.

use std::net::TcpListener as StdTcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 100 * 1024 * 1024;
const WS_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, PartialEq, Eq)]
struct ProxyArgs {
    port: u16,
    bin: String,
    extra_paths: Vec<String>,
    passthrough: Vec<String>,
}

fn parse_proxy_args(args: &[String]) -> Result<ProxyArgs, String> {
    let mut port: Option<u16> = None;
    let mut bin: Option<String> = None;
    let mut extra_paths: Vec<String> = Vec::new();
    let mut passthrough: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            passthrough.extend_from_slice(&args[i + 1..]);
            break;
        } else if arg == "--port" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --port".to_string())?;
            port = Some(
                val.parse::<u16>()
                    .map_err(|_| format!("Invalid --port '{}'", val))?,
            );
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--port=") {
            port = Some(
                val.parse::<u16>()
                    .map_err(|_| format!("Invalid --port '{}'", val))?,
            );
            i += 1;
        } else if arg == "--bin" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --bin".to_string())?;
            bin = Some(val.clone());
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--bin=") {
            bin = Some(val.to_string());
            i += 1;
        } else if arg == "--extra-path" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --extra-path".to_string())?;
            if !val.trim().is_empty() {
                extra_paths.push(val.clone());
            }
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--extra-path=") {
            if !val.trim().is_empty() {
                extra_paths.push(val.to_string());
            }
            i += 1;
        } else {
            return Err(format!("Unknown tonic-sherpa argument '{}'", arg));
        }
    }

    Ok(ProxyArgs {
        port: port.ok_or_else(|| "Missing required --port".to_string())?,
        bin: bin.ok_or_else(|| "Missing required --bin".to_string())?,
        extra_paths,
        passthrough,
    })
}

fn is_sherpa_listening_line(line: &str) -> bool {
    line.contains("Listening on:")
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "--version") {
        println!("tonic-sherpa {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if let Err(e) = run_sherpa_proxy(&args) {
        eprintln!("[tonic-sherpa] {e}");
        std::process::exit(1);
    }
}
fn run_sherpa_proxy(args: &[String]) -> Result<(), String> {
    let parsed = parse_proxy_args(args)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed to create Tokio runtime: {}", e))?;
    rt.block_on(run_proxy_async(parsed))
}

async fn run_proxy_async(cfg: ProxyArgs) -> Result<(), String> {
    // Pick an ephemeral free localhost port for the inner sherpa-onnx process.
    let upstream_port = {
        let probe = StdTcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("Failed to reserve upstream port: {}", e))?;
        probe
            .local_addr()
            .map_err(|e| format!("Failed to read reserved port: {}", e))?
            .port()
    };

    let mut cmd = Command::new(&cfg.bin);
    cmd.arg(format!("--port={}", upstream_port));
    for a in &cfg.passthrough {
        cmd.arg(a);
    }
    if !cfg.extra_paths.is_empty() {
        let mut combined: Vec<PathBuf> = cfg.extra_paths.iter().map(PathBuf::from).collect();
        if let Some(existing) = std::env::var_os("PATH") {
            combined.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(combined) {
            cmd.env("PATH", joined);
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn '{}': {}", cfg.bin, e))?;

    #[cfg(target_os = "windows")]
    let _job_guard = win_job::attach_kill_on_close(&child)
        .ok_or("Cannot supervise the Sherpa process with a Windows Job Object")?;

    let ready = Arc::new(AtomicBool::new(false));
    if let Some(stderr) = child.stderr.take() {
        let ready_clone = Arc::clone(&ready);
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if !ready_clone.load(Ordering::Relaxed) && is_sherpa_listening_line(&line) {
                    ready_clone.store(true, Ordering::Release);
                }
                eprintln!("{}", line);
            }
        });
    }

    let listener = TcpListener::bind(("127.0.0.1", cfg.port))
        .await
        .map_err(|e| format!("Failed to bind proxy on 127.0.0.1:{}: {}", cfg.port, e))?;

    eprintln!(
        "[sherpa-proxy] listening on 127.0.0.1:{} -> upstream 127.0.0.1:{}",
        cfg.port, upstream_port
    );

    let permits = Arc::new(tokio::sync::Semaphore::new(4));
    loop {
        tokio::select! {
            status = child.wait() => {
                match status {
                    Ok(s) => {
                        let code = s.code().unwrap_or(1);
                        return Err(format!("sherpa-onnx exited with status {}", code));
                    }
                    Err(e) => return Err(format!("Failed waiting on sherpa-onnx: {}", e)),
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        let Ok(permit)=permits.clone().try_acquire_owned() else{continue};let ready_clone = Arc::clone(&ready);
                        tokio::spawn(async move {
                            let _permit=permit;let _ = tokio::time::timeout(Duration::from_secs(180),handle_connection(stream, upstream_port, ready_clone)).await;
                        });
                    }
                    Err(e) => {
                        eprintln!("[sherpa-proxy] accept error: {}", e);
                    }
                }
            }
        }
    }
}

async fn is_upstream_listening(upstream_port: u16) -> bool {
    tokio::time::timeout(
        Duration::from_millis(250),
        TcpStream::connect(("127.0.0.1", upstream_port)),
    )
    .await
    .map(|r| r.is_ok())
    .unwrap_or(false)
}

async fn handle_connection(
    mut client: TcpStream,
    upstream_port: u16,
    ready: Arc<AtomicBool>,
) -> Result<(), String> {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        if buf.len() >= MAX_HEADER_BYTES {
            write_json_response(
                &mut client,
                431,
                "Request Header Fields Too Large",
                r#"{"error":{"message":"Request headers too large"}}"#,
            )
            .await?;
            return Ok(());
        }
        let mut chunk = [0u8; 2048];
        let n = client
            .read(&mut chunk)
            .await
            .map_err(|e| format!("Read error: {}", e))?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut req_parts = request_line.split_whitespace();
    let method = req_parts.next().unwrap_or_default().to_ascii_uppercase();
    let raw_target = req_parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/");

    let mut is_ws_upgrade = false;
    let mut content_length: usize = 0;
    let mut content_type = String::new();

    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name_lower = name.trim().to_ascii_lowercase();
            let val = value.trim();
            if name_lower == "upgrade" && val.eq_ignore_ascii_case("websocket") {
                is_ws_upgrade = true;
            } else if name_lower == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            } else if name_lower == "content-type" {
                content_type = val.to_string();
            }
        }
    }

    // 1. Transparent WebSocket tunnel to sherpa-onnx-offline-websocket-server
    if is_ws_upgrade {
        let Ok(mut upstream) = TcpStream::connect(("127.0.0.1", upstream_port)).await else {
            write_json_response(
                &mut client,
                503,
                "Service Unavailable",
                r#"{"error":{"message":"Sherpa-ONNX is still loading"}}"#,
            )
            .await?;
            return Ok(());
        };
        upstream
            .write_all(&buf)
            .await
            .map_err(|e| format!("Failed forwarding WebSocket handshake: {}", e))?;
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
        return Ok(());
    }

    // 2. Readiness health check for llama-swap
    // Prefer the latched readiness flag set from sherpa-onnx's "Listening on:" stderr line
    // so steady-state /health polls never open/drop raw TCP connections (which cause noisy
    // WebSocket EOF errors in sherpa-onnx logs). Fall back to a one-time TCP probe while loading
    // in case a future upstream binary changes its startup log text.
    if method == "GET" && (path == "/health" || path == "/") {
        let is_ready = if ready.load(Ordering::Acquire) {
            true
        } else if is_upstream_listening(upstream_port).await {
            ready.store(true, Ordering::Release);
            true
        } else {
            false
        };
        if is_ready {
            write_json_response(&mut client, 200, "OK", r#"{"status":"ok"}"#).await?;
        } else {
            write_json_response(
                &mut client,
                503,
                "Service Unavailable",
                r#"{"status":"loading"}"#,
            )
            .await?;
        }
        return Ok(());
    }

    // 3. Minimal /v1/models response
    if method == "GET" && path == "/v1/models" {
        write_json_response(&mut client, 200, "OK", r#"{"object":"list","data":[]}"#).await?;
        return Ok(());
    }

    // 4. OpenAI-compatible POST /v1/audio/transcriptions
    if method == "POST" && (path == "/v1/audio/transcriptions" || path == "/audio/transcriptions") {
        if content_length == 0 || content_length > MAX_BODY_BYTES {
            write_json_response(
                &mut client,
                400,
                "Bad Request",
                r#"{"error":{"message":"Missing or oversized audio body (max 100 MB)"}}"#,
            )
            .await?;
            return Ok(());
        }

        let mut body = Vec::with_capacity(content_length);
        body.extend_from_slice(&buf[header_end..]);
        while body.len() < content_length {
            let remaining = content_length - body.len();
            let mut chunk = vec![0u8; remaining.min(64 * 1024)];
            let n = client
                .read(&mut chunk)
                .await
                .map_err(|e| format!("Body read error: {}", e))?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..n]);
        }
        body.truncate(content_length);

        match handle_transcription_request(&content_type, &body, upstream_port).await {
            Ok((resp_ct, payload)) => {
                write_http_response(&mut client, 200, "OK", resp_ct, &payload).await?;
            }
            Err((status, reason, msg)) => {
                let err_json = serde_json::json!({ "error": { "message": msg } }).to_string();
                write_json_response(&mut client, status, reason, &err_json).await?;
            }
        }
        return Ok(());
    }

    write_json_response(
        &mut client,
        404,
        "Not Found",
        r#"{"error":{"message":"Endpoint not found"}}"#,
    )
    .await?;
    Ok(())
}

async fn handle_transcription_request(
    content_type: &str,
    body: &[u8],
    upstream_port: u16,
) -> Result<(&'static str, String), (u16, &'static str, String)> {
    let parsed =
        parse_multipart_transcription(content_type, body).map_err(|e| (400, "Bad Request", e))?;

    let (sample_rate, samples) =
        decode_wav_to_mono_f32(&parsed.audio_bytes).map_err(|e| (400, "Bad Request", e))?;

    let duration_secs = if sample_rate > 0 {
        samples.len() as f64 / sample_rate as f64
    } else {
        0.0
    };

    let raw_reply = transcribe_via_sherpa_ws(upstream_port, sample_rate, &samples)
        .await
        .map_err(|e| (502, "Bad Gateway", e))?;

    let text = extract_sherpa_transcript_text(&raw_reply);

    match parsed.response_format.as_deref() {
        Some("text") => Ok(("text/plain; charset=utf-8", text)),
        Some("verbose_json") => {
            let payload = serde_json::json!({
                "task": "transcribe",
                "duration": duration_secs,
                "text": text,
            })
            .to_string();
            Ok(("application/json", payload))
        }
        _ => {
            let payload = serde_json::json!({ "text": text }).to_string();
            Ok(("application/json", payload))
        }
    }
}

struct MultipartTranscription {
    audio_bytes: Vec<u8>,
    response_format: Option<String>,
}

fn parse_multipart_transcription(
    content_type: &str,
    body: &[u8],
) -> Result<MultipartTranscription, String> {
    let boundary = content_type
        .split(';')
        .map(|s| s.trim())
        .find_map(|part| {
            let lower = part.to_ascii_lowercase();
            if lower.starts_with("boundary=") {
                Some(part[9..].trim().trim_matches('"').to_string())
            } else {
                None
            }
        })
        .ok_or_else(|| "Expected multipart/form-data with boundary".to_string())?;

    let delimiter = format!("--{}", boundary).into_bytes();
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut response_format: Option<String> = None;

    let mut pos = 0;
    while let Some(rel) = find_subslice(&body[pos..], &delimiter) {
        let part_start = pos + rel + delimiter.len();
        if body.get(part_start..part_start + 2) == Some(b"--") {
            break;
        }
        let part_start = if body.get(part_start..part_start + 2) == Some(b"\r\n") {
            part_start + 2
        } else {
            part_start
        };
        let next_rel = find_subslice(&body[part_start..], &delimiter)
            .ok_or_else(|| "Malformed multipart body".to_string())?;
        let mut part_end = part_start + next_rel;
        if part_end >= 2 && &body[part_end - 2..part_end] == b"\r\n" {
            part_end -= 2;
        }

        let part = &body[part_start..part_end];
        if let Some(hdr_end) = find_subslice(part, b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&part[..hdr_end]);
            let data = &part[hdr_end + 4..];
            if let Some(name) = extract_form_field_name(&headers) {
                if name == "file" {
                    audio_bytes = Some(data.to_vec());
                } else if name == "response_format" {
                    let val = String::from_utf8_lossy(data).trim().to_string();
                    if !val.is_empty() {
                        response_format = Some(val);
                    }
                }
            }
        }

        pos = part_start + next_rel;
    }

    let audio_bytes = audio_bytes
        .filter(|b| !b.is_empty())
        .ok_or_else(|| "Missing 'file' part in multipart upload".to_string())?;

    Ok(MultipartTranscription {
        audio_bytes,
        response_format,
    })
}

fn extract_form_field_name(headers: &str) -> Option<String> {
    for line in headers.split("\r\n") {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-disposition:") {
            for token in line.split(';') {
                let t = token.trim();
                if let Some(rest) = t.strip_prefix("name=") {
                    return Some(rest.trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

/// Decode a standard RIFF/WAVE file (PCM 8/16/24/32-bit or IEEE float 32-bit)
/// into `(sample_rate, mono_f32_samples)` normalized to `[-1.0, 1.0]`.
fn decode_wav_to_mono_f32(data: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(
            "Unsupported audio format: please upload a PCM/Float WAV file (.wav)".to_string(),
        );
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut pcm_data: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_size).min(data.len());
        let chunk = &data[payload_start..payload_end];

        if chunk_id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
        } else if chunk_id == b"data" {
            pcm_data = Some(chunk);
        }

        // RIFF chunks are word-aligned (padded to even byte count)
        let advance = chunk_size + (chunk_size & 1);
        pos = payload_start.saturating_add(advance);
    }

    let raw = pcm_data.ok_or_else(|| "WAV file missing 'data' chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV file missing valid 'fmt ' chunk".to_string());
    }

    let bytes_per_sample = (bits_per_sample / 8) as usize;
    if bytes_per_sample == 0 {
        return Err(format!("Unsupported WAV bit depth: {}", bits_per_sample));
    }
    let frame_size = bytes_per_sample * (channels as usize);
    let num_frames = raw.len() / frame_size;
    let mut mono = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut acc = 0.0f32;
        for ch in 0..(channels as usize) {
            let offset = f * frame_size + ch * bytes_per_sample;
            let s = match (audio_format, bits_per_sample) {
                (1, 8) => (raw[offset] as f32 - 128.0) / 128.0,
                (1, 16) => {
                    let v = i16::from_le_bytes([raw[offset], raw[offset + 1]]);
                    v as f32 / 32768.0
                }
                (1, 24) => {
                    let b0 = raw[offset] as i32;
                    let b1 = (raw[offset + 1] as i32) << 8;
                    let b2 = (raw[offset + 2] as i8 as i32) << 16;
                    (b0 | b1 | b2) as f32 / 8388608.0
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([
                        raw[offset],
                        raw[offset + 1],
                        raw[offset + 2],
                        raw[offset + 3],
                    ]);
                    v as f32 / 2147483648.0
                }
                (3, 32) => f32::from_le_bytes([
                    raw[offset],
                    raw[offset + 1],
                    raw[offset + 2],
                    raw[offset + 3],
                ]),
                _ => {
                    return Err(format!(
                        "Unsupported WAV encoding (format={}, bits={})",
                        audio_format, bits_per_sample
                    ))
                }
            };
            acc += s;
        }
        mono.push((acc / channels as f32).clamp(-1.0, 1.0));
    }

    Ok((sample_rate, mono))
}

/// Speak the `sherpa-onnx-offline-websocket-server` RFC 6455 protocol over localhost TCP.
async fn transcribe_via_sherpa_ws(
    upstream_port: u16,
    sample_rate: u32,
    samples: &[f32],
) -> Result<String, String> {
    let mut stream = TcpStream::connect(("127.0.0.1", upstream_port))
        .await
        .map_err(|e| format!("Failed connecting to Sherpa-ONNX upstream: {}", e))?;

    let handshake = format!(
        "GET / HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n",
        upstream_port
    );
    stream
        .write_all(handshake.as_bytes())
        .await
        .map_err(|e| format!("WebSocket handshake write failed: {}", e))?;

    let mut resp = Vec::with_capacity(512);
    loop {
        let mut b = [0u8; 1];
        let n = stream
            .read(&mut b)
            .await
            .map_err(|e| format!("WebSocket handshake read failed: {}", e))?;
        if n == 0 {
            return Err("Sherpa-ONNX closed connection during handshake".to_string());
        }
        resp.push(b[0]);
        if resp.ends_with(b"\r\n\r\n") {
            break;
        }
        if resp.len() > 8192 {
            return Err("WebSocket handshake response too large".to_string());
        }
    }
    let resp_str = String::from_utf8_lossy(&resp);
    if !resp_str.starts_with("HTTP/1.1 101") && !resp_str.starts_with("HTTP/1.0 101") {
        return Err(format!(
            "Unexpected WebSocket upgrade response: {}",
            resp_str.lines().next().unwrap_or_default()
        ));
    }

    // Build Sherpa-ONNX offline binary payload:
    // [sample_rate: i32 LE][expected_byte_size: i32 LE][f32 LE samples...]
    let expected_byte_size = (samples.len() * 4) as i32;
    let mut payload = Vec::with_capacity(8 + samples.len() * 4);
    payload.extend_from_slice(&(sample_rate as i32).to_le_bytes());
    payload.extend_from_slice(&expected_byte_size.to_le_bytes());
    for &s in samples {
        payload.extend_from_slice(&s.to_le_bytes());
    }

    // Send as binary WebSocket message(s) (chunked if large)
    for chunk in payload.chunks(WS_CHUNK_BYTES) {
        write_ws_client_frame(&mut stream, 0x2, chunk).await?;
    }

    // Read server response frame (handling optional Ping)
    let transcript = loop {
        let (opcode, data) = read_ws_server_frame(&mut stream).await?;
        match opcode {
            0x1 => break String::from_utf8_lossy(&data).to_string(),
            0x9 => {
                // Ping -> reply with Pong
                write_ws_client_frame(&mut stream, 0xA, &data).await?;
            }
            0x8 => {
                return Err("Sherpa-ONNX closed WebSocket before returning transcript".to_string());
            }
            _ => continue,
        }
    };

    // Signal clean completion to Sherpa-ONNX
    let _ = write_ws_client_frame(&mut stream, 0x1, b"Done").await;
    let _ = write_ws_client_frame(&mut stream, 0x8, &[]).await;

    Ok(transcript)
}

async fn write_ws_client_frame(
    stream: &mut TcpStream,
    opcode: u8,
    payload: &[u8],
) -> Result<(), String> {
    let mut header = Vec::with_capacity(14);
    header.push(0x80 | (opcode & 0x0F)); // FIN = 1
    let len = payload.len();
    if len <= 125 {
        header.push(0x80 | (len as u8));
    } else if len <= 65535 {
        header.push(0x80 | 126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(0x80 | 127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    let mask = [0x37u8, 0xFA, 0x21, 0x3D];
    header.extend_from_slice(&mask);

    stream
        .write_all(&header)
        .await
        .map_err(|e| format!("WebSocket frame header write failed: {}", e))?;

    let mut masked = Vec::with_capacity(len);
    for (i, &b) in payload.iter().enumerate() {
        masked.push(b ^ mask[i & 3]);
    }
    stream
        .write_all(&masked)
        .await
        .map_err(|e| format!("WebSocket frame payload write failed: {}", e))?;
    Ok(())
}

async fn read_ws_server_frame(stream: &mut TcpStream) -> Result<(u8, Vec<u8>), String> {
    let mut hdr = [0u8; 2];
    stream
        .read_exact(&mut hdr)
        .await
        .map_err(|e| format!("WebSocket frame header read failed: {}", e))?;

    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len_code = (hdr[1] & 0x7F) as usize;
    let payload_len = match len_code {
        0..=125 => len_code,
        126 => {
            let mut ext = [0u8; 2];
            stream
                .read_exact(&mut ext)
                .await
                .map_err(|e| format!("WebSocket 16-bit len read failed: {}", e))?;
            u16::from_be_bytes(ext) as usize
        }
        127 => {
            let mut ext = [0u8; 8];
            stream
                .read_exact(&mut ext)
                .await
                .map_err(|e| format!("WebSocket 64-bit len read failed: {}", e))?;
            u64::from_be_bytes(ext) as usize
        }
        _ => unreachable!(),
    };

    let mask_key = if masked {
        let mut m = [0u8; 4];
        stream
            .read_exact(&mut m)
            .await
            .map_err(|e| format!("WebSocket mask read failed: {}", e))?;
        Some(m)
    } else {
        None
    };

    if payload_len > 8 * 1024 * 1024 {
        return Err("WebSocket response too large".into());
    }
    let mut data = vec![0u8; payload_len];
    if payload_len > 0 {
        stream
            .read_exact(&mut data)
            .await
            .map_err(|e| format!("WebSocket payload read failed: {}", e))?;
        if let Some(m) = mask_key {
            for (i, b) in data.iter_mut().enumerate() {
                *b ^= m[i & 3];
            }
        }
    }

    Ok((opcode, data))
}

fn extract_sherpa_transcript_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
                return t.trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

async fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> Result<(), String> {
    write_http_response(stream, status, reason, "application/json", body).await
}

async fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        reason,
        content_type,
        body.len(),
        body
    );
    stream
        .write_all(resp.as_bytes())
        .await
        .map_err(|e| format!("Write error: {}", e))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(target_os = "windows")]
mod win_job {
    use std::ffi::c_void;
    use tokio::process::Child;

    type Handle = *mut c_void;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimitInfo {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimitInfo {
        basic_limit_information: BasicLimitInfo,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
    }

    pub struct JobGuard(Handle);

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    /// Bind `child` to a Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
    /// so Windows automatically terminates the child process if this proxy is killed.
    pub fn attach_kill_on_close(child: &Child) -> Option<JobGuard> {
        let proc_handle = child.raw_handle()?;
        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info = ExtendedLimitInfo::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                &info as *const ExtendedLimitInfo as *const c_void,
                std::mem::size_of::<ExtendedLimitInfo>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            if AssignProcessToJobObject(job, proc_handle) == 0 {
                CloseHandle(job);
                return None;
            }
            Some(JobGuard(job))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sherpa_proxy_cli_args() {
        let args: Vec<String> = vec![
            "--port",
            "5801",
            "--bin",
            r"C:\sherpa\server.exe",
            "--extra-path",
            r"C:\cuda\bin",
            r"--extra-path=C:\cudnn\bin",
            "--",
            "--tokens=tokens.txt",
            "--model-type=nemo_transducer",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let parsed = parse_proxy_args(&args).unwrap();
        assert_eq!(parsed.port, 5801);
        assert_eq!(parsed.bin, r"C:\sherpa\server.exe");
        assert_eq!(parsed.extra_paths, vec![r"C:\cuda\bin", r"C:\cudnn\bin"]);
        assert_eq!(
            parsed.passthrough,
            vec!["--tokens=tokens.txt", "--model-type=nemo_transducer"]
        );
    }

    #[test]
    fn detects_sherpa_listening_log_line() {
        assert!(is_sherpa_listening_line(
            "D:\\a\\sherpa-onnx\\offline-websocket-server.cc:main:94 Listening on: 63298"
        ));
        assert!(is_sherpa_listening_line("Listening on: 0.0.0.0:6006"));
        assert!(!is_sherpa_listening_line("Started!"));
    }

    #[test]
    fn decodes_16bit_stereo_wav_to_mono_f32() {
        // Minimal 16-bit 2-channel 16kHz WAV with 2 frames: (16384, 0) and (-16384, -16384)
        let samples_i16: [i16; 4] = [16384, 0, -16384, -16384];
        let data_bytes: Vec<u8> = samples_i16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&16000u32.to_le_bytes()); // 16kHz
        wav.extend_from_slice(&(16000u32 * 4).to_le_bytes()); // byte rate
        wav.extend_from_slice(&4u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // 16-bit
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data_bytes);

        let (sr, mono) = decode_wav_to_mono_f32(&wav).unwrap();
        assert_eq!(sr, 16000);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.25).abs() < 1e-4);
        assert!((mono[1] - (-0.5)).abs() < 1e-4);
    }

    #[test]
    fn parses_multipart_audio_and_format() {
        let ct = "multipart/form-data; boundary=----TonicBoundary";
        let body = b"------TonicBoundary\r\n\
Content-Disposition: form-data; name=\"response_format\"\r\n\r\n\
text\r\n\
------TonicBoundary\r\n\
Content-Disposition: form-data; name=\"file\"; filename=\"test.wav\"\r\n\
Content-Type: audio/wav\r\n\r\n\
RIFFDATA\r\n\
------TonicBoundary--\r\n";

        let parsed = parse_multipart_transcription(ct, body).unwrap();
        assert_eq!(parsed.audio_bytes, b"RIFFDATA");
        assert_eq!(parsed.response_format.as_deref(), Some("text"));
    }

    #[test]
    fn extracts_plain_or_json_sherpa_transcript() {
        assert_eq!(
            extract_sherpa_transcript_text("  hello world  "),
            "hello world"
        );
        assert_eq!(
            extract_sherpa_transcript_text(r#"{"text": " hello from json "}"#),
            "hello from json"
        );
    }
}
