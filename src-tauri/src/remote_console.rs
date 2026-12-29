use crate::config::settings::AppSettings;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Listener};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, watch};
use tracing::warn;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 256 * 1024;
const MAX_TRANSCRIPT_LINES: usize = 200;

/// Host-side console served over LAN so the Parsec client can read transcripts/answers and send
/// prompts or auto-typed text into the host. The overlay itself stays excluded from capture, so
/// nothing is exposed to Google Meet or any other screen share.
static EVENT_TX: OnceLock<broadcast::Sender<String>> = OnceLock::new();
static BRIDGE: OnceLock<Mutex<BridgeState>> = OnceLock::new();
static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

#[derive(Default)]
struct BridgeState {
    transcript: Vec<Value>,
    answer: AnswerState,
    listening: bool,
    typer: Value,
    last_error: Option<String>,
}

#[derive(Default)]
struct AnswerState {
    request_id: String,
    text: String,
    done: bool,
    error: Option<String>,
}

struct Running {
    enabled: bool,
    port: u16,
    token: String,
    stop: watch::Sender<bool>,
}

fn bridge() -> &'static Mutex<BridgeState> {
    BRIDGE.get_or_init(|| Mutex::new(BridgeState::default()))
}

fn broadcast(value: &Value) {
    if let Some(tx) = EVENT_TX.get() {
        let _ = tx.send(value.to_string());
    }
}

fn snapshot() -> Value {
    let state = bridge().lock().unwrap_or_else(|e| e.into_inner());
    json!({
        "type": "snapshot",
        "transcript": state.transcript,
        "answer": {
            "requestId": state.answer.request_id,
            "text": state.answer.text,
            "done": state.answer.done,
            "error": state.answer.error,
        },
        "listening": state.listening,
        "typer": state.typer,
        "error": state.last_error,
    })
}

fn publish_answer() {
    let state = bridge().lock().unwrap_or_else(|e| e.into_inner());
    let answer = json!({
        "type": "answer",
        "requestId": state.answer.request_id,
        "text": state.answer.text,
        "done": state.answer.done,
        "error": state.answer.error,
    });
    drop(state);
    broadcast(&answer);
}

/// Keeps one line per utterance: a partial caption replaces the one before it, and a final
/// line removes that speaker's partials. Mic and loopback partials share ids, so match both.
fn upsert_transcript(lines: &mut Vec<Value>, line: Value) {
    let is_live = |l: &Value| l["id"].as_str().is_some_and(|id| id.starts_with("live-"));
    if line["isFinal"].as_bool().unwrap_or(false) {
        lines.retain(|l| !(is_live(l) && l["speaker"] == line["speaker"]));
    } else if let Some(existing) = lines
        .iter_mut()
        .find(|l| l["id"] == line["id"] && l["speaker"] == line["speaker"])
    {
        *existing = line;
        return;
    }
    lines.push(line);
}

/// The newest finished sentence heard from the meeting side (not the host or the helper).
fn last_meeting_question(lines: &[Value]) -> Option<String> {
    lines
        .iter()
        .rev()
        .filter(|l| l["speaker"] == "interviewer" && l["isFinal"] == true)
        .find_map(|l| l["text"].as_str().map(str::trim).filter(|t| !t.is_empty()))
        .map(str::to_string)
}

/// Registers event listeners that mirror OpenCluely's live HUD events into the remote bridge.
pub fn init(app: &AppHandle) {
    let _ = EVENT_TX.get_or_init(|| broadcast::channel(512).0);
    let _ = bridge();

    app.listen("hud:transcript-line", move |event| {
        let payload = event.payload();
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        {
            let mut state = bridge().lock().unwrap_or_else(|e| e.into_inner());
            upsert_transcript(&mut state.transcript, value.clone());
            if state.transcript.len() > MAX_TRANSCRIPT_LINES {
                let excess = state.transcript.len() - MAX_TRANSCRIPT_LINES;
                state.transcript.drain(0..excess);
            }
        }
        let wrapped = json!({ "type": "transcript", "data": value });
        broadcast(&wrapped);
    });

    app.listen("hud:answer-init", move |event| {
        let Ok(value) = serde_json::from_str::<Value>(event.payload()) else {
            return;
        };
        let request_id = value
            .get("requestId")
            .or_else(|| value.get("request_id"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let mut state = bridge().lock().unwrap_or_else(|e| e.into_inner());
        state.answer = AnswerState {
            request_id,
            text: String::new(),
            done: false,
            error: None,
        };
        drop(state);
        publish_answer();
    });

    app.listen("hud:answer-delta", move |event| {
        let Ok(value) = serde_json::from_str::<Value>(event.payload()) else {
            return;
        };
        let request_id = value
            .get("requestId")
            .or_else(|| value.get("request_id"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mut state = bridge().lock().unwrap_or_else(|e| e.into_inner());
        if !request_id.is_empty() && request_id != state.answer.request_id {
            state.answer = AnswerState {
                request_id,
                text: String::new(),
                done: false,
                error: None,
            };
        }
        match kind {
            "chunk" => {
                if let Some(text) = value.get("text").and_then(Value::as_str) {
                    state.answer.text.push_str(text);
                }
            }
            "done" => state.answer.done = true,
            "error" => {
                state.answer.done = true;
                state.answer.error = value
                    .get("error")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
            _ => {}
        }
        drop(state);
        publish_answer();
    });

    app.listen("hud:listening-changed", move |event| {
        let enabled = serde_json::from_str::<Value>(event.payload())
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        {
            let mut state = bridge().lock().unwrap_or_else(|e| e.into_inner());
            state.listening = enabled;
        }
        broadcast(&json!({ "type": "listening", "enabled": enabled }));
    });

    app.listen("hud:typer-state", move |event| {
        let Ok(value) = serde_json::from_str::<Value>(event.payload()) else {
            return;
        };
        {
            let mut state = bridge().lock().unwrap_or_else(|e| e.into_inner());
            state.typer = value.clone();
        }
        broadcast(&json!({ "type": "typer", "data": value }));
    });

    for event_name in ["hud:audio-error", "hud:feature-error"] {
        app.listen(event_name, move |event| {
            let message = serde_json::from_str::<Value>(event.payload())
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_else(|| event.payload().to_string());
            {
                let mut state = bridge().lock().unwrap_or_else(|e| e.into_inner());
                state.last_error = Some(message.clone());
            }
            broadcast(&json!({ "type": "error", "message": message }));
        });
    }
}

/// Generates a LAN console token (hex, 24 chars) from OS-seeded randomness + time + pid.
pub fn generate_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.write_u128(now);
    hasher.write_u32(std::process::id());
    let mut seed = hasher.finish().to_le_bytes().to_vec();
    seed.extend_from_slice(&now.to_le_bytes());
    let digest = Sha256::digest(&seed);
    digest.iter().take(12).map(|b| format!("{b:02x}")).collect()
}

fn local_lan_ip() -> Option<IpAddr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    socket.local_addr().ok().map(|addr| addr.ip())
}

/// URL the Parsec client should open (empty when disabled).
pub fn lan_url(settings: &AppSettings) -> String {
    if !settings.remote_console_enabled {
        return String::new();
    }
    let host = match local_lan_ip() {
        Some(IpAddr::V6(v6)) => format!("[{v6}]"),
        Some(IpAddr::V4(v4)) => v4.to_string(),
        None => "127.0.0.1".to_string(),
    };
    format!(
        "http://{host}:{}/?token={}",
        settings.remote_console_port, settings.remote_console_token
    )
}

/// Starts, stops, or restarts the LAN console to match `settings`.
pub fn reconcile(app: &AppHandle, settings: &AppSettings) -> Result<(), String> {
    let enabled = settings.remote_console_enabled;
    let port = settings.remote_console_port;
    let token = settings.remote_console_token.clone();
    let mut guard = RUNNING
        .lock()
        .map_err(|_| "remote console lock poisoned".to_string())?;
    if let Some(running) = guard.as_ref()
        && running.enabled == enabled
        && running.port == port
        && running.token == token
    {
        return Ok(());
    }
    if let Some(running) = guard.take() {
        let _ = running.stop.send(true);
    }
    if !enabled {
        return Ok(());
    }
    if token.trim().is_empty() {
        return Err("Remote console token is empty".to_string());
    }
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    let std_listener = std::net::TcpListener::bind(addr)
        .map_err(|e| format!("Remote console could not listen on {addr}: {e}"))?;
    std_listener
        .set_nonblocking(true)
        .map_err(|e| format!("Remote console nonblocking setup failed: {e}"))?;
    let (stop_tx, stop_rx) = watch::channel(false);
    let app_handle = app.clone();
    let server_token = token.clone();
    tauri::async_runtime::spawn(async move {
        let listener = match TcpListener::from_std(std_listener) {
            Ok(listener) => listener,
            Err(err) => {
                warn!(error = %err, "remote console listener conversion failed");
                return;
            }
        };
        run_server(listener, server_token, app_handle, stop_rx).await;
    });
    *guard = Some(Running {
        enabled,
        port,
        token,
        stop: stop_tx,
    });
    Ok(())
}

async fn run_server(
    listener: TcpListener,
    token: String,
    app: AppHandle,
    mut shutdown: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let Ok((stream, _peer)) = accepted else { continue; };
                let token = token.clone();
                let app = app.clone();
                let shutdown = shutdown.clone();
                tokio::spawn(async move {
                    handle_connection(stream, token, app, shutdown).await;
                });
            }
            _ = shutdown.changed() => break,
        }
    }
}

struct Request {
    method: String,
    path: String,
    query_token: Option<String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

async fn read_request(stream: &mut TcpStream) -> Result<Request, String> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let read = stream
            .read(&mut tmp)
            .await
            .map_err(|e| format!("read failed: {e}"))?;
        if read == 0 {
            return Err("connection closed".to_string());
        }
        buf.extend_from_slice(&tmp[..read]);
        if let Some(pos) = find_header_end(&buf) {
            header_end = pos + 4;
            break;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err("request headers too large".to_string());
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let target = parts.next().unwrap_or("/").to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((key, value)) = line.split_once(':') {
            headers.insert(key.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let content_length = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .min(MAX_BODY_BYTES);
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let read = stream
            .read(&mut tmp)
            .await
            .map_err(|e| format!("body read failed: {e}"))?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..read]);
        if body.len() > MAX_BODY_BYTES {
            return Err("request body too large".to_string());
        }
    }
    body.truncate(content_length);

    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path, query),
        None => (target.as_str(), ""),
    };
    let query_token = query.split('&').find_map(|pair| {
        let (key, value) = pair.split_once('=')?;
        (key == "token").then(|| value.to_string())
    });
    Ok(Request {
        method,
        path: path.to_string(),
        query_token,
        headers,
        body,
    })
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn request_token(req: &Request) -> Option<&str> {
    req.headers
        .get("x-token")
        .map(String::as_str)
        .or(req.query_token.as_deref())
}

async fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

async fn write_sse(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    stream.write_all(b"data: ").await?;
    stream.write_all(data.as_bytes()).await?;
    stream.write_all(b"\n\n").await?;
    stream.flush().await
}

async fn serve_sse(mut stream: TcpStream, mut shutdown: watch::Receiver<bool>) -> io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;
    let initial = snapshot().to_string();
    write_sse(&mut stream, &initial).await?;
    let Some(tx) = EVENT_TX.get() else {
        return Ok(());
    };
    let mut rx = tx.subscribe();
    let mut ping = tokio::time::interval(Duration::from_secs(15));
    ping.tick().await;
    loop {
        tokio::select! {
            event = rx.recv() => {
                match event {
                    Ok(message) => write_sse(&mut stream, &message).await?,
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let snap = snapshot().to_string();
                        write_sse(&mut stream, &snap).await?;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = shutdown.changed() => break,
            _ = ping.tick() => {
                stream.write_all(b": ping\n\n").await?;
                stream.flush().await?;
            }
        }
    }
    Ok(())
}

async fn handle_connection(
    mut stream: TcpStream,
    expected_token: String,
    app: AppHandle,
    shutdown: watch::Receiver<bool>,
) {
    let req = match read_request(&mut stream).await {
        Ok(req) => req,
        Err(_) => return,
    };

    if req.method == "GET" && (req.path == "/" || req.path == "/index.html") {
        let _ = write_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            include_str!("../remote/index.html"),
        )
        .await;
        return;
    }

    let authorized = request_token(&req)
        .map(|provided| constant_time_eq(provided, &expected_token))
        .unwrap_or(false);

    if req.method == "GET" && req.path == "/api/events" {
        if !authorized {
            let _ = write_response(
                &mut stream,
                "401 Unauthorized",
                "application/json",
                r#"{"error":"invalid token"}"#,
            )
            .await;
            return;
        }
        let _ = serve_sse(stream, shutdown).await;
        return;
    }

    if !authorized {
        let _ = write_response(
            &mut stream,
            "401 Unauthorized",
            "application/json",
            r#"{"error":"invalid token"}"#,
        )
        .await;
        return;
    }

    if req.method != "POST" {
        let _ = write_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            r#"{"error":"not found"}"#,
        )
        .await;
        return;
    }

    let body = if req.body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice::<Value>(&req.body).unwrap_or_else(|_| json!({}))
    };

    match req.path.as_str() {
        "/api/prompt" => {
            let prompt = body
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_string();
            if prompt.is_empty() {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    r#"{"error":"prompt is required"}"#,
                )
                .await;
                return;
            }
            let app_handle = app.clone();
            tokio::spawn(async move {
                if let Err(err) = crate::remote_submit_prompt(app_handle.clone(), prompt).await {
                    use tauri::Emitter;
                    let _ = app_handle.emit("hud:feature-error", &err);
                }
            });
            let _ = write_response(
                &mut stream,
                "202 Accepted",
                "application/json",
                r#"{"ok":true}"#,
            )
            .await;
        }
        "/api/answer-last" => {
            let question = {
                let state = bridge().lock().unwrap_or_else(|e| e.into_inner());
                last_meeting_question(&state.transcript)
            };
            let Some(question) = question else {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    r#"{"error":"nothing has been heard from the meeting yet"}"#,
                )
                .await;
                return;
            };
            let payload = json!({ "ok": true, "question": question }).to_string();
            let app_handle = app.clone();
            tokio::spawn(async move {
                if let Err(err) = crate::remote_submit_prompt(app_handle.clone(), question).await {
                    use tauri::Emitter;
                    let _ = app_handle.emit("hud:feature-error", &err);
                }
            });
            let _ = write_response(&mut stream, "202 Accepted", "application/json", &payload).await;
        }
        "/api/type" => {
            let use_latest = body
                .get("useLatest")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let text = if use_latest {
                let state = bridge().lock().unwrap_or_else(|e| e.into_inner());
                state.answer.text.clone()
            } else {
                body.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string()
            };
            if text.trim().is_empty() {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    r#"{"error":"nothing to type"}"#,
                )
                .await;
                return;
            }
            let app_handle = app.clone();
            tokio::spawn(async move {
                if let Err(err) = crate::remote_type_text(app_handle.clone(), text).await {
                    use tauri::Emitter;
                    let _ = app_handle.emit("hud:feature-error", &err);
                }
            });
            let _ = write_response(
                &mut stream,
                "202 Accepted",
                "application/json",
                r#"{"ok":true}"#,
            )
            .await;
        }
        "/api/listening" => {
            let enabled = body
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            match crate::remote_set_listening(app.clone(), enabled) {
                Ok(()) => {
                    let _ =
                        write_response(&mut stream, "200 OK", "application/json", r#"{"ok":true}"#)
                            .await;
                }
                Err(err) => {
                    let payload = json!({ "ok": false, "error": err }).to_string();
                    let _ = write_response(
                        &mut stream,
                        "500 Internal Server Error",
                        "application/json",
                        &payload,
                    )
                    .await;
                }
            }
        }
        _ => {
            let _ = write_response(
                &mut stream,
                "404 Not Found",
                "application/json",
                r#"{"error":"not found"}"#,
            )
            .await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_captions_collapse_per_speaker() {
        let line = |id: &str, who: &str, text: &str, done: bool| json!({ "id": id, "speaker": who, "text": text, "isFinal": done });
        let mut lines = Vec::new();
        upsert_transcript(&mut lines, line("live-0", "interviewer", "Can", false));
        upsert_transcript(&mut lines, line("live-0", "you", "Yes", false));
        upsert_transcript(&mut lines, line("live-0", "interviewer", "Can you", false));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["text"], "Can you");
        upsert_transcript(&mut lines, line("turn-1", "interviewer", "Can you?", true));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["speaker"], "you");
        assert_eq!(lines[1]["text"], "Can you?");
    }

    #[test]
    fn last_question_is_the_newest_finished_meeting_line() {
        let line = |who: &str, text: &str, done: bool| json!({ "speaker": who, "text": text, "isFinal": done });
        assert_eq!(last_meeting_question(&[line("you", "hello", true)]), None);
        let lines = [
            line("interviewer", "First?", true),
            line("interviewer", "Second?", true),
            line("you", "Let me think.", true),
            line("client", "Say this.", true),
            line("interviewer", "Third", false),
        ];
        assert_eq!(last_meeting_question(&lines).as_deref(), Some("Second?"));
    }

    #[test]
    fn tokens_are_hex_and_vary() {
        let a = generate_token();
        let b = generate_token();
        assert_eq!(a.len(), 24);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn token_comparison_is_exact() {
        assert!(constant_time_eq("abc123", "abc123"));
        assert!(!constant_time_eq("abc123", "abc124"));
        assert!(!constant_time_eq("abc123", "abc1234"));
        assert!(!constant_time_eq("", "x"));
    }

    #[test]
    fn headers_end_finder_locates_blank_line() {
        let raw = b"GET / HTTP/1.1\r\nHost: x\r\n\r\nbody";
        assert_eq!(find_header_end(raw), Some(raw.len() - 8));
        assert_eq!(find_header_end(b"GET / HTTP/1.1\r\n"), None);
    }
}
