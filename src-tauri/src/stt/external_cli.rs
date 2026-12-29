use crate::config::settings::SttEngineMode;
use crate::stt::cloud_stt::encode_pcm16_wav;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::process::Command;

/// Audio fed to the pipeline is always resampled to 16 kHz mono by the capture layer.
const SAMPLE_RATE_HZ: u32 = 16_000;
/// Upper bound for one CLI transcription call (model load + decode on CPU can be slow).
const CLI_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_ERROR_CHARS: usize = 400;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalBackend {
    Hex,
    Handy,
}

impl ExternalBackend {
    pub fn label(self) -> &'static str {
        match self {
            ExternalBackend::Hex => "Hex",
            ExternalBackend::Handy => "Handy",
        }
    }

    fn binary_name(self) -> &'static str {
        match self {
            ExternalBackend::Hex => "hex",
            ExternalBackend::Handy => "handy",
        }
    }

    fn env_override(self) -> &'static str {
        match self {
            ExternalBackend::Hex => "OPENCLUELY_HEX_BIN",
            ExternalBackend::Handy => "OPENCLUELY_HANDY_BIN",
        }
    }

    fn install_hint(self) -> &'static str {
        match self {
            ExternalBackend::Hex => {
                "Install Hex (https://anoma.ly/hex) or set OPENCLUELY_HEX_BIN to the hex binary path."
            }
            ExternalBackend::Handy => {
                "Install Handy or set OPENCLUELY_HANDY_BIN to the handy binary path."
            }
        }
    }
}

/// True when the STT engine is one of the local CLI engines (`hex`, `handy`, or auto).
pub fn is_external_engine(mode: SttEngineMode) -> bool {
    matches!(
        mode,
        SttEngineMode::Hex | SttEngineMode::Handy | SttEngineMode::HexOrHandy
    )
}

/// Whether an engine can render partial "live captions" for the same utterance. The CLI engines
/// transcribe one finished turn per invocation, so partial re-reads are skipped for them.
pub fn supports_live_captions(mode: SttEngineMode) -> bool {
    !is_external_engine(mode)
}

fn path_extensions() -> &'static [&'static str] {
    #[cfg(windows)]
    {
        &[".exe", ".com", ".cmd", ".bat", ""]
    }
    #[cfg(not(windows))]
    {
        &[""]
    }
}

/// Resolves an executable on PATH, checking Windows executable extensions there.
pub fn find_on_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for ext in path_extensions() {
            let candidate = dir.join(format!("{binary}{ext}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path)
            .map(|meta| meta.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Well-known install spots used when the CLI directory isn't on PATH (e.g. a Handy AppImage
/// left in Downloads, or the standard app install folders).
fn known_install_candidates(backend: ExternalBackend) -> Option<PathBuf> {
    let binary = backend.binary_name();
    #[cfg(unix)]
    {
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            #[cfg(target_os = "linux")]
            {
                // AppImage downloads or a user-level bin directory.
                for dir in [
                    home.join("Applications"),
                    home.join("Downloads"),
                    home.join(".local/bin"),
                    home.join("bin"),
                ] {
                    let Ok(entries) = std::fs::read_dir(&dir) else {
                        continue;
                    };
                    let mut matches: Vec<PathBuf> = entries
                        .flatten()
                        .map(|entry| entry.path())
                        .filter(|path| {
                            let name = path
                                .file_name()
                                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                                .unwrap_or_default();
                            let is_this_cli = name == binary
                                || name.starts_with(&format!("{binary}_"))
                                || name.starts_with(&format!("{binary}-"))
                                || name.starts_with(&format!("{binary}."));
                            is_this_cli && (name == binary || name.ends_with(".appimage"))
                        })
                        .collect();
                    matches.sort();
                    if let Some(found) = matches.into_iter().find(|p| is_executable_file(p)) {
                        return Some(found);
                    }
                }
            }
            #[cfg(target_os = "macos")]
            {
                let bundle = if binary == "hex" { "Hex" } else { "Handy" };
                for candidate in [
                    PathBuf::from(format!(
                        "/Applications/{bundle}.app/Contents/MacOS/{binary}"
                    )),
                    home.join(format!("Applications/{bundle}.app/Contents/MacOS/{binary}")),
                ] {
                    if is_executable_file(&candidate) {
                        return Some(candidate);
                    }
                }
            }
        }
    }
    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            let folder = if binary == "hex" { "hex" } else { "Handy" };
            for candidate in [
                local
                    .join("Programs")
                    .join(folder)
                    .join(format!("{binary}.exe")),
                local.join(folder).join(format!("{binary}.exe")),
            ] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    let _ = binary;
    None
}

/// Finds the CLI binary for `backend`: `OPENCLUELY_*_BIN` override first, then PATH, then the
/// well-known install locations for that app.
pub fn locate_binary(backend: ExternalBackend) -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os(backend.env_override()) {
        let custom = PathBuf::from(custom);
        if custom.is_file() {
            return Some(custom);
        }
    }
    find_on_path(backend.binary_name()).or_else(|| known_install_candidates(backend))
}

fn missing_binary_error(backend: ExternalBackend) -> String {
    format!(
        "{} CLI not found on PATH or in its standard install folder. {}",
        backend.label(),
        backend.install_hint()
    )
}

/// Picks the backend + binary for a settings engine mode. `HexOrHandy` prefers Hex when both
/// are installed, then falls back to Handy.
pub fn resolve_backend(mode: SttEngineMode) -> Result<(ExternalBackend, PathBuf), String> {
    match mode {
        SttEngineMode::Hex => locate_binary(ExternalBackend::Hex)
            .map(|path| (ExternalBackend::Hex, path))
            .ok_or_else(|| missing_binary_error(ExternalBackend::Hex)),
        SttEngineMode::Handy => locate_binary(ExternalBackend::Handy)
            .map(|path| (ExternalBackend::Handy, path))
            .ok_or_else(|| missing_binary_error(ExternalBackend::Handy)),
        SttEngineMode::HexOrHandy => {
            if let Some(path) = locate_binary(ExternalBackend::Hex) {
                return Ok((ExternalBackend::Hex, path));
            }
            if let Some(path) = locate_binary(ExternalBackend::Handy) {
                return Ok((ExternalBackend::Handy, path));
            }
            Err(format!(
                "Neither Hex nor Handy CLI is available. {} {}",
                ExternalBackend::Hex.install_hint(),
                ExternalBackend::Handy.install_hint()
            ))
        }
        _ => Err("not an external transcription engine".to_string()),
    }
}

/// Availability report for the settings UI.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalSttAvailability {
    pub hex: Option<String>,
    pub handy: Option<String>,
}

pub fn availability() -> ExternalSttAvailability {
    ExternalSttAvailability {
        hex: locate_binary(ExternalBackend::Hex).map(|p| p.display().to_string()),
        handy: locate_binary(ExternalBackend::Handy).map(|p| p.display().to_string()),
    }
}

/// Normalizes a `whisper_language` setting for Hex's `--language` option. Empty/"auto" is omitted
/// so the model's own default handles it.
fn hex_language(language: &str) -> Option<String> {
    let lang = language.trim();
    if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
        return None;
    }
    if !lang
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return None;
    }
    Some(lang.to_string())
}

/// Owns a temporary 16 kHz PCM WAV and deletes it on drop (including on early error returns).
struct TempWav {
    path: PathBuf,
}

impl TempWav {
    fn write(samples: &[f32]) -> Result<Self, String> {
        let dir = std::env::temp_dir().join("opencluely-stt");
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("Could not create transcription temp directory: {e}"))?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("turn-{}-{nanos}-{seq}.wav", std::process::id()));
        std::fs::write(&path, encode_pcm16_wav(samples, SAMPLE_RATE_HZ))
            .map_err(|e| format!("Could not write transcription audio: {e}"))?;
        Ok(Self { path })
    }

    fn path_arg(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempWav {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_args(backend: ExternalBackend, wav: &str, language: &str) -> Vec<String> {
    match backend {
        ExternalBackend::Hex => {
            let mut args = vec!["transcribe".to_string(), "--json".to_string()];
            if let Some(lang) = hex_language(language) {
                args.push("--language".to_string());
                args.push(lang);
            }
            args.push(wav.to_string());
            args
        }
        ExternalBackend::Handy => vec![
            "--transcribe-file".to_string(),
            wav.to_string(),
            "--json".to_string(),
        ],
    }
}

fn tail_chars(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        return trimmed.to_string();
    }
    let skip = trimmed.chars().count() - max;
    trimmed.chars().skip(skip).collect()
}

fn last_error_line(stderr: &str) -> String {
    stderr
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty() && line.starts_with("error:"))
        .or_else(|| stderr.lines().rev().map(str::trim).find(|l| !l.is_empty()))
        .unwrap_or("")
        .to_string()
}

/// Parses the JSON reply Hex prints for `hex transcribe --json`.
///
/// Success: `{"version":6,"status":"transcript","text":"..."}`.
/// No speech: exit code 4 / `code == "no-speech"` -> empty string.
pub fn parse_hex_reply(
    stdout: &str,
    success: bool,
    exit_code: Option<i32>,
    stderr: &str,
) -> Result<String, String> {
    if let Ok(value) = serde_json::from_str::<Value>(stdout.trim()) {
        let status = value
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if status == "transcript" {
            return Ok(value
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_string());
        }
        if status == "error" {
            let code = value.get("code").and_then(Value::as_str).unwrap_or("error");
            if code == "no-speech" {
                return Ok(String::new());
            }
            let message = value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Hex transcription failed");
            return Err(format!("Hex: {message}"));
        }
        if success && let Some(text) = value.get("text").and_then(Value::as_str) {
            return Ok(text.trim().to_string());
        }
    }
    if exit_code == Some(4) {
        return Ok(String::new());
    }
    let detail = if !stdout.trim().is_empty() {
        stdout.trim()
    } else {
        stderr.trim()
    };
    let suffix = exit_code
        .map(|code| format!(" (exit {code})"))
        .unwrap_or_default();
    Err(format!(
        "Hex transcription failed{suffix}: {}",
        tail_chars(detail, MAX_ERROR_CHARS)
    ))
}

/// Parses the JSON line Handy prints for `handy --transcribe-file <wav> --json`.
///
/// Success: `{"audio_secs":1.0,"best_ms":2670,...,"text":""}`; Handy logs go to stderr, so the
/// JSON object is located even if a log line leaks into stdout.
pub fn parse_handy_reply(
    stdout: &str,
    success: bool,
    exit_code: Option<i32>,
    stderr: &str,
) -> Result<String, String> {
    let json_start = stdout.find('{');
    let json_end = stdout.rfind('}');
    if let (Some(start), Some(end)) = (json_start, json_end)
        && start < end
        && let Ok(value) = serde_json::from_str::<Value>(&stdout[start..=end])
        && let Some(text) = value.get("text").and_then(Value::as_str)
        && success
    {
        return Ok(text.trim().to_string());
    }
    if success {
        return Ok(String::new());
    }
    let detail = last_error_line(stderr);
    let detail = if detail.is_empty() {
        tail_chars(stdout, MAX_ERROR_CHARS)
    } else {
        tail_chars(&detail, MAX_ERROR_CHARS)
    };
    let suffix = exit_code
        .map(|code| format!(" (exit {code})"))
        .unwrap_or_default();
    Err(format!("Handy transcription failed{suffix}: {detail}"))
}

async fn run_cli(
    program: &Path,
    args: &[String],
    label: &str,
) -> Result<(bool, Option<i32>, String, String), String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        // CREATE_NO_WINDOW so the CLI child never flashes a console window over the overlay.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let output = tokio::time::timeout(CLI_TIMEOUT, command.output())
        .await
        .map_err(|_| {
            format!(
                "{label} transcription timed out after {}s",
                CLI_TIMEOUT.as_secs()
            )
        })?
        .map_err(|e| format!("Failed to start {label} CLI (`{}`): {e}", program.display()))?;
    Ok((
        output.status.success(),
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    ))
}

async fn run_backend(
    backend: ExternalBackend,
    binary: &Path,
    wav: &TempWav,
    language: &str,
) -> Result<String, String> {
    let args = build_args(backend, &wav.path_arg(), language);
    let (success, code, stdout, stderr) = run_cli(binary, &args, backend.label()).await?;
    match backend {
        ExternalBackend::Hex => parse_hex_reply(&stdout, success, code, &stderr),
        ExternalBackend::Handy => parse_handy_reply(&stdout, success, code, &stderr),
    }
}

/// Transcribes one 16 kHz mono utterance using whichever local CLI engine is selected.
///
/// `HexOrHandy` prefers Hex and falls back to Handy when Hex is missing or fails (for example a
/// fresh Hex install with no speech model downloaded yet), so each machine uses whichever of the
/// two CLIs it actually has working.
pub async fn transcribe_external(
    mode: SttEngineMode,
    language: &str,
    samples: &[f32],
) -> Result<String, String> {
    if samples.is_empty() {
        return Ok(String::new());
    }
    let wav = TempWav::write(samples)?;
    if mode == SttEngineMode::HexOrHandy {
        let hex = locate_binary(ExternalBackend::Hex);
        let handy = locate_binary(ExternalBackend::Handy);
        return match (hex, handy) {
            (Some(hex_bin), handy_bin) => {
                let hex_result = run_backend(ExternalBackend::Hex, &hex_bin, &wav, language).await;
                if hex_result.is_ok() {
                    return hex_result;
                }
                if let Some(handy_bin) = handy_bin
                    && let Ok(text) =
                        run_backend(ExternalBackend::Handy, &handy_bin, &wav, language).await
                {
                    return Ok(text);
                }
                hex_result
            }
            (None, Some(handy_bin)) => {
                run_backend(ExternalBackend::Handy, &handy_bin, &wav, language).await
            }
            (None, None) => Err(format!(
                "Neither Hex nor Handy CLI is available. {} {}",
                ExternalBackend::Hex.install_hint(),
                ExternalBackend::Handy.install_hint()
            )),
        };
    }
    let (backend, binary) = resolve_backend(mode)?;
    run_backend(backend, &binary, &wav, language).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_transcript_reply_is_read() {
        let reply = r#"{"version":6,"status":"transcript","text":"  Ship it.  "}"#;
        assert_eq!(
            parse_hex_reply(reply, true, Some(0), "").unwrap(),
            "Ship it."
        );
    }

    #[test]
    fn hex_no_speech_is_empty_not_an_error() {
        let reply = r#"{"version":6,"status":"error","code":"no-speech","message":"No speech"}"#;
        assert_eq!(parse_hex_reply(reply, false, Some(4), "").unwrap(), "");
        assert_eq!(parse_hex_reply("", false, Some(4), "").unwrap(), "");
    }

    #[test]
    fn hex_model_error_keeps_its_message() {
        let reply = r#"{"version":6,"status":"error","code":"model-unavailable","message":"`parakeet_unified_en` isn't downloaded; run `hex model install parakeet_unified_en`"}"#;
        let err = parse_hex_reply(reply, false, Some(1), "").unwrap_err();
        assert!(
            err.contains("hex model install parakeet_unified_en"),
            "{err}"
        );
    }

    #[test]
    fn handy_reply_is_read_even_beside_log_noise() {
        let stdout = "some log line\n{\"audio_secs\":1.0,\"best_ms\":10,\"text\":\" hello \"}\n";
        assert_eq!(
            parse_handy_reply(stdout, true, Some(0), "").unwrap(),
            "hello"
        );
    }

    #[test]
    fn handy_empty_transcript_is_empty() {
        let stdout = r#"{"audio_secs":1.0,"best_ms":10,"text":""}"#;
        assert_eq!(parse_handy_reply(stdout, true, Some(0), "").unwrap(), "");
    }

    #[test]
    fn handy_failure_reports_the_error_line() {
        let stderr = "[info] loading model\nerror: load_model('x') failed: Model not found: x\n";
        let err = parse_handy_reply("", false, Some(1), stderr).unwrap_err();
        assert!(err.contains("Model not found: x"), "{err}");
    }

    #[test]
    fn args_target_the_finished_wav_for_both_clis() {
        let hex = build_args(ExternalBackend::Hex, "/tmp/a.wav", "en");
        assert_eq!(
            hex,
            vec!["transcribe", "--json", "--language", "en", "/tmp/a.wav"]
        );
        let hex_auto = build_args(ExternalBackend::Hex, "/tmp/a.wav", "auto");
        assert_eq!(hex_auto, vec!["transcribe", "--json", "/tmp/a.wav"]);
        let handy = build_args(ExternalBackend::Handy, "/tmp/a.wav", "en");
        assert_eq!(handy, vec!["--transcribe-file", "/tmp/a.wav", "--json"]);
    }

    #[test]
    fn temp_wav_is_16khz_mono_pcm_and_removed_on_drop() {
        let path;
        {
            let wav = TempWav::write(&[0.0, 0.5, -0.5, 1.0]).unwrap();
            path = wav.path.clone();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
            // fmt chunk: format at 20, channels at 22, sample rate at 24, bits at 34.
            assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 1);
            assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1);
            assert_eq!(
                u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
                16_000
            );
            assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), 16);
            assert!(bytes.len() > 44);
        }
        assert!(!path.exists(), "temp wav should be deleted on drop");
    }

    #[test]
    fn engine_helpers_classify_external_modes() {
        for mode in [
            SttEngineMode::Hex,
            SttEngineMode::Handy,
            SttEngineMode::HexOrHandy,
        ] {
            assert!(is_external_engine(mode));
            assert!(!supports_live_captions(mode));
        }
        assert!(!is_external_engine(SttEngineMode::LocalWhisper));
        assert!(supports_live_captions(SttEngineMode::LocalWhisper));
    }
}
