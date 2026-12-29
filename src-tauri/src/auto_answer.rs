use crate::AppState;
use crate::config::settings::AudioSourceMode;
use serde_json::Value;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Listener, Manager};
use tracing::warn;

/// Minimum wait after a finalized transcript line even when `vad_silence_ms >= auto_answer_silence_ms`,
/// so back-to-back finalized fragments merge into one question instead of triggering twice.
const MIN_POST_FINAL_GRACE_MS: u64 = 300;

static STATE: OnceLock<Mutex<AutoAnswerState>> = OnceLock::new();

#[derive(Default)]
struct AutoAnswerState {
    pending: Vec<String>,
    generation: u64,
}

fn state() -> &'static Mutex<AutoAnswerState> {
    STATE.get_or_init(|| Mutex::new(AutoAnswerState::default()))
}

/// Returns true when a speaker label should trigger auto-answer under the configured mode.
/// In `interviewer` mode (the default), host mic (`you`) is also accepted when the app is
/// listening in Mic-only mode so solo testing still auto-answers.
pub fn speaker_matches(speaker: &str, mode: &str, audio_source_mode: AudioSourceMode) -> bool {
    match mode {
        "all" => matches!(speaker, "interviewer" | "you" | "client"),
        "both" => matches!(speaker, "interviewer" | "you"),
        "you" => speaker == "you",
        _ => {
            speaker == "interviewer"
                || (speaker == "you" && audio_source_mode == AudioSourceMode::Mic)
        }
    }
}

/// Remaining silence to wait after a finalized transcript line so total silence from the end
/// of speech matches `auto_answer_silence_ms` (since `vad_silence_ms` has already elapsed).
pub fn post_final_wait_ms(auto_answer_silence_ms: u32, vad_silence_ms: u32) -> u64 {
    u64::from(auto_answer_silence_ms.saturating_sub(vad_silence_ms)).max(MIN_POST_FINAL_GRACE_MS)
}

fn should_buffer_text(text: &str) -> bool {
    text.trim().chars().count() >= 2
}

fn drain_prompt(pending: &mut Vec<String>) -> Option<String> {
    let joined = pending
        .drain(..)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    (!joined.is_empty()).then_some(joined)
}

/// Cancels any pending countdown and drops buffered speech.
pub fn clear() {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.pending.clear();
    guard.generation = guard.generation.wrapping_add(1);
}

/// Clears any queued auto-answer when the user turns auto-answer off.
pub fn on_settings_updated(enabled: bool) {
    if !enabled {
        clear();
    }
}

/// Registers the transcript listener that triggers an AI answer after silence completes.
pub fn init(app: &AppHandle) {
    let _ = state();
    let app_handle = app.clone();
    app.listen("hud:transcript-line", move |event| {
        let Ok(value) = serde_json::from_str::<Value>(event.payload()) else {
            return;
        };
        let speaker = value
            .get("speaker")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let text = value
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let is_final = value
            .get("isFinal")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let app_state = app_handle.state::<AppState>();
        let settings = app_state
            .settings
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default();
        if !settings.auto_answer_enabled {
            clear();
            return;
        }
        if !speaker_matches(
            speaker,
            &settings.auto_answer_speakers,
            settings.audio_source_mode,
        ) {
            return;
        }

        if !is_final {
            // The speaker is still talking: pause the countdown while keeping earlier sentences.
            let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
            guard.generation = guard.generation.wrapping_add(1);
            return;
        }

        if !should_buffer_text(text) {
            return;
        }

        let my_gen = {
            let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
            guard.pending.push(text.trim().to_string());
            guard.generation = guard.generation.wrapping_add(1);
            guard.generation
        };
        let start_panic_gen = app_state.panic_generation.load(Ordering::Acquire);
        let wait = Duration::from_millis(post_final_wait_ms(
            settings.auto_answer_silence_ms,
            settings.vad_silence_ms,
        ));
        let app_for_task = app_handle.clone();
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(wait).await;

            let app_state = app_for_task.state::<AppState>();
            if app_state.panic_generation.load(Ordering::Acquire) != start_panic_gen {
                clear();
                return;
            }
            let still_enabled = app_state
                .settings
                .lock()
                .map(|s| s.auto_answer_enabled)
                .unwrap_or(false);
            if !still_enabled {
                clear();
                return;
            }

            let prompt = {
                let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
                if guard.generation != my_gen {
                    return;
                }
                drain_prompt(&mut guard.pending)
            };
            let Some(prompt) = prompt else {
                return;
            };

            if let Err(err) = crate::voice_submit_prompt(app_for_task.clone(), prompt).await {
                warn!(error = %err, "auto-answer failed");
                let _ = app_for_task.emit("hud:feature-error", &err);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_matching_respects_mode_and_mic_only_fallback() {
        assert!(speaker_matches(
            "interviewer",
            "interviewer",
            AudioSourceMode::Dual
        ));
        assert!(!speaker_matches(
            "you",
            "interviewer",
            AudioSourceMode::Dual
        ));
        assert!(!speaker_matches(
            "client",
            "interviewer",
            AudioSourceMode::Dual
        ));

        assert!(speaker_matches("you", "interviewer", AudioSourceMode::Mic));
        assert!(speaker_matches("you", "you", AudioSourceMode::Dual));
        assert!(!speaker_matches(
            "interviewer",
            "you",
            AudioSourceMode::Dual
        ));

        assert!(speaker_matches(
            "interviewer",
            "both",
            AudioSourceMode::Dual
        ));
        assert!(speaker_matches("you", "both", AudioSourceMode::Dual));
        assert!(!speaker_matches("client", "both", AudioSourceMode::Dual));

        assert!(speaker_matches("client", "all", AudioSourceMode::Dual));
        assert!(speaker_matches("you", "all", AudioSourceMode::Dual));
        assert!(speaker_matches("interviewer", "all", AudioSourceMode::Dual));
    }

    #[test]
    fn post_final_wait_subtracts_vad_silence_with_grace_floor() {
        assert_eq!(post_final_wait_ms(3000, 1800), 1200);
        assert_eq!(post_final_wait_ms(3000, 700), 2300);
        assert_eq!(post_final_wait_ms(3000, 3000), MIN_POST_FINAL_GRACE_MS);
        assert_eq!(post_final_wait_ms(3000, 3200), MIN_POST_FINAL_GRACE_MS);
    }

    #[test]
    fn drain_prompt_joins_buffered_sentences() {
        let mut pending = vec![
            "What is a mutex?".to_string(),
            "  And a semaphore?  ".to_string(),
        ];
        assert_eq!(
            drain_prompt(&mut pending).as_deref(),
            Some("What is a mutex? And a semaphore?")
        );
        assert!(pending.is_empty());
        assert_eq!(drain_prompt(&mut pending), None);
    }

    #[test]
    fn short_noise_fragments_are_ignored() {
        assert!(!should_buffer_text(""));
        assert!(!should_buffer_text(" . "));
        assert!(should_buffer_text("Hi"));
    }
}
