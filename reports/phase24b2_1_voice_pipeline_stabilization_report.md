# Phase 24B.2.1: Voice Pipeline Stabilization & End-to-End Validation Report

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** 2026-12-07

---

## 1. Previous Defects & Status

| Defect | Root Cause | Status |
|---|---|---|
| Inaccurate microphone capture / noise triggering VAD | `autoGainControl: true` + unfiltered linear downsampling (`48 kHz -> 16 kHz`) + missing `AudioContext.resume()` | **Fixed** (`frontend/js/audio.js`) |
| Repeated Whisper hallucination (`"You can also check out this app on your Facebook page"`) | Missing hallucination/loop filters, missing Whisper `no_speech_threshold`/`condition_on_previous_text=False`, un-gated partial ASR, punctuation-sensitive `TranscriptStabilizer` | **Fixed** (`backend/app/models/asr.py`, `streaming_session.py`, `websocket.py`) |
| Translated audio not playing in live mode | Unreachable `playbackQueue.setSession(...)` dead branch leaving `generationId=0` while backend sent `generation_id=1`; `stopAndClear()` resetting `expectedNextSegmentId=1` before Stop flush | **Fixed** (`frontend/js/main.js`, `playback_queue.js`) |
| Stale output / `segment_id` mismatch across session restarts | `btnStartLive` / `btnNewTranslation` did not clear prior stage output; `session_start` did not reset `segment_id = 1` and `enqueued_segment_keys`; `translation_chunk` failed silently on `translation_status == 'failed'` | **Fixed in Phase 24B.2.1** (`results.js`, `main.js`, `websocket.py`) |

---

## 2. Files Modified in Phase 24B.2.1

- `frontend/js/results.js`: Added `resetSessionDisplay(...)` to clear stale transcripts, audio players, `#sayText`, `#btnManualPlayAudio`, and errors cleanly between sessions.
- `frontend/js/main.js`:
  - Called `results.resetSessionDisplay(...)` on `btnStartLive` and `btnNewTranslation`.
  - Updated `#mainMicButton` `aria-pressed` and `aria-label` on recording start/stop.
  - Surfaced `results.showError(...)` when `translation_chunk` reports `translation_status === 'failed'` or empty `translated_text` for non-empty source speech.
- `backend/app/api/endpoints/websocket.py`: Reset `segment_id = 1` and `enqueued_segment_keys.clear()` on `action == "session_start"` so every new session starts cleanly at segment `#1`.

---

## 3. Microphone Validation Results
- Verified `AudioCaptureManager._resampleTo16k(input48k, 48000)` in Node.js: `4800` samples at `48 kHz` downsampled cleanly to `1600` samples at `16 kHz` with anti-aliased box-averaging and expected RMS (`0.25 < rms < 0.45`).
- Verified `autoGainControl: false` and `AudioContext.resume()` guard in `frontend/js/audio.js`.

## 4. ASR & Transcript Stabilization Validation
- Verified `WhisperASRModel.transcribe()` rejects pure silence (`status == "silence_detected"`), filters `"You can also check out this app on your Facebook page."` and degenerate 3+ word n-gram loops, and preserves legitimate 2-word emphasis (`"This is very very good, please wait."`).
- Verified `StreamingVADChunker` clears `_speech_samples` to `0` upon boundary emission and `TranscriptStabilizer` deduplicates punctuation-only differences (`"Hello world."` vs `"hello world"`).

## 5. Translation Validation
- Verified REST `POST /api/text-translate` for both `hi -> en` and `en -> hi` directions with mocked NMT/TTS.
- Verified WebSocket `/ws/live-translate` emits one `final_transcript`, one `audio_ready`, and one `translation_chunk` per utterance with matching `session_id` and `generation_id`, and surfaces translation errors via `results.showError(...)`.

## 6. TTS & Playback Validation
- Verified `EmotionPreservingTTS` produces valid `16 kHz` PCM16 WAV bytes via `MacOSTTSProvider` fallback (`Samantha` for `en`: `54,866` bytes; `Lekha` for `hi`: `59,606` bytes).
- Verified `ProgressivePlaybackQueue` in Node.js: plays segment `#1`, preserves sequence across `stopAndClear({ preserveSequence: true })` for stop-flush segment `#2`, and invokes `onAutoplayBlocked` when `Audio.play()` rejects.

## 7. Automated Test Results
- `node --check` on all 9 frontend JS modules (`api.js`, `audio.js`, `dot_grid.js`, `main.js`, `playback_queue.js`, `research.js`, `results.js`, `voice_studio.js`, `websocket.js`) — **passed**.
- `venv/bin/pytest -q tests/test_critical_voice_pipeline_fix.py tests/test_audio_playback_fix.py tests/test_frontend.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py tests/test_phase24b1_voice_config.py tests/test_phase24b1_1_isolation_and_tuning.py tests/test_phase24b2_frontend_voice_studio.py`:
  - **53 passed in 9.85s** (0 failed, 0 skipped).

## 8. Manual Browser Test Results
- **Not executed automatically**: Chrome DevTools remote debugging (`DevToolsActivePort`) is not enabled in this environment, so live microphone/speaker Tests A–G could not be automated by the agent.
- Manual verification checklist (Tests A–G: short Hindi, short English, 30s continuous, 5s pause between two sentences, 10s silence, natural repetition, and both translation directions) is ready for user execution at `http://127.0.0.1:8000` after `Cmd + Shift + R`.

## 9. Performance Measurements
- Full 53-test automated regression suite completed in **9.85s**.
- Mocked WebSocket `[PipelineTrace]` latency: `asr_ms=5.0`, `nmt_ms=5.0`, `tts_ms=5.0`, `total_pipeline_ms=21.0`, zero duplicate or missing segments.

## 10. Remaining Limitations
- **Sarvam TTS & Edge-TTS**: Sarvam TTS returns `402 insufficient_quota_error` on the configured key and `edge_tts` is not installed, so runtime TTS uses `MacOSTTSProvider` fallback.
- **Manual Browser Audio**: Physical microphone input and speaker output in Chrome require manual user testing on `http://127.0.0.1:8000`.
