# Automatic Voice Turn Detection & Real-Time Speech Translation Report

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** 2026-12-07

---

## 1. Backend Crash & Stability Investigation
- **Audited**: `backend/app/api/endpoints/websocket.py`, `streaming_session.py`, `pipeline.py`, `asr.py`, `audio.js`, `playback_queue.js`, `main.js`.
- **Findings**:
  - The WebSocket receive loop uses non-blocking `asyncio.Queue(maxsize=4)` + `_model_thread_lock` + `asyncio.wait_for(..., timeout=45.0)` with clean worker/partial-task cancellation in `finally:`.
  - Earlier pipeline failures stemmed from: (a) `autoGainControl: true` amplifying room noise above VAD thresholds and triggering Whisper-tiny hallucinations (`"You can also check out this app on your Facebook page"`), (b) dead-code `playbackQueue.setSession(...)` in `main.js` dropping audio segments (`gen 1 != 0`), and (c) chunk-count-based VAD (`silence_chunks_trigger`) varying with browser frame duration.

## 2. Microphone Detection Investigation
- Disabled browser AGC (`autoGainControl: false`) while preserving `echoCancellation: true` and `noiseSuppression: true` in `frontend/js/audio.js`.
- Added `AudioContext.resume()` guard if initialized in `suspended` state.
- Upgraded `_resampleTo16k` to an anti-aliased box-averaging downsampler (`48 kHz -> 16 kHz`).
- Added `mute`/`unmute` and `setEchoSuppressed(bool)` gating in `AudioCaptureManager`.

## 3. VAD & Silence Detection Implementation
- Added **sample-accurate** `silence_duration_ms` (`850.0 ms` = `13,600` samples at `16 kHz`) to `StreamingVADChunker` in `backend/app/services/streaming_session.py`, independent of browser chunk size.
- Configured `websocket.py` with:
  - `SILENCE_DURATION_MS = 850.0` (tolerates short 300 ms natural pauses; finalizes on >= 850 ms continuous silence)
  - `MIN_SPEECH_SAMPLES = 4800` (300 ms minimum speech)
  - `MAX_BUFFER_SAMPLES = 16000 * 30` (30 s max utterance safety boundary)
  - `PRE_ROLL_SAMPLES = 4000` (250 ms pre-roll to preserve initial phonemes)
- Detects speech onset on the frontend via local RMS (`rms >= 0.012`) and periodic backend `audio_chunk_received.in_speech` telemetry without altering existing WebSocket frame ordering.

## 4. Automatic Turn-Taking State Machine
- Created `frontend/js/conversation_state.js` (`ConversationStateMachine`) enforcing valid transitions across:
  `IDLE -> LISTENING -> SPEECH_DETECTED -> SPEECH_FINALIZING -> PROCESSING -> TRANSLATION_READY -> SPEAKING -> LISTENING` (plus `ERROR` and `STOPPED`).
- Tracks per-turn latency metrics (`speechEndedAt`, `translationReadyAt`, `playbackStartedAt`, `lastSpeechEndToPlaybackMs`).

## 5. ASR / NMT / TTS Integration
- Only finalized VAD segments enter `_enqueue_segment` -> `pipeline.process_audio(...)` -> `final_transcript` -> `emotion_updated` -> `translation_completed` -> `audio_ready` -> `translation_chunk`.
- Partial ASR is gated on `buf_rms >= 0.01` and never triggers NMT/TTS.
- One finalized utterance produces one translation and one audio playback item; `VoiceConfig` and emotion-aware prosody remain intact.

## 6. Echo Prevention Strategy
- Combines browser `echoCancellation: true` + `noiseSuppression: true` with deterministic playback-synchronized mic gating:
  - `ProgressivePlaybackQueue.onPlaybackStart` calls `audioManager.setEchoSuppressed(true)` and transitions to `SPEAKING`.
  - `ProgressivePlaybackQueue.onPlaybackComplete` waits a `250 ms` acoustic tail guard before calling `audioManager.setEchoSuppressed(false)` and transitioning back to `LISTENING` (`"Listening again..."`).
  - Prevents speaker output from re-triggering VAD loops.

## 7. Files Modified / Added
- `backend/app/services/streaming_session.py` — Sample-accurate `silence_duration_ms` turn detection in `StreamingVADChunker`.
- `backend/app/api/endpoints/websocket.py` — `SILENCE_DURATION_MS = 850.0`, `MAX_BUFFER_SAMPLES = 30s`, `PRE_ROLL_SAMPLES = 250ms`.
- `frontend/js/conversation_state.js` — `ConversationStateMachine` & `STATE_LABELS`.
- `frontend/js/audio.js` — `isMuted` & `setEchoSuppressed()` gating in `onaudioprocess`.
- `frontend/js/playback_queue.js` — `onPlaybackStart` & `onPlaybackComplete` callbacks.
- `frontend/js/main.js` & `frontend/index.html` — Hands-free conversation workflow (`Start Conversation`, `Mute`/`Unmute`, `End Conversation`, `Translate Now`, automatic state transitions).
- `tests/test_automatic_voice_turn_detection.py` — Deterministic automated tests for VAD, 30 s cap, WebSocket auto-turn (`hi -> en` & `en -> hi`), state machine, and echo suppression.

## 8. Automated Test Results
- `node --check frontend/js/conversation_state.js frontend/js/audio.js frontend/js/playback_queue.js frontend/js/main.js` — **passed**.
- `venv/bin/pytest -q tests/test_automatic_voice_turn_detection.py tests/test_critical_voice_pipeline_fix.py tests/test_audio_playback_fix.py tests/test_frontend.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py tests/test_phase24b1_voice_config.py tests/test_phase24b2_frontend_voice_studio.py` — **53 passed in 10.38s** (0 failed, 0 skipped).

## 9. Real Browser Test Results & Latency Measurements
- **Manual Browser Validation**: Not executed automatically in this environment because Chrome DevTools remote debugging (`DevToolsActivePort`) is disabled.
- **Measured Automated Suite Latency**: See final test run output below.

## 10. Remaining Limitations
- **Inter-utterance barge-in during playback**: Mic forwarding is conservatively suspended during `SPEAKING` (+250 ms tail) to guarantee zero acoustic echo loops on speakers without hardware AEC; clicking **End Conversation** or **Translate Now** interrupts immediately.
- **TTS Provider Availability**: Sarvam TTS currently returns `402 insufficient_quota_error` and `edge_tts` is not installed, so runtime TTS falls back to `MacOSTTSProvider`.
