# Phase 25B: Automatic Hands-Free Turn-Taking Report

**Workspace:** `/Users/hardikmishra/Data science projects/live translation system`  
**Date:** 2026-12-07

---

## 1. Design & Architecture

VoiceAffect now supports **single-tap hands-free conversation** (`idle -> listening -> user_speaking -> processing -> speaking_translation -> listening`):
- **Client-Side VAD (`frontend/js/vad_controller.js`)**: Adaptive RMS energy + noise-floor hysteresis VAD with:
  - `speechStartMs = 250` ms sustained voice onset
  - `endpointingSilenceMs = 800` ms configurable silence (`400–1500` ms)
  - `minUtteranceMs = 300` ms (ignores coughs/clicks)
  - `preRollMs = 300` ms ring buffer
  - `maxUtteranceMs = 30000` ms (30 s hard cap)
  - Echo-protected barge-in detection during TTS playback (`bargeInMultiplier = 2.6`)
- **Turn Manager (`frontend/js/turn_manager.js`)**: Single source of truth exposing `document.body.dataset.voiceState` and `window` `CustomEvent('voiceaffect:statechange')`, driving per-state orb animations in `frontend/css/layout.css` and tracking `endToAudioMs`.
- **Server-Side Safety Net (`backend/app/api/endpoints/websocket.py`, `streaming_session.py`)**: Sample-accurate `StreamingVADChunker` (`SILENCE_DURATION_MS = 850.0`, `MAX_BUFFER_SAMPLES = 30 s`, `PRE_ROLL_SAMPLES = 250 ms`) ensures turns finalize even if a client drops `utterance_end`.

---

## 2. WebSocket Protocol (Additive & Backward-Compatible)

- **Client -> Server**:
  - `session_start`: accepts optional `voice_config` and `endpointing_silence_ms` (clamped `400–1500` ms).
  - Binary PCM16 frames (`16 kHz` mono).
  - `utterance_end`: client VAD signals end of speech -> flushes current buffer.
  - `interrupt`: barge-in -> increments `generation_id`, cancels partial ASR, resets VAD, emits `cancelled`.
  - `session_end` / `stop`: clean session termination.
- **Server -> Client**:
  - `session_acknowledged`, `partial_transcript`, `final_transcript`, `emotion_updated`, `translation_completed`, `audio_ready`, `translation_chunk` (tagged with `utterance_id` and `generation_id`), `cancelled`, `processing_error`.

---

## 3. Tunables & Known Limitations

- **Tunables**: `endpointing_silence_ms` (`400–1500` ms, default `800`), `speechStartMs` (`250` ms), `minUtteranceMs` (`300` ms), `preRollMs` (`300` ms), `maxUtteranceMs` (`30000` ms), `bargeInMultiplier` (`2.6x`).
- **Known Limitations**:
  - **Sarvam API Quota**: The configured `SARVAM_API_KEY` currently returns `HTTP 402 insufficient_quota_error`; Whisper ASR (`~252 ms`), Bilingual SER (`~201 ms`), and `MacOSTTSProvider` fallback work end-to-end, while Sarvam NMT requires topped-up credits to return translated text on live runs.
  - **Barge-In Sensitivity**: `AudioCaptureManager.setEchoSuppressed(true)` suspends mic forwarding during TTS playback by default to guarantee zero acoustic echo loops on speakers without hardware AEC.

---

## 4. Automated Test Results

- `node --check` on all 12 JS modules in `frontend/js/` — **passed**.
- `venv/bin/pytest -q tests/test_phase25a_live_pipeline_debug.py tests/test_phase25b_auto_turn_taking.py tests/test_automatic_voice_turn_detection.py tests/test_critical_voice_pipeline_fix.py tests/test_audio_playback_fix.py tests/test_frontend.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py tests/test_phase24b1_voice_config.py tests/test_phase24b1_1_isolation_and_tuning.py tests/test_phase24b2_frontend_voice_studio.py` — **61 passed in 15.27s**.

---

## 5. Manual Test Script

1. **Start the server** (if port `8000` is occupied by an older instance, stop it first or run on `8000`):
   ```bash
   cd "/Users/hardikmishra/Data science projects/live translation system"
   venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
2. **Open Chrome** at `http://127.0.0.1:8000` and do a hard refresh (`Cmd + Shift + R`).
3. **Tap `#mainMicButton` once** -> state transitions `idle -> listening` (`"Listening..."`, gentle breathing orb).
4. **Speak a short Hindi sentence** (e.g. `"नमस्ते, आज मौसम बहुत अच्छा है"`) -> state transitions `user_speaking` (orb reacts to mic level).
5. **Pause ~1 second** -> VAD automatically fires `utterance_end`:
   - State transitions `processing` (`"Translating..."`) -> `speaking_translation` (`"Speaking..."`, translated English audio plays automatically) -> `listening` (`"Listening again..."`).
6. **Tap `#mainMicButton` again** (or click **End Conversation**) -> session closes cleanly and returns to `idle`.
