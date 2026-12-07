# Critical Bug Investigation: Translation Text Appears but Translated Audio Is Not Playing

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** 2026-12-07

---

## 1. Exact Root Cause

1. **Primary Root Cause — Dead-Code `generation_id` Synchronization in `frontend/js/main.js`:**
   - On `session_start`, `backend/app/api/endpoints/websocket.py` increments `generation_id` (`0 -> 1`) and emits `session_acknowledged` with `generation_id: 1`.
   - In `frontend/js/main.js`, `wsClient.onMessageCallback` handled `if (msg.type === 'recording_started' || msg.type === 'session_acknowledged')` at the top of the `if/else if` chain **without** calling `playbackQueue.setSession(msg.session_id, msg.generation_id)`.
   - A duplicate `else if (msg.type === 'session_acknowledged' || msg.type === 'recording_started')` branch further down in the same chain was **unreachable dead code**.
   - Consequently, `playbackQueue.generationId` remained `0`. Every subsequent `audio_ready` and `translation_chunk` event (carrying `generation_id: 1`) failed the check `Number(meta.generationId) !== this.generationId` in `ProgressivePlaybackQueue.enqueueSegment()` and was **silently dropped**, while `results.renderSuccess(msg, recordedBlob, false)` still rendered the translated text (`"Namaskar. How are you?"`), detected emotion (`Neutral`), and `Download WAV` button.

2. **Secondary Root Cause — Sequence Reset on `Stop` Flush (`frontend/js/main.js` + `frontend/js/playback_queue.js`):**
   - Clicking **Stop** (`btnStopLive`) sent `{ action: 'stop' }` (which flushes the final utterance on the backend) while immediately calling `playbackQueue.stopAndClear()`, resetting `expectedNextSegmentId = 1`. If any prior segment had already been processed in that session, the flushed final segment (`segment_id >= 2`) arrived with `segmentId > expectedNextSegmentId` and was stashed indefinitely.

3. **Tertiary UX Gaps — Autoplay Rejection & Silent TTS Failure (`frontend/js/playback_queue.js`, `frontend/js/results.js`):**
   - If browser autoplay blocked `audio.play()`, `PlaybackQueue` silently called `finalizeAndAdvance()` and revoked the `blob:` URL with no manual Play button.
   - If TTS failed while translation succeeded, no error was surfaced to the user.

---

## 2. Files Modified

- `frontend/js/main.js`:
  - Removed the unreachable `else if` branch and called `playbackQueue.setSession(msg.session_id, msg.generation_id, true)` directly in the `session_acknowledged` / `recording_started` handler.
  - Wired `onAutoplayBlocked` and `onPlaybackError` callbacks on `ProgressivePlaybackQueue`.
  - Updated `btnStopLive` to call `playbackQueue.stopAndClear({ preserveSequence: true })`.
  - Added `audio_url` fallback when `audio_base64` is absent on `audio_ready` / `translation_chunk`, and resumed paused `playbackQueue.currentAudio` on `btnPauseLive` Resume.
- `frontend/js/playback_queue.js`:
  - Added `resetSequence` support to `setSession(...)` and `preserveSequence` option to `stopAndClear(options)`.
  - Added `onAutoplayBlocked` and `onPlaybackError` callbacks in `_playNext()`.
- `frontend/js/results.js`:
  - Added `showManualPlayPrompt()` and `playGeneratedAudio()` for `#btnManualPlayAudio` when browser autoplay blocks playback.
  - Added explicit error surfacing when translated text is present but TTS audio generation fails.
- `frontend/index.html`:
  - Added `#btnManualPlayAudio` (`Play Audio`) inside `.stage-controls-row` (hidden by default until autoplay is blocked).
- `tests/test_audio_playback_fix.py`:
  - Added focused automated tests for TTS synthesis, REST translation audio, WebSocket `generation_id` + `audio_ready` contract, `main.js` handler wiring, and `ProgressivePlaybackQueue` Node.js execution.

---

## 3. Backend Audio Generation Results

Tested `EmotionPreservingTTS` directly in `venv/bin/python`:
- **Sarvam TTS (`SarvamTTSProvider`)**: Returned HTTP `402` (`insufficient_quota_error`: `"No credits available."`) and cleanly triggered cascading fallback.
- **Edge-TTS (`EdgeTTSProvider`)**: Unavailable in this environment (`edge_tts package is not installed`) and cleanly fell back.
- **macOS Native TTS (`MacOSTTSProvider`)**: **Succeeded** for both languages:
  - English (`"Namaskar. How are you?"`): `54,866` bytes, `wav`, `16000 Hz`, `27,411` samples, voice `Samantha`.
  - Hindi (`"नमस्ते। आप कैसे हैं?"`): `59,606` bytes, `wav`, `59,606` bytes total, voice `Lekha`.

---

## 4. Automated Test Results

- `node --check frontend/js/playback_queue.js frontend/js/results.js frontend/js/main.js` — passed.
- `venv/bin/pytest -q tests/test_audio_playback_fix.py tests/test_frontend.py tests/test_phase24b2_frontend_voice_studio.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py tests/test_phase24b1_voice_config.py` — **45 passed in 25.93s**.

---

## 5. Real Browser Verification & Remaining Limitations

- **Browser Automation Limitation**: Chrome DevTools remote debugging (`DevToolsActivePort`) is not enabled in this environment, so live microphone capture and physical speaker playback in Chrome could not be driven automatically by the agent.
- **Sarvam / Edge-TTS Quotas & Dependencies**: Sarvam TTS currently returns `402 insufficient_quota_error` on the configured key and `edge_tts` is not installed; runtime synthesis on macOS therefore relies on `MacOSTTSProvider` (`say` -> `16 kHz` WAV) via automatic fallback.
