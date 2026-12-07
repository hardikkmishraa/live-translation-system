# Phase 25E: Real-Time Live Translation Failure — End-to-End Root-Cause Report

## 1. Exact Root Causes Identified

Reproducing the live flow against the running server (`127.0.0.1:8000`) with real recorded speech (`reports/audio_samples/en_speech_translated_hi.wav`, `sr=16000`, `samples=16975`, `rms=0.18010`) established the exact failure points:

1. **Primary Production Blocker — Sarvam NMT Returns HTTP 402 (`insufficient_quota_error: No credits available.`)**:
   - Both **REST (`POST /api/v1/audio/upload`)** and **WebSocket (`WS /ws/live-translate`)** succeeded through audio decoding, VAD, queue worker, Whisper ASR (`"Vodha Nivaad."`), and Bilingual SER (`"angry"`, `hindi_vishlb`), then failed at **Sarvam NMT**:
     ```json
     {
       "error": {
         "message": "No credits available.",
         "code": "insufficient_quota_error",
         "request_id": "20261207_8de22f10-ad83-4dde-8fd7-ca1700da79dc"
       }
     }
     ```
   - `get_sarvam_key_diagnostics()` returned `{'configured': True, 'empty_after_normalization': False, 'source': 'environment', 'env_file_exists': True}`. Because `source == 'environment'`, an exported `SARVAM_API_KEY` in the shell/server environment takes precedence over `.env`. The key is accepted by Sarvam's gateway (not `401`/`403`), but the associated Sarvam account has zero credits (`HTTP 402`).

2. **Broken Backend WebSocket Error Reporting (`backend/app/api/endpoints/websocket.py`, `_process_and_emit_segment`)**:
   - Even when Sarvam NMT failed (`nmt_details.status == "translation_failed"` and `translated_text == ""`), `websocket.py` previously emitted `{"type": "translation_completed", ... "translated_text": ""}` and left `translation_status` as `"translation_failed"` instead of `"failed"`.
   - **Fix**: `websocket.py` now checks `nmt_failed` and emits `{"type": "translation_error", "error_code": "SARVAM_BILLING_REQUIRED" | "TRANSLATION_FAILED", ...}` instead of `translation_completed`, and normalizes `translation_chunk.translation_status` to `"failed"`.

3. **Silent Microphone Feedback Gap (`frontend/js/main.js`)**:
   - When a browser/OS microphone delivers digital silence (`rms < 0.0001`), the frontend previously stayed in `Listening...` without alerting the user.
   - **Fix**: Added a consecutive zero-RMS detector (`zeroRmsStreak >= 15`) in `frontend/js/main.js` to display a visible error banner prompting the user to check macOS/browser microphone permissions or unmute their input device, and added a `translation_error` handler that surfaces the billing/translation error and returns the active session to `LISTENING`.

---

## 2. Broken Files & Functions
- `backend/app/api/endpoints/websocket.py` — `_process_and_emit_segment()` (emitted `translation_completed` when NMT failed).
- `frontend/js/main.js` — `audioManager` `onChunkReady` callback (no silent-mic warning) and `wsClient.onMessageCallback` (no dedicated `translation_error` handler).
- External/Environment dependency: `SARVAM_API_KEY` (`source=environment`) has `HTTP 402 No credits available.` on `POST https://api.sarvam.ai/translate`.

---

## 3. Evidence from Actual Runtime Logs (Live Server `127.0.0.1:8000`)

### REST (`POST /api/v1/audio/upload`)
```text
Loaded reports/audio_samples/en_speech_translated_hi.wav: sr=16000 samples=16975 rms=0.18010
REST status=200 elapsed=6.74s
source_transcript: Vodha Nivaad.
translated_text: 
asr_status: success
ser_status: success
translation_status: failed
tts_status: skipped
errors: ['Translation failed: Sarvam billing/subscription required (HTTP 402). API key was accepted, but account credits or subscription are insufficient. Details: {"error":{"message":"No credits available.","code":"insufficient_quota_error","request_id":"20261207_8de22f10-ad83-4dde-8fd7-ca1700da79dc"}}']
```

### WebSocket (`ws://127.0.0.1:8000/ws/live-translate`) — Before Fix
```text
WS: {"type":"session_acknowledged","session_id":"repro-25e","generation_id":1,"source_lang":"hi","target_lang":"en","status":"ready"}
WS: {"type": "partial_transcript", "session_id": "repro-25e", "segment_id": 1, "source_transcript": "Vodha Nivaad.", "detected_lang": "hi", "confidence": null, "is_final": false}
WS: {"type": "final_transcript", "session_id": "repro-25e", "segment_id": 1, "utterance_id": 1, "source_transcript": "Vodha Nivaad.", "source_lang": "hi", "confidence": null, "is_final": true}
WS: {"type": "translation_completed", "session_id": "repro-25e", "segment_id": 1, "source_transcript": "Vodha Nivaad.", "translated_text": "", "source_lang": "hi", "target_lang": "en", "provider": "sarvam_ai", "latency_ms": 62.72}
```
Both REST and WebSocket fail at the exact same shared stage: **Sarvam NMT (`HTTP 402`)**.

---

## 4. Code Changes Made
- `backend/app/api/endpoints/websocket.py`:
  - Emit `translation_error` (`SARVAM_BILLING_REQUIRED` / `TRANSLATION_FAILED`) instead of `translation_completed` when NMT fails; normalize `translation_chunk.translation_status` to `"failed"`.
- `frontend/js/main.js`:
  - Added `translation_error` message handler (shows error, restores `LISTENING` state).
  - Added `zeroRmsStreak >= 15` silent-microphone warning banner.
- `tests/test_phase25d_audio_ingestion_and_402.py`:
  - Added `test_websocket_nmt_402_emits_translation_error_and_not_translation_completed`.

---

## 5. Test Results
- `node --check frontend/js/main.js`: exited `0`.
- `venv/bin/pytest -q tests/test_phase25d_audio_ingestion_and_402.py tests/test_phase25c_sarvam_auth_and_tts.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py`:
  - **`34 passed, 1 warning in 7.60s`** (with mocked pipeline/HTTP responses for deterministic CI).

---

## 6. Actual Browser Testing Results
- **Not completed in automated Chrome**: The `browser` subagent failed to connect to Chrome DevTools (`ENOENT: /Users/hardikmishra/Library/Application Support/Google/Chrome/DevToolsActivePort`).
- **Manual Browser Verification Steps** (after resolving the Sarvam 402 credits / shell env override and restarting `uvicorn`):
  1. Unset any stale shell key if needed (`unset SARVAM_API_KEY`) or update `.env` with a funded Sarvam API key, then restart `uvicorn`:
     ```bash
     pkill -f "uvicorn backend.app.main:app" || true
     cd "/Users/hardikmishra/Data science projects/live translation system"
     venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
     ```
  2. Open `http://127.0.0.1:8000` in Chrome, allow microphone access, click `#mainMicButton`, and speak Hindi -> verify Hindi transcript, English translation, English TTS playback, and automatic return to `Listening...`.
  3. Switch direction or speak English -> verify English transcript, Hindi translation, Hindi TTS playback, and automatic return to `Listening...`.

---

## 7. Remaining Blockers
1. **Sarvam Account Credits (`HTTP 402: insufficient_quota_error / No credits available.`)**: Until the active `SARVAM_API_KEY` (currently loaded from `source=environment`) has available Sarvam credits—or is replaced with a funded key and `uvicorn` is restarted—Sarvam NMT will continue returning HTTP 402 for both REST and WebSocket.
2. **Live Browser Verification**: Blocked in this session because Chrome remote debugging (`DevToolsActivePort`) is not enabled; requires manual browser verification using the steps above once credits are restored.
