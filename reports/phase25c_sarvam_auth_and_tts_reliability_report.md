# Phase 25C: Sarvam Authentication & Voice Output Recovery Report

## 1. Executive Summary
Phase 25C resolves the production `HTTP 403 invalid_api_key_error` authentication failure, eliminates silent TTS audio drops and empty-WAV errors, and decouples text translation success from TTS synthesis failure across the backend and frontend.

All **85 automated tests** across Phase 25C (`tests/test_phase25c_sarvam_auth_and_tts.py`, 14 tests) and 12 regression suites passed, alongside `node --check` on modified frontend ES6 modules. Outbound DNS (`api.sarvam.ai`) is blocked in the command sandbox (`nodename nor servname provided`), so live Sarvam API verification is documented as a safe local-terminal check.

---

## 2. Root Causes Identified

1. **API Key Resolution & Normalization Gaps (`backend/app/config.py`)**
   - Process environment overrides (`SARVAM_API_KEY` exported in an older shell or running `uvicorn` process) could silently shadow `.env`, or values containing surrounding quotes/whitespace/newlines could be passed verbatim in `api-subscription-key` headers.
   - No safe diagnostic helper existed to report configuration state and source (`environment` vs `.env` vs `missing`) without risking secret exposure.

2. **Unclassified Sarvam TTS Auth Failures & Retry Loops (`backend/app/models/tts_sarvam.py`)**
   - `401`/`403` responses were not cleanly separated into `invalid_or_revoked_key` vs `permission_or_subscription_issue`, and auth failures needed immediate fail-fast behavior (0 retries) vs bounded single-retry on `429`/`5xx`.
   - `SarvamTTSProvider.__init__` needed dynamic `resolve_sarvam_api_key()` lookup rather than relying solely on stale import-time values.

3. **Silent Provider Substitution & Weak WAV Validation (`backend/app/models/tts.py`)**
   - Explicit provider selection (`provider="sarvam"`, `"edge_tts"`, `"macos_native"`) previously fell back silently to other providers instead of returning a structured error when the user explicitly chose a provider.
   - Audio validation only checked `len(audio_bytes) > 44`, allowing header-only or corrupt WAV payloads to propagate.

4. **Coupled Translation/TTS Status & Missing WebSocket `tts_error` Handling**
   - `backend/app/api/endpoints/translation.py` lacked a `<= 44`-byte guard on `/api/v1/audio/{filename}` (Download WAV).
   - `backend/app/api/endpoints/websocket.py` and `frontend/js/main.js` / `frontend/js/results.js` did not emit/handle a dedicated `tts_error` event when `translated_text` succeeded but TTS failed, risking stuck UI turn state.

---

## 3. Changes Implemented

### Backend Configuration & Diagnostics
- **`backend/app/config.py`**:
  - Added `_normalize_secret_value(raw)` to strip whitespace and matching surrounding single/double quotes.
  - Added `resolve_sarvam_api_key() -> Tuple[str, str]` with deterministic precedence: normalized `os.environ["SARVAM_API_KEY"]` (`"environment"`) > `ENV_FILE_PATH` (`".env"`) > `("", "missing")`.
  - Added `get_sarvam_key_diagnostics() -> Dict[str, Any]` returning only `{configured, source}` (never key text, length, prefix, or suffix).
  - Configured `load_dotenv(ENV_FILE_PATH, override=False)` and populated `SARVAM_API_KEY, SARVAM_API_KEY_SOURCE = resolve_sarvam_api_key()`.
- **`backend/app/services/sarvam_diagnostics.py`** *(new)*:
  - Added `classify_sarvam_http_error(status_code, body_text)` and `run_sarvam_auth_diagnostic(timeout=8.0)` executing one minimal controlled `POST https://api.sarvam.ai/text-to-speech` check without logging or returning credentials.

### Sarvam TTS Provider & Orchestrator
- **`backend/app/models/tts_sarvam.py`**:
  - Added `SarvamTTSProviderError(message, category, status_code)`.
  - Resolved key dynamically via `resolve_sarvam_api_key()`.
  - Enforced 0 retries on `401`/`403`/`402` and 1 bounded retry on `429`/`500`/`502`/`504`.
  - Classified errors into `missing_key`, `invalid_or_revoked_key`, `permission_or_subscription_issue`, `rate_limit`, `malformed_response`, `empty_audio`, `network_failure`, and `provider_service_failure`.
- **`backend/app/models/tts.py`**:
  - Implemented **Mode A (`auto`)** cascading fallback (`Sarvam -> Edge-TTS -> macOS native`) vs **Mode B (explicit `sarvam` / `edge_tts` / `macos_native`)** with `allow_fallback=False` (no silent substitution; structured `tts_error` result returned).
  - Added `EmotionPreservingTTS.validate_audio_result(res)` checking non-empty payload, `> 44` bytes, `RIFF`/`WAVE` headers, and `soundfile.info()` stream validity (`samplerate > 0`, `channels >= 1`, `frames > 0`).
  - Populated `res.details` with `selected_provider`, `actual_provider`, `tts_status`, `fallback_used`, `fallback_reason`, `audio_available`, and `error_category`.

### Pipeline, REST, WebSocket & Frontend Decoupling
- **`backend/app/services/pipeline.py`**:
  - Set `tts_status = "fallback"` when `fallback_used` is true, else `"success"` (or `"failed"`/`"skipped"` when synthesis fails/is omitted), keeping `translation_status` independent.
- **`backend/app/api/endpoints/translation.py`**:
  - Added `validated.stat().st_size <= 44` -> HTTP `422` guard in `stream_audio_file` (`/api/v1/audio/{filename}`).
- **`backend/app/api/endpoints/websocket.py`**:
  - Emits `tts_error` event when `translated_text` succeeds but TTS fails, and includes `tts_status`, `tts_fallback_used`, `tts_actual_provider`, `tts_error`, and `tts_error_category` on `audio_ready` / `translation_chunk` without closing the WebSocket session.
- **`frontend/js/main.js` & `frontend/js/results.js`**:
  - Handled `msg.type === 'tts_error'` to surface non-blocking error notices and return active voice mode cleanly to `LISTENING` instead of stalling.
  - Wrapped `btnDownloadAudio.onclick` in `try/catch` to handle `422`/empty-audio responses gracefully.

---

## 4. Verification Results

### Frontend Syntax Check
```bash
node --check frontend/js/main.js frontend/js/results.js
```
- **Result**: Exit code `0` (passed).

### Automated Test Suite (85 Passed, 0 Failed)
Ran `venv/bin/pytest -q` across Phase 25C + 12 regression suites:
- `tests/test_phase25c_sarvam_auth_and_tts.py` (14 tests: config normalization/precedence, secret non-leakage, mocked Sarvam 401/402/403/429/500/timeout/malformed/empty/valid WAV, `validate_audio_result`, Mode A auto fallback, Mode B explicit non-fallback, Download WAV 200/422, WebSocket `tts_error` + session survival)
- `tests/test_phase25a_live_pipeline_debug.py`
- `tests/test_phase25b_auto_turn_taking.py`
- `tests/test_automatic_voice_turn_detection.py`
- `tests/test_critical_voice_pipeline_fix.py`
- `tests/test_audio_playback_fix.py`
- `tests/test_frontend.py`
- `tests/test_phase19b_ws_stability.py`
- `tests/test_phase19c_stream_reliability.py`
- `tests/test_phase24b1_voice_config.py` *(updated dummy WAV fixture to valid PCM16 WAV and Mode A `provider="auto"` for fallback test)*
- `tests/test_phase24b1_1_isolation_and_tuning.py` *(updated dummy WAV fixture to valid PCM16 WAV and Mode A `provider="auto"` for fallback test)*
- `tests/test_phase24b2_frontend_voice_studio.py`
- `tests/test_tts_emotion.py` *(updated dummy WAV fixture to valid PCM16 WAV)*

**Result**: `85 passed, 1 warning in 74.25s`.

---

## 5. Local Verification & Server Restart Instructions

Because outbound DNS is disabled inside the agent sandbox and an older `uvicorn` process was previously bound on port `8000`, run the following from your local terminal to verify live Sarvam authentication and restart the server with the updated code and `.env`:

1. **Check live Sarvam authentication safely (never prints the key):**
   ```bash
   cd "/Users/hardikmishra/Data science projects/live translation system"
   venv/bin/python -c "from backend.app.services.sarvam_diagnostics import run_sarvam_auth_diagnostic; print(run_sarvam_auth_diagnostic())"
   ```
   - If `category == "invalid_or_revoked_key"` (`status_code: 403`), check whether your shell has a stale `SARVAM_API_KEY` (`source == "environment"`) overriding `.env`, or regenerate the key in the Sarvam dashboard and update `.env`.

2. **Restart `uvicorn` cleanly:**
   ```bash
   pkill -f "uvicorn backend.app.main:app" || true
   venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
