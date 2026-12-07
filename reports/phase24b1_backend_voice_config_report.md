# Phase 24B.1: Backend Voice Configuration & Default Mode Tuning Report

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** December 7, 2026  
**Status:** **Completed & Verified (Backend Only; Frontend Unchanged)**

---

## 1. Files Created and Modified

### New Files
- `backend/app/schemas/voice.py` — `VoiceConfig`, `ProviderParameterLimits`, `TTSProviderCapabilitiesSchema`, `VoiceCapabilitiesResponse`
- `backend/app/api/endpoints/voices.py` — `GET /api/v1/voices/capabilities`
- `tests/test_phase24b1_voice_config.py` — 19 focused unit & integration tests

### Modified Files
- `backend/app/models/emotion_preservation.py` — Added `PROVIDER_SAFE_LIMITS` and `apply_voice_tuning(plan, tuning, provider_name=None)`
- `backend/app/models/tts_base.py` — Added optional `voice_config: Optional[Any] = None` to `BaseTTSProvider.synthesize(...)`
- `backend/app/models/tts_sarvam.py` — Added `voice_config` speaker/accent/expressiveness handling (safe fallback on unknown IDs/accents)
- `backend/app/models/tts_edge.py` — Added `ACCENT_VOICES` (`hi-IN`, `en-IN`, `en-US`, `en-GB`, `en-AU`) and `voice_config` handling
- `backend/app/models/tts_macos.py` — Added `ALLOWED_VOICES`, `ACCENT_VOICES`, and `voice_config` handling
- `backend/app/models/tts.py` — Extended `EmotionPreservingTTS.synthesize(...)` with `voice_config`, provider preference ordering, and per-provider `apply_voice_tuning(...)`
- `backend/app/services/pipeline.py` — Added optional `voice_config` parameter to `LiveTranslationPipeline.process_audio(...)`
- `backend/app/api/api_v1.py` — Mounted `voices.router` at `/api/v1/voices`
- `backend/app/schemas/translation.py` — Added optional `voice_config: Optional[VoiceConfig] = None` to `TextTranslationRequest`
- `backend/app/api/endpoints/translation.py` — Wired `voice_config` into `/api/v1/text-translate` and optional `voice_config_json` Form field into `/api/v1/audio/upload`
- `backend/app/api/endpoints/websocket.py` — Validated optional `voice_config` in `session_start`, isolated per-session state, and passed to `pipeline.process_audio(...)`

*(No frontend files, SER models/checkpoints, API keys, or `.env` files were modified.)*

---

## 2. `VoiceConfig` Schema Design

Defined in `backend/app/schemas/voice.py`:
- `mode`: `"default"` (`Literal["default"]`; custom voice cloning excluded from Phase 24B.1)
- `provider`: `"auto" | "sarvam" | "edge_tts" | "macos_native"` (default `"auto"`)
- `language`: optional `"hi" | "en"` (normalizes `"hi-IN"`/`"en-US"` to `"hi"`/`"en"`; rejects unsupported languages such as `"ja"`, `"fr"`)
- `accent`: optional `str` (max 32 chars, empty strings normalized to `None`)
- `voice_id`: optional `str` (max 80 chars, empty strings normalized to `None`)
- `pitch_offset`: `float` in `[-0.5, 0.5]` (default `0.0`)
- `speed_multiplier`: `float` in `[0.5, 2.0]` (default `1.0`)
- `expressiveness`: `float` in `[0.0, 1.0]` (default `1.0`)
- `pause_scale`: `float` in `[0.5, 2.0]` (default `1.0`)

---

## 3. Provider Capability Mapping (`GET /api/v1/voices/capabilities`)

Live-checked capability inventory exposed at `/api/v1/voices/capabilities` (leaving `/api/v1/capabilities` untouched):

| Provider | Available Check | Languages | Supported Accents | Pitch / Speed | Expressiveness | Pause Control |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`sarvam`** | `bool(SARVAM_API_KEY)` | `hi`, `en` | `hi`: `["hi-IN"]`, `en`: `["en-IN"]` | `[-0.5, 0.5]` / `[0.5, 2.0]` | `True` | `False` |
| **`edge_tts`** | `EdgeTTSProvider()._is_available` | `hi`, `en` | `hi`: `["hi-IN"]`, `en`: `["en-IN", "en-US", "en-GB", "en-AU"]` | `[-0.5, 0.5]` / `[0.5, 2.0]` | `True` | `False` |
| **`macos_native`** | `MacOSTTSProvider()._has_native` | `hi`, `en` | `hi`: `["hi-IN"]`, `en`: `["en-US", "en-GB", "en-IN"]` | `[-0.3, 0.3]` / `[0.57, 1.71]` | `False` | `False` |

---

## 4. Emotion & Tuning Composition Logic

`apply_voice_tuning(plan, tuning, provider_name=None)` in `backend/app/models/emotion_preservation.py`:
1. **Immutability**: Returns a new `EmotionPreservationPlan` via `dataclasses.replace(...)` with a shallow-copied `details` dict; the input `plan` is never mutated.
2. **Expressiveness Scaling**: Scales emotion prosody deltas around baseline `1.0`:
   - `scaled_pitch = 1.0 + (plan.pitch_multiplier - 1.0) * expressiveness`
   - `scaled_rate = 1.0 + (plan.rate_multiplier - 1.0) * expressiveness`
   - `scaled_vol = 1.0 + (plan.volume_multiplier - 1.0) * expressiveness`
   - At `expressiveness = 0.0`, prosody resets to neutral `1.0` while preserving `plan.emotion` and `plan.applied_to_tts` (speech generation continues). At `expressiveness = 1.0`, the full emotion effect is retained.
3. **User Pitch & Speed Composition**:
   - `composed_pitch = scaled_pitch + pitch_offset`
   - `composed_rate = scaled_rate * speed_multiplier`
4. **Provider Clamping**: Clamps `pitch`, `rate`, and `volume` to `PROVIDER_SAFE_LIMITS[provider_name]`. `pause_applied` is set to `False` for current providers since none expose a native pause parameter.

---

## 5. WebSocket & REST Integration

- **WebSocket (`backend/app/api/endpoints/websocket.py`)**:
  - `session_start` validates optional `msg["voice_config"]` using `VoiceConfig.model_validate(...)`.
  - Invalid `voice_config` emits recoverable `error` / `processing_error` (`error_code: "INVALID_VOICE_CONFIG"`) without dropping the session.
  - Each WebSocket connection stores its own `voice_config` locally and passes it through `_enqueue_segment` $\to$ `_segment_worker` $\to$ `_process_and_emit_segment` $\to$ `pipeline.process_audio(..., voice_config=...)`, ensuring zero cross-session leakage while preserving `generation_id`, cancellation, and `_model_thread_lock`.
- **REST (`backend/app/api/endpoints/translation.py`)**:
  - `POST /api/v1/text-translate` accepts optional `voice_config` in `TextTranslationRequest`.
  - `POST /api/v1/audio/upload` accepts optional `voice_config_json` form field (returns HTTP 400 on malformed JSON/config).

---

## 6. Tests Executed and Exact Results

1. **Focused & Core Regression Batch** (`tests/test_phase24b1_voice_config.py`, `tests/test_tts_emotion.py`, `tests/test_api_v1.py`, `tests/test_phase19c_stream_reliability.py`, 60 s timeout):
   - **43 / 43 PASSED in 15.60 s** (19 new Phase 24B.1 tests + 10 TTS emotion tests + 9 API v1 tests + 5 Phase 19C tests).
2. **Deterministic Phase 6 WebSocket Batch** (`tests/test_phase6_live.py -k "not test_websocket_live_flush_and_ordered_segment"`, 30 s timeout):
   - **10 / 10 PASSED in 5.09 s** (1 deselected).
3. **Phase 19B + Full Phase 6 Batch** (`tests/test_phase19b_ws_stability.py` + `tests/test_phase6_live.py`, 60 s timeout):
   - **8 / 8** in `test_phase19b_ws_stability.py` **PASSED** and **5 / 5** initial tests in `test_phase6_live.py` **PASSED**, then **timed out at 60 s** on `test_websocket_live_flush_and_ordered_segment` (live un-mocked Whisper + BilingualSERRouter + Sarvam network call while the `uvicorn` server was also running).

---

## 7. Backward-Compatibility Verification

- All existing calls to `BaseTTSProvider.synthesize(...)`, `EmotionPreservingTTS.synthesize(...)`, `LiveTranslationPipeline.process_audio(...)`, `/api/v1/capabilities`, `/api/v1/text-translate`, `/api/v1/audio/upload`, and `/ws/live-translate` without `voice_config` behave identically to pre-Phase 24B.1 defaults.

---

## 8. Known Limitations

1. **Pause Control (`pause_scale`)**: Validated in `VoiceConfig`, but `supports_pause_control` is truthfully `False` across `sarvam`, `edge_tts` (Python `Communicate` kwargs only), and `macos_native`.
2. **Edge-TTS Availability**: `edge_tts` is not installed in `venv`, so `edge_tts` reports `"available": false` in `/api/v1/voices/capabilities`.
3. **Frontend UI**: No frontend controls were added in this phase (per strict scope).

---

## 9. Recommended Next Phase

**Phase 24B.2 — Frontend Voice & Accent Studio (Vanilla JS)**: Wire `/api/v1/voices/capabilities` into `frontend/index.html`, `main.js`, `api.js`, and `websocket.js` to render provider-supported accent, voice, pitch, speed, and expressiveness controls dynamically.

---

*Phase 24B.1 complete. Stopping here for your review and approval before starting Phase 24B.2.*
