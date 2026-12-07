# Phase 25A: Live Pipeline Debug & Root-Cause Report

**Workspace:** `/Users/hardikmishra/Data science projects/live translation system`  
**Date:** 2026-12-07

---

## 1. Live Server Startup & End-to-End Trace Evidence

Started `uvicorn` on `127.0.0.1:8010` (`127.0.0.1:8000` was already bound by an existing server process) and streamed a real Hindi speech fixture (`"नमस्ते, आप कैसे हैं?"`, `1.84s` @ `16 kHz` + `1.0s` silence) over `/ws/live-translate`.

### Captured Backend Failure #1 (Whisper `generate_kwargs` Crash)
```text
2026-12-07 21:56:43 [ERROR] [voiceaffect]: Whisper transcription failure: The following `model_kwargs` are not used by the model: ['condition_on_previous_text'] (note: typos in the generate arguments will also show up in this list)
```
After removing `condition_on_previous_text`, the next live run exposed:
```text
2026-12-07 21:59:05 [ERROR] [voiceaffect]: Whisper transcription failure: local variable 'logprobs' referenced before assignment
```
**Root Cause:** Passing `condition_on_previous_text`, `no_speech_threshold`, and `compression_ratio_threshold` inside `generate_kwargs` to HuggingFace `transformers` `WhisperForConditionalGeneration` raised `ValueError` and `UnboundLocalError` on every live ASR call, causing `ASRResult(text="")` ("speech not detected / nothing gets translated").

### Captured Backend Failure #2 (Cold SER Load on Empty ASR)
```text
2026-12-07 21:57:21 [INFO] [voiceaffect]: [Bilingual SER Router] Both models ready in 37.11s on mps.
```
**Root Cause:** `LiveTranslationPipeline.process_audio()` ran `_run_ser_safe()` even when `asr_res.text.strip()` was empty, causing a `37.11s` cold model load on `mps` before returning early.

### Captured Live External Dependency Error (Sarvam Quota Exhausted)
```text
[7.01s] RECV final_transcript: {'type': 'final_transcript', 'session_id': 'real_hi_8010_v2', 'segment_id': 1, 'source_transcript': 'Namaste, how are you?', 'source_lang': 'hi', 'confidence': None, 'is_final': True}
[7.01s] RECV emotion_updated: {'detected_emotion': 'happy', 'ser_latency_ms': 201.14, ...}
[7.01s] RECV translation_completed: {'translated_text': '', 'latency_ms': 1862.45}
'translation_error': 'Sarvam translation failed after 3 attempts: Sarvam API returned HTTP 402: {"error":{"message":"No credits available.","code":"insufficient_quota_error"}}'
```
- Also observed in `tests/test_api.py::test_api_text_translation` (`assert False is True`) and `SarvamTTSProvider` (`402 insufficient_quota_error`, which automatically falls back to `MacOSTTSProvider`).

---

## 2. Fixes Implemented in Part 1

1. **`backend/app/models/asr.py`**: Removed unsupported `generate_kwargs` (`condition_on_previous_text`, `no_speech_threshold`, `compression_ratio_threshold`), passing `{"task": "transcribe", "language": detected_lang}` cleanly. Verified live Whisper ASR on `8010` succeeded in **`251.51 ms`**.
2. **`backend/app/services/pipeline.py`**: Skipped `_run_ser_safe()` when `asr_res.text.strip()` is empty so failed/silent ASR does not trigger a `37s` cold SER load.
3. **`backend/app/services/sarvam_translation.py`**: Added fail-fast handling for non-retryable HTTP `401` / `402` / `403` / `insufficient_quota_error` responses instead of wasting `1.5s` on retries.
4. **`tests/test_phase25a_live_pipeline_debug.py`**: Added deterministic regression tests for both Whisper `generate_kwargs` and empty-ASR SER skip.

---

## 3. Baseline Pytest Failures Observed
- `tests/test_api.py::test_api_text_translation`: Failed due to live Sarvam API returning `HTTP 402 insufficient_quota_error`.
- `tests/test_phase25a_live_pipeline_debug.py`: **2 passed**.
