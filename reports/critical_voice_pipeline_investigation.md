# Critical Voice Pipeline Investigation: ASR Repetition, Microphone Capture & Audio Playback

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** 2026-12-07

---

## 1. Root Cause of Inaccurate Microphone Capture
- **`autoGainControl: true` amplifying background noise (`frontend/js/audio.js`)**: When the user paused or spoke softly, browser AGC boosted ambient room/fan noise above the backend VAD RMS threshold (`0.007`), causing silence to be treated as continuous speech.
- **Unfiltered linear interpolation downsampling (`frontend/js/audio.js`)**: `_resampleTo16k` used point-wise linear interpolation when downsampling `48 kHz` (macOS default) to `16 kHz` without anti-aliasing, folding high-frequency noise into speech bands.
- **Suspended `AudioContext` guard missing**: If the browser initialized `AudioContext` in a `suspended` state, `audioContext.resume()` was not awaited before connecting nodes.

## 2. Root Cause of Repeated Transcript (`"You can also check out this app on your Facebook page"`)
- **Whisper-tiny noise/outro hallucination (`backend/app/models/asr.py`)**: Background noise boosted by AGC entered `WhisperASRModel.transcribe()`. Whisper-tiny hallucinated `"You can also check out this app on your Facebook page"`, which was not in `STANDALONE_HALLUCINATIONS` or `HALLUCINATION_PHRASES`. Moreover, `condition_on_previous_text=False`, `no_speech_threshold=0.6`, and `compression_ratio_threshold=2.4` were not set, and degenerate 3+ word n-gram loops were not detected.
- **Partial ASR & punctuation-jitter bypass (`backend/app/services/streaming_session.py`, `backend/app/api/endpoints/websocket.py`)**:
  - `_run_partial_asr` ran without checking minimum buffer RMS energy (`>= 0.01`).
  - `TranscriptStabilizer.filter_final()` only compared raw strings without normalizing punctuation, allowing repeated hallucinations like `"Hello."` vs `"Hello"` across consecutive segments.
  - `_enqueue_segment` did not deduplicate `(generation_id, segment_id)` keys.

## 3. Root Cause of Missing Translation Output & Missing Audio Playback
- **Dead-code `generation_id` sync (`frontend/js/main.js`)**: `wsClient.onMessageCallback` matched `'recording_started' || 'session_acknowledged'` at the top of its `if/else if` chain without calling `playbackQueue.setSession(...)`, making the later `else if` branch unreachable. `playbackQueue.generationId` stayed `0` while the backend emitted `generation_id: 1`, so `ProgressivePlaybackQueue` dropped every `audio_ready` and `translation_chunk` audio payload.
- **Sequence reset on `Stop` flush (`frontend/js/main.js`, `frontend/js/playback_queue.js`)**: `btnStopLive` reset `expectedNextSegmentId = 1` before the backend's `stop` flush arrived, stashing `segment_id >= 2` indefinitely.
- **Autoplay & TTS failure visibility (`frontend/js/playback_queue.js`, `frontend/js/results.js`, `frontend/index.html`)**: Browser autoplay rejections and TTS failures were previously silent; `#btnManualPlayAudio` and explicit TTS error reporting now surface them.

---

## 4. Files Modified
- `frontend/js/audio.js` — Disabled AGC (`autoGainControl: false`), added `AudioContext.resume()` check, and upgraded `_resampleTo16k` to an anti-aliased box-averaging downsampler for `originRate > 16000`.
- `backend/app/models/asr.py` — Added `HALLUCINATION_PHRASES`, expanded `STANDALONE_HALLUCINATIONS`, added `_is_repetitive_hallucination()` (preserving legitimate 2-word emphasis), and configured `condition_on_previous_text=False`, `no_speech_threshold=0.6`, `compression_ratio_threshold=2.4`.
- `backend/app/services/streaming_session.py` — Updated `TranscriptStabilizer.filter_final()` to normalize punctuation when suppressing consecutive duplicate finals.
- `backend/app/api/endpoints/websocket.py` — Added `(generation_id, segment_id)` deduplication, `_run_partial_asr` RMS gate (`>= 0.01`), `generation_id` on auto-init `session_acknowledged`, and `[PipelineTrace]` structured logs.
- `frontend/js/main.js`, `frontend/js/playback_queue.js`, `frontend/js/results.js`, `frontend/index.html` — Fixed `playbackQueue.setSession(...)` dead branch, added `preserveSequence` on Stop, added `#btnManualPlayAudio` autoplay fallback, and surfaced TTS errors.
- `tests/test_critical_voice_pipeline_fix.py` & `tests/test_audio_playback_fix.py` — Added focused unit/integration tests.

---

## 5. Diagnostic Logs & Sample Trace
Structured `[PipelineTrace]` logs added in `backend/app/api/endpoints/websocket.py` (no API keys or raw audio logged):
```text
[PipelineTrace] Enqueue segment: session=trace_sess_01 gen=1 seg=1 duration_s=0.6 rms=0.25891
[PipelineTrace] Segment complete: session=trace_sess_01 gen=1 seg=1 src_lang=hi tgt_lang=en emotion=neutral asr_ms=5.0 nmt_ms=5.0 tts_ms=5.0 audio_b64_len=12
```

---

## 6. Automated Test Results
- `node --check frontend/js/audio.js frontend/js/playback_queue.js frontend/js/results.js frontend/js/main.js` — passed.
- `venv/bin/pytest -q tests/test_critical_voice_pipeline_fix.py tests/test_audio_playback_fix.py tests/test_frontend.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py tests/test_phase24b1_voice_config.py tests/test_phase24b2_frontend_voice_studio.py` — **49 passed in 9.89s**.

---

## 7. Real Browser Test Plan & Remaining Limitations
Manual browser validation (Tests A–G) is required because Chrome DevTools remote debugging (`DevToolsActivePort`) is not enabled in this environment:
- **Test A–G**: Speak short Hindi/English sentences, 30s continuous speech, 5s pause between utterances, 10s silence, natural repetition (`"very very good"`), and both `hi -> en` / `en -> hi` directions at `http://127.0.0.1:8000` (after `Cmd + Shift + R`).
- **Remaining Limitations**: Sarvam TTS currently returns `402 insufficient_quota_error` and `edge_tts` is not installed, so runtime TTS falls back to `MacOSTTSProvider` (`Samantha` / `Lekha` `16 kHz` WAV).
