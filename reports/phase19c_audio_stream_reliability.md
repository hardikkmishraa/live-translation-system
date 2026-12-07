# Phase 19C: Audio Stream Reliability Improvements Report

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** November 29, 2026  
**Status:** **Completed & Verified (Batched Automated Tests Passing)**

---

## 1. Pre-Edit Audit Findings

1. **`backend/app/services/streaming_session.py` (`StreamingVADChunker`)**:
   - Used `np.concatenate([self.audio_buffer, float_samples])` on every 85 ms chunk ($O(N^2)$ copies per utterance).
   - Used a fixed RMS threshold (`0.007`) with no rolling ambient noise-floor adaptation and no 10 ms onset rejection against transient microphone clicks.
2. **`frontend/js/audio.js` (`AudioCaptureManager`)**:
   - `this.recordedChunks.push(new Int16Array(pcm16))` grew unboundedly during long live sessions.
3. **`frontend/js/playback_queue.js` & `frontend/js/main.js`**:
   - `main.js` could enqueue the same `segment_id` twice (`audio_ready` and again on `translation_chunk` if `isPlaying` was false).
   - `playback_queue.js` lacked `sessionId`/`generationId` filtering, active `<audio>` interruption on `cancel`/`stop`, a playback stall watchdog timer, and a `skipSegment()` handler for dropped/errored segments.

*(Note: `backend/app/services/segmenter.py` does not exist in this repository; all segmentation lives in `backend/app/services/streaming_session.py`.)*

---

## 2. Files Changed and Improvements Implemented

| File | Changes Made |
| :--- | :--- |
| `backend/app/services/streaming_session.py` | Replaced per-chunk `np.concatenate` in `StreamingVADChunker` with `collections.deque` pre-roll (`_pre_roll_chunks`) and speech (`_speech_chunks`) buffers (concatenating once at boundary/flush). Added rolling 20th-percentile ambient noise-floor estimation (`_rms_history`, `noise_margin=3.0`), 10 ms sub-frame onset check (`onset_ms=30.0`), hysteresis hold (`hold_ratio=0.5`), `buffer_samples` property, and per-chunk `vad_ms` telemetry. |
| `backend/app/api/endpoints/websocket.py` | Switched partial-ASR buffer length check to `vad_chunker.buffer_samples` (no eager concatenation); added `generation_id` to `session_acknowledged`, `cancelled`, `audio_ready`, and `translation_chunk` payloads; added `_model_thread_lock` serialization across threads after timeouts; added mid-flight `is_cancelled` check before emitting results. |
| `frontend/js/audio.js` | Capped `this.recordedChunks` to a rolling window of 750 chunks (~64 s) to prevent unbounded browser memory growth during sustained live streaming. |
| `frontend/js/playback_queue.js` | Added `sessionId` and `generationId` gating (`setSession`, `bumpGeneration`), `seenSegments` deduplication, `currentAudio` reference for immediate `.pause()` interruption in `stopAndClear()`, `skipSegment(segmentId)` for `processing_error` recovery, and a duration-aware playback stall watchdog (`stallTimer`). |
| `frontend/js/main.js` | Wired `playbackQueue.setSession()` on `session_acknowledged`/`recording_started`, `playbackQueue.bumpGeneration()` + `stopAndClear()` on `cancelled`, `playbackQueue.skipSegment()` on `processing_error`, and passed `{ sessionId, generationId }` into `enqueueSegment()`. |
| `tests/test_phase19c_stream_reliability.py` | Added 5 targeted reliability & benchmark tests covering pre-roll preservation, adaptive noise-floor & click rejection, continuous speech max-buffer boundary, `generation_id` cancel isolation, and sustained streaming latency/RSS. |

---

## 3. Actual Measurements (Observed)

From `tests/test_phase19c_stream_reliability.py::test_sustained_streaming_ingestion_and_vad_latency_benchmark` (100 consecutive 100 ms chunks = 10 s audio across 5 utterances):
- **VAD Segmentation Latency (`vad_ms`)**: **p50 = `0.008 ms`**, **p95 = `0.021 ms`**
- **Sustained Streaming RSS Memory Delta**: **`+0.06 MB`** over 100 chunks
- **Bounded Queue Depth (`MAX_SEGMENT_QUEUE_SIZE`)**: `4` segments max (`QUEUE_FULL` recoverable error emitted if exceeded)
- **End-to-End WebSocket Flush Latency (`test_websocket_live_flush_and_ordered_segment`)**: **`6.97 s`** (including Whisper ASR, Bilingual SER, and Sarvam NMT/TTS)
- **Batch Audio Upload Latency (`test_batch_file_upload_unaffected`)**: **`6.89 s`** (with warm/loaded models)

---

## 4. Test Results (Batched with Explicit Timeouts)

1. **Batch A (`tests/test_phase19c_stream_reliability.py` + `tests/test_phase9_streaming.py` + `tests/test_frontend.py`, 45 s limit)**:
   - **23 / 23 PASSED in 11.74 s**
2. **Batch B (`tests/test_phase19b_ws_stability.py` + `tests/test_phase6_live.py`, 60 s limit)**:
   - **19 / 19 PASSED in 30.59 s**

*(42 / 42 tests executed across all modified backend, streaming, and frontend modules passed with 0 failures.)*

---

## 5. Remaining Limitations

1. **Browser `AudioCaptureManager` & `ProgressivePlaybackQueue` Runtime**: `test_frontend.py` verifies static asset serving and HTML controls, not headless browser Web Audio / `<audio>` playback execution. Real browser microphone + speaker playback remains to be tested interactively.
2. **Acoustic Echo in Speaker Mode**: Without headphones or WebRTC AEC beyond browser `echoCancellation: true`, loud speaker playback may still leak into the microphone if both run simultaneously.
3. **No `pytest-timeout` in `pytest.ini`**: Explicit timeouts were enforced via the test runner wrapper; `pytest-timeout` is not yet installed in `venv`.
