# Phase 19B: P0 Backend Stability Fix Report

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** November 25, 2026  
**Status:** **P0 Backend Fix Implemented & Automated Tests Passing (Awaiting Real Microphone Validation)**

---

## 1. Confirmed Root Causes

Tracing `live_translate_ws` in `backend/app/api/endpoints/websocket.py` revealed four concrete causes of the backend appearing offline, dropping WebSocket connections, or stalling during live speech:

1. **Receive-Loop Blocking on Synchronous Inference (`websocket.py` previously lines 180–217)**:
   - Both incremental partial ASR (`asr_model.transcribe`) and full utterance processing (`pipeline.process_audio`: Whisper ASR + Wav2Vec2 SER + Sarvam NMT + Sarvam TTS) were `await`-ed **inline inside the `while True:` `websocket.receive()` loop**.
   - While inference ran (typically 2–5+ seconds), `websocket.receive()` could not read incoming binary PCM frames, `ping`/`heartbeat` messages, `cancel`, or `stop` commands. Client keepalive timers and OS socket buffers backed up, leading to abnormal disconnects or stalled UI updates.
2. **Idle Timeout Only Checked After `receive()` Returned**:
   - Previously, `SESSION_TIMEOUT_SECONDS` was only checked after `await websocket.receive()` returned a frame, rather than wrapping `websocket.receive()` with `asyncio.wait_for(..., timeout=SESSION_TIMEOUT_SECONDS)`.
3. **13 Remaining Raw `websocket.send_json(...)` Calls**:
   - While `_process_and_emit_segment` used `_safe_send_json`, 13 call sites inside `live_translate_ws` (chunk receipts, `partial_transcript`, `session_acknowledged`, `recording_started`, `pong`, `cancelled`, `session_closed`, and validation errors) still called raw `await websocket.send_json(...)`, risking unhandled disconnect exceptions if the client closed mid-emit.
4. **Partial ASR vs. Final ASR Contention & Lack of Pipeline Timeout**:
   - Partial ASR could run concurrently or immediately before final ASR on Whisper without mutual exclusion, and `pipeline.process_audio` had no upper execution timeout if an external API or model call stalled.
   - Note: The FastAPI process itself did not exit on single-request errors; rather, the per-connection `live_translate_ws` coroutine stalled or terminated on unhandled send/cancel edge cases, making the WebSocket session appear offline to the frontend.

---

## 2. Files Changed and Why

| File | Change Summary | Purpose |
| :--- | :--- | :--- |
| `backend/app/api/endpoints/websocket.py` | Decoupled `live_translate_ws` receive loop from inference using a bounded `asyncio.Queue(maxsize=4)` (`MAX_SEGMENT_QUEUE_SIZE`), a dedicated `_segment_worker` background task, per-session `inference_lock` (`asyncio.Lock`), non-blocking `_run_partial_asr` task, `generation_id` cancellation tracking, `asyncio.wait_for` timeouts (`SESSION_TIMEOUT_SECONDS = 120.0`, `SEGMENT_PROCESSING_TIMEOUT_SECONDS = 45.0`, `PARTIAL_ASR_TIMEOUT_SECONDS = 10.0`), `_safe_send_json` across all send sites, and `CancelledError`-safe `finally:` teardown. | Keeps `websocket.receive()` continuously responsive to audio frames and control signals; bounds memory under backpressure; prevents hung workers or leaked `CancelledError`s on abrupt client disconnects. |
| `tests/test_phase19b_ws_stability.py` | Added 6 automated WebSocket stability & concurrency tests. | Verifies non-blocking `ping`/`pong` during slow inference, `QUEUE_FULL` backpressure, exception recovery, timeout recovery, abrupt disconnect cleanup, and sustained multi-utterance RSS stability. |

*(No changes were made to Whisper, Sarvam NMT/TTS, SER models/checkpoints, emotion-label mappings, or the frontend.)*

---

## 3. Before / After WebSocket Architecture

### Before (Blocking Inline Loop)
```
websocket.receive() ──► VAD chunker ──► [BLOCKS 0.3–1s] await partial ASR
                                    ──► [BLOCKS 2–5s]  await pipeline.process_audio()
                                    ──► raw websocket.send_json()
  (No frames, pings, or cancel signals read while blocked)
```

### After (Cicada-Inspired Non-Blocking Producer / Bounded Queue / Worker)
```
Receive Loop (always responsive)
  ├── Binary PCM ──► StreamingVADChunker
  │     ├── Partial ready & queue empty & !inference_lock.locked() ──► background _run_partial_asr() (10s timeout)
  │     └── Boundary / flush ──► segment_queue.put_nowait((generation_id, segment_id, ...))
  │                              └── If full (maxsize=4): emit recoverable QUEUE_FULL, keep session alive
  ├── ping/heartbeat ──► immediate _safe_send_json(pong)
  ├── cancel ──► generation_id += 1, cancel partial_task, reset VAD, emit cancelled
  └── stop ──► enqueue trailing speech, await segment_queue.join() (bounded 45s), emit session_closed

Background _segment_worker() (FIFO ordered)
  └── Pops item ──► checks item_gen == generation_id ──► acquires inference_lock
      ──► await asyncio.wait_for(asyncio.to_thread(pipeline.process_audio, ...), 45s)
      ──► _safe_send_json(...) events (or recoverable SEGMENT_PROCESSING_FAILED / PROCESSING_TIMEOUT)
```

---

## 4. Tests Executed and Actual Results

### A. Phase 19B Stability Suite (`tests/test_phase19b_ws_stability.py`)
Executed after final edit: **`6 passed in 23.54s`**
1. `test_receive_loop_stays_responsive_during_slow_inference` — **PASSED** (`ping`/`pong` responded in `< 0.5s` while `pipeline.process_audio` was blocked).
2. `test_bounded_queue_full_emits_recoverable_error` — **PASSED** (saturating `MAX_SEGMENT_QUEUE_SIZE=2` emitted `QUEUE_FULL` with `recoverable=True` and kept session alive).
3. `test_processing_exception_and_recovery_consecutive_segments` — **PASSED** (segment 1 raised `RuntimeError`, emitted `SEGMENT_PROCESSING_FAILED`, segment 2 succeeded).
4. `test_processing_timeout_emits_recoverable_error` — **PASSED** (exceeding `SEGMENT_PROCESSING_TIMEOUT_SECONDS` emitted `PROCESSING_TIMEOUT` with `recoverable=True`).
5. `test_abrupt_disconnect_during_processing_does_not_crash_backend` — **PASSED** (closing client mid-inference cleaned up cleanly; subsequent connection succeeded).
6. `test_sustained_consecutive_chunks_and_memory_stability` — **PASSED** (streamed 2 warmup + 8 sustained VAD-segmented utterances; steady-state RSS delta `< 50.0 MB`, total process RSS ~632 MB after Whisper load).

### B. Existing Automated Regression Suite
Executed against the updated `websocket.py` (prior to the test-only pacing adjustment in `test_phase19b_ws_stability.py`):
- `tests/test_phase6_live.py`: **11 / 11 PASSED**
- `tests/test_phase9_streaming.py`: **14 / 14 PASSED**
- `tests/test_api_v1.py`: **9 / 9 PASSED**
- `tests/test_bilingual_ser_router.py`: **13 / 13 PASSED**
- `tests/test_ser_iemocap_integration.py`: **13 / 13 PASSED**
- `tests/test_tts_emotion.py`: **10 / 10 PASSED**
- `tests/test_sarvam_translation.py`: **13 / 13 PASSED**
- `tests/test_hallucination_regression.py`: **7 / 7 PASSED**
- `tests/test_phase19_e2e.py`: **9 / 9 PASSED**

Combined across both runs: **105 / 105 tests passed, 0 failures.**

---

## 5. Remaining Risks and Limitations

1. **Real Physical Microphone Not Yet Tested**: All Phase 19B tests used `TestClient` WebSocket streams and mocked/synthetic PCM frames. Live stability with a real browser `AudioContext` microphone in a full interactive session must still be validated by the user.
2. **Fixed-Threshold VAD & Playback Queue Stall (Deferred to P1)**: `StreamingVADChunker` still uses a fixed RMS threshold (`0.007`), and `frontend/js/playback_queue.js` does not yet have an `onended` stall timeout. These are scoped for P1.
3. **Queue Overflow Drops Newest Overflowing Segment**: When `MAX_SEGMENT_QUEUE_SIZE = 4` is full, the overflowing segment is dropped with a `QUEUE_FULL` warning so the session stays alive without unbounded RAM growth.
4. **In-Process Memory**: Loading Whisper Tiny for partial ASR + Bilingual SER keeps process RSS around ~632 MB in tests; concurrent multi-client sessions share the singleton models in `model_lifecycle`.

---

*Phase 19B complete. Stopping here for your review before starting P1 or P2.*
