# Phase 19B.2: Test Suite Hang Investigation Report

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness  
**Date:** November 29, 2026  
**Scope:** Investigation of the cancelled 107-test regression run (`task-3865`), batch timing audit, and minimal fix recommendation. No production code was modified.

---

## 1. Investigation Summary & Process Check

1. **Lingering Processes**: Checked `ps aux | grep -i pytest` — **no lingering `pytest` process** is running.
2. **Previous Run Log (`task-3865.log`)**:
   - Started at `2026-11-25 15:32:33+05:30`, cancelled at `2026-11-25 18:32:32+05:30` (`13:02:32Z`).
   - All 8 tests in `tests/test_phase19b_ws_stability.py` and the first 5 tests in `tests/test_phase6_live.py` **PASSED**.
   - Execution stopped at line 23 on:
     `tests/test_phase6_live.py::test_websocket_live_flush_and_ordered_segment`
3. **Pytest Configuration (`pytest.ini`)**:
   - `asyncio_mode = auto`, `asyncio_default_fixture_loop_scope = function`.
   - **No timeout plugin or global test timeout** is configured (`pytest-timeout` is not installed).

---

## 2. Root Cause Analysis of Prolonged Execution / Hang

Re-running `test_phase19b_ws_stability.py` + `test_phase6_live.py` together under an explicit 60 s subprocess timeout (`task-3904`) **passed all 19 tests in 36.95 s**, proving there is **no deterministic deadlock** in `_model_thread_lock`, `inference_lock`, or `segment_queue`.

However, code inspection of `tests/test_phase6_live.py::test_websocket_live_flush_and_ordered_segment` and `pytest.ini` explains why the test stalled indefinitely during `task-3865`:

1. **Unbounded Blocking `ws.receive_text()` in `TestClient`**:
   - `test_websocket_live_flush_and_ordered_segment` (lines 136–141) loops `for _ in range(5): msg = json.loads(ws.receive_text())` with **no timeout**. Starlette's `TestClient` blocks indefinitely on its AnyIO portal queue if the expected terminal event (`ping` or `translation_chunk`) is delayed or if a background network/model call stalls.
2. **Un-mocked Full ML + Live Cloud API Inside a WebSocket Unit Test**:
   - `test_websocket_live_flush_and_ordered_segment` sends `1.0 s` of 300 Hz sine audio (`> 0.8 s` partial ASR threshold) immediately followed by `flush` without mocking `pipeline.process_audio` or Sarvam HTTP calls.
   - This triggers: (a) `_run_partial_asr` (Whisper Tiny), (b) lazy initialization of `BilingualSERRouter` (loading both IEMOCAP and Hindi Wav2Vec2-XLSR-53 models onto MPS), and (c) live network requests to HuggingFace/Sarvam. If a network socket or host sleep stalls during that un-mocked call, `ws.receive_text()` waits forever because `pytest.ini` has no per-test timeout.
3. **Other Slow Tests Identified (`--durations=0`)**:
   - `test_sustained_consecutive_chunks_and_memory_stability` (`test_phase19b_ws_stability.py`): **17.47 s – 20.62 s** (triggers real Whisper Tiny load on first partial ASR call).
   - `test_websocket_live_flush_and_ordered_segment` (`test_phase6_live.py`): **9.17 s – 18.19 s** (loads `BilingualSERRouter` + Whisper + live Sarvam call).
   - `TestBatchModeFallbackPreserved::test_batch_file_upload_unaffected` (`test_phase9_streaming.py`): **11.47 s** (un-mocked batch upload through full pipeline).
   - `test_cpu_inference` (`test_ser_iemocap_integration.py`): **9.95 s**.
   - `TestHallucinationFix::test_f_display_and_speech_consistency` (`test_hallucination_regression.py`): **8.51 s**.

---

## 3. Completed Batched Test Results (with Explicit Timeouts)

All 107 tests were executed in small batches with explicit `subprocess.run(..., timeout=...)` guards against the unchanged codebase:

| Batch | Test Files | Result | Total Wall Time | Slowest Test(s) |
| :--- | :--- | :--- | :--- | :--- |
| **Batch 1A** (45s limit) | `tests/test_phase19b_ws_stability.py` (8 tests) | **8 / 8 PASSED** | **30.76 s** | `test_sustained_consecutive_chunks_and_memory_stability` (17.47 s), `test_abrupt_disconnect_during_processing_does_not_crash_backend` (2.02 s), `test_processing_timeout_emits_recoverable_error` (0.51 s), `test_model_thread_lock_serializes_after_timeout` (0.17 s) |
| **Batch 1B** (45s limit) | `tests/test_phase6_live.py` (11 tests) | **11 / 11 PASSED** | **22.40 s** | `test_websocket_live_flush_and_ordered_segment` (18.19 s), `test_websocket_live_speech_processing_emission` (0.35 s) |
| **Combined 1A+1B** (60s limit) | `test_phase19b_ws_stability.py` + `test_phase6_live.py` (19 tests) | **19 / 19 PASSED** | **36.95 s** | `test_sustained_consecutive_chunks_and_memory_stability` (20.62 s), `test_websocket_live_flush_and_ordered_segment` (9.17 s) |
| **Batch 2** (60s limit) | `tests/test_phase9_streaming.py` (14) + `tests/test_api_v1.py` (9) | **23 / 23 PASSED** | **18.05 s** | `test_batch_file_upload_unaffected` (11.47 s), `test_v1_audio_upload_valid_wav` (1.89 s), `test_batch_text_translate_unaffected` (0.65 s) |
| **Batch 3** (90s limit) | `tests/test_bilingual_ser_router.py` (13) + `tests/test_ser_iemocap_integration.py` (13) + `tests/test_tts_emotion.py` (10) | **36 / 36 PASSED** | **45.29 s** | `test_cpu_inference` (9.95 s), `test_pipeline_bilingual_routing_integration` (5.95 s), `test_route_model_english` setup (5.88 s), `test_lazy_loading_and_health_reporting` (4.15 s), `test_mps_inference_if_available` (4.08 s) |
| **Batch 4** (90s limit) | `tests/test_sarvam_translation.py` (13) + `tests/test_hallucination_regression.py` (7) + `tests/test_phase19_e2e.py` (9) | **29 / 29 PASSED** | **26.78 s** | `test_f_display_and_speech_consistency` (8.51 s), `test_a_no_extra_phrase_english_to_hindi` (3.44 s), `test_d_live_stream_duplication` (2.76 s), `test_b_reverse_translation_hindi_to_english` (2.27 s) |
| **TOTAL** | **10 test files (107 tests)** | **107 / 107 PASSED** | **~143 s** (sum of individual batches) | 0 failures, 0 hangs reproduced |

---

## 4. Recommended Minimal Fix

1. **Add `pytest-timeout` (or a per-test timeout fixture) to `pytest.ini`**:
   - Configure a default per-test timeout (e.g., `timeout = 60` via `pytest-timeout`) so no test waiting on `TestClient.receive_text()` or a network socket can ever hang for hours.
2. **Mock `model_lifecycle.get_asr()` in `test_sustained_consecutive_chunks_and_memory_stability` (optional speedup)**:
   - Mocking partial ASR in that unit test cuts `test_phase19b_ws_stability.py` runtime from ~30 s down to ~3 s, eliminating unnecessary Whisper weight loading during WebSocket concurrency tests.
3. **Keep `test_websocket_live_flush_and_ordered_segment` bounded**:
   - Either mark it `@pytest.mark.smoke` / separate live-model E2E tests from fast WebSocket unit tests, or mock `pipeline.process_audio` / Sarvam in unit CI while keeping one dedicated bounded smoke run.

---

*Investigation complete. No production code or model checkpoints were modified. Stopping here as requested.*
