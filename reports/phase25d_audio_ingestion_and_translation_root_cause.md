# Phase 25D: Zero-Audio Detection, ASR Pipeline Failure & Sarvam 402 Root-Cause Report

## 1. Confirmed Root Cause of Zero-RMS Audio
Two defects combined to produce `duration_s=0.25 rms=0.0` segments and trigger unnecessary SER model initialization:
1. **`StreamingVADChunker.force_flush()` pre-roll fallback (`backend/app/services/streaming_session.py`)**:
   - `PRE_ROLL_SAMPLES = 4000` (`4000 / 16000 Hz = 0.25 s`).
   - When `flush` or `utterance_end` arrived while `in_speech == False` (no speech detected, or mic sending silent frames), `force_flush()` fell back to `self._pre_roll_chunks` (`>= 1600` samples) and returned 4,000 samples (`0.25 s`) of `rms=0.0` silence.
   - `websocket.py` (`_enqueue_segment`) enqueued that `0.25 s, rms=0.0` buffer without checking RMS or peak amplitude.
2. **Eager SER initialization inside silence/empty-ASR early returns (`backend/app/services/pipeline.py`)**:
   - Inside `process_audio()`'s silence-gate early return (`if not has_speech or len(proc_audio) < 1600:`), `ser_model_provider=getattr(self.ser, "_provider_name", "iemocap")` accessed the lazy `@property self.ser`, triggering `model_lifecycle.get_ser()` and loading both `ser_iemocap` and `ser_hindi` onto MPS on `rms=0.0` silence.
   - Similarly, on the empty-ASR early return, `ser_res.details.get("model_provider", getattr(self.ser, "_provider_name", "iemocap"))` eagerly evaluated `self.ser` even when `ser_status == "skipped"`.

## 2. Browser Microphone Capture Findings
- Inspected `frontend/js/audio.js`, `frontend/js/vad_controller.js`, `frontend/js/turn_manager.js`, `frontend/js/conversation_state.js`, and `frontend/js/main.js`.
- `AudioCaptureManager.start()` requests mono `getUserMedia` (`channelCount: 1`), resumes `AudioContext` if suspended, resamples from native rate to `16000 Hz` via `_resampleTo16k()`, quantizes Float32 (`-1.0..1.0`) into little-endian `Int16Array`, and sets `this.isRecording = true` after graph setup so pre-init frames are skipped.
- Note: If the browser microphone input device itself is muted at OS/hardware level or permission-blocked/delivering zeros, `AudioCaptureManager` sends `0`-valued `Int16Array` chunks; previously, `force_flush()` turned those into `0.25 s rms=0.0` segments.

## 3. PCM Encoding and Decoding Findings
- **Frontend (`frontend/js/audio.js`)**: Quantizes `Float32` to `Int16Array` (`s < 0 ? s * 0x8000 : s * 0x7FFF`, little-endian).
- **Backend (`backend/app/api/endpoints/websocket.py`)**: Decodes binary WebSocket frames with `np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32) / 32768.0`.
- **Round-trip verification (`test_float32_pcm16_roundtrip_preserves_rms_peak_and_duration`)**: 0.5 s `440 Hz` sine (`16000 Hz`, `16000` bytes) round-trips with `< 1e-3` RMS and peak error. Encoding/decoding is not corrupting non-zero audio.

## 4. VAD and Segmentation Findings
- `StreamingVADChunker` in `backend/app/services/streaming_session.py` (`silence_threshold_rms=0.008`, `onset_ms=30.0`, `min_speech_samples=4800`, `pre_roll_samples=4000`) accurately gates silence during `feed_chunk()`.
- Defect was in `force_flush()`, which now rejects pure-silence pre-roll (`rms < max(1e-4, silence_threshold_rms * 0.5)` or `peak < 0.002`) while preserving legitimate quiet speech.

## 5. WebSocket Queue and Worker Findings
- `websocket.py` uses a bounded `asyncio.Queue(maxsize=MAX_SEGMENT_QUEUE_SIZE)` consumed by `_segment_worker()` under `inference_lock` and `_model_thread_lock`, with `generation_id` cancellation filtering.
- Added silence/zero-RMS validation in `_enqueue_segment()` (`seg_samples < 1600` or `seg_rms < 0.002` or `seg_peak < 0.005` -> `segment_rejected_silence`) and `[PipelineTrace]` stage logs (`segment_received/segment_decoded`, `segment_validated`, `segment_enqueued`, `segment_worker_started`, `asr_started`, `asr_completed/ser_completed/nmt_completed/tts_completed/audio_sent`).

## 6. ASR Independent Test Results
- Tested `model_lifecycle.get_asr().transcribe(...)` directly on `reports/audio_samples/en_speech_translated_hi.wav` (`sr=16000`, `samples=16975`, `dur=1.06s`, `rms=0.18010`).
- **Result**: Completed cleanly; produced `'Vodha Nivaad.'` (`lang=hi`).

## 7. SER Independent Test Results
- Tested `model_lifecycle.get_ser().predict_emotion(...)` directly on `tests/test_audio/test_speech.wav` (`sr=16000`, `samples=8000`, `dur=0.50s`, `rms=0.28284`).
- **Result**: Both `ser_iemocap` and `ser_hindi` initialized on `mps` in `4.59s`; returned `SER_EN: happy` (`bilingual-ser-router-v1 -> iemocap-wav2vec2-xlsr-4class`).

## 8. Sarvam NMT HTTP 402 Findings
- The diagnostic log (`source=environment`, `status=402`, `category=permission_or_subscription_issue`) indicates:
  1. An exported `SARVAM_API_KEY` environment variable in the shell/process is taking precedence over `.env` (`source=environment`).
  2. Sarvam's API gateway **accepted** the key (not `401`/`403`), but returned **HTTP 402** (insufficient credits / inactive billing or subscription).
- Updated `backend/app/services/sarvam_translation.py` with `SarvamBillingError` for HTTP `402` (both `httpx` and `urllib` paths), ensuring fail-fast non-retryable handling distinct from `SarvamAuthError` (`401`/`403`).
- Outbound DNS (`api.sarvam.ai`) is blocked in this command sandbox, so live Sarvam NMT/TTS HTTP calls were verified via mocked responses in tests (`test_sarvam_nmt_http_402_raises_billing_error_without_retry`).

## 9. TTS Provider Test Results
- Tested `MacOSTTSProvider().synthesize("Namaskar, how are you?", "en", plan)` directly.
- **Result**: Returned `54058 bytes`, `16000 Hz`, `27007 frames` valid PCM16 WAV.

## 10. REST versus WebSocket Comparison
- Verified `tests/test_audio/test_speech.wav` through both `POST /api/v1/audio/upload` and `WS /ws/live-translate` (`test_rest_and_websocket_process_same_wav_fixture`) with mocked ASR/SER/NMT/TTS: both paths decoded `16000 Hz` audio and produced identical `source_transcript` and `translated_text`.

## 11. Files Modified
- `backend/app/services/streaming_session.py` — `force_flush()` rejects silent pre-roll.
- `backend/app/services/pipeline.py` — removed eager `self.ser` property access on silence-gate and skipped-SER returns.
- `backend/app/api/endpoints/websocket.py` — added silence rejection in `_enqueue_segment()` and `[PipelineTrace]` stage logs.
- `backend/app/services/sarvam_translation.py` — added non-retryable `SarvamBillingError` for HTTP `402`.
- `tests/test_phase25d_audio_ingestion_and_402.py` — new Phase 25D test suite (6 tests).

## 12. Exact Automated Test Results
Command:
```bash
venv/bin/pytest -q tests/test_phase25d_audio_ingestion_and_402.py tests/test_phase25c_sarvam_auth_and_tts.py tests/test_phase19b_ws_stability.py tests/test_phase19c_stream_reliability.py tests/test_phase24b1_voice_config.py tests/test_phase24b1_1_isolation_and_tuning.py tests/test_phase24b2_frontend_voice_studio.py tests/test_automatic_voice_turn_detection.py
```
- **Result**: **`64 passed, 1 warning in 7.43s`** (0 failed, 0 skipped).

## 13. Manual Browser Validation Status
- **Not run in live browser** during this session; automated WebSocket/REST/PCM round-trip and isolated ASR/SER/TTS checks passed in the backend test harness.

## 14. Remaining Blockers
1. **Sarvam Billing / Credits (`HTTP 402`, `source=environment`)**: Check whether your shell exports an old `SARVAM_API_KEY` (`printenv SARVAM_API_KEY`) overriding `.env`, and verify credits/subscription on the Sarvam dashboard. Under `provider="auto"`, TTS falls back to `MacOSTTSProvider`, while Sarvam NMT requires an active funded Sarvam key.
2. **Live Browser Mic Input Verification**: Confirm in macOS System Settings -> Privacy & Security -> Microphone and Chrome's site mic selector that the active input device is unmuted and delivering non-zero audio.
