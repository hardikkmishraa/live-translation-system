"""
Phase 19B: P0 Backend WebSocket Stability & Non-Blocking Concurrency Tests
=========================================================================
Validates:
  1. Non-blocking receive loop: ping/pong remains responsive while pipeline.process_audio is slow.
  2. Bounded segment queue (MAX_SEGMENT_QUEUE_SIZE): emits recoverable QUEUE_FULL without crashing.
  3. Processing exception & timeout recovery: backend stays alive across failures.
  4. Cancellation of queued segments via generation_id.
  5. Abrupt client disconnect while background worker is mid-inference.
  6. Sustained multi-segment audio streaming & memory stability.
"""

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import psutil
import pytest
from fastapi.testclient import TestClient

from backend.app.api.endpoints import websocket as ws_module
from backend.app.main import app

client = TestClient(app)


def _pcm16_speech(duration_sec: float = 0.4, freq: float = 300.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    sine = (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return (sine * 32767.0).astype(np.int16).tobytes()


def _pcm16_silence(duration_sec: float = 0.25, sr: int = 16000) -> bytes:
    return np.zeros(int(sr * duration_sec), dtype=np.int16).tobytes()


def _fake_pipeline_result(transcript: str = "Hello world", translated: str = "नमस्ते दुनिया"):
    return SimpleNamespace(
        request_id="req-test",
        source_language="en",
        target_language="hi",
        source_transcript=transcript,
        translated_text=translated,
        asr_status="success",
        ser_status="success",
        ser_model_id="iemocap-wav2vec2-xlsr-4class",
        ser_model_provider="iemocap",
        asr_confidence=0.95,
        detected_emotion="neutral",
        emotion_confidence=0.80,
        emotion_probabilities={"neutral": 0.80, "happy": 0.20, "sad": 0.0, "angry": 0.0},
        native_emotion_scores={"neutral": 0.80},
        valence=0.5,
        arousal=0.4,
        dominance=0.5,
        gating_weight_z=0.5,
        preservation_plan={"emotion": "neutral", "pitch_multiplier": 1.0, "rate_multiplier": 1.0},
        expressive_synthesis_supported=False,
        emotional_fidelity_status="neutral_baseline",
        speaker_similarity_retained=False,
        synthesis_voice_used="aditya",
        detected_speaker_gender="male",
        gender_confidence=0.9,
        language_limitation_warning=None,
        audio_url=None,
        audio_filename=None,
        audio_base64=None,
        speech_detected=True,
        diagnostic_details={"nmt_details": {"status": "success"}},
        latency=SimpleNamespace(
            asr_ms=50.0,
            ser_ms=40.0,
            nmt_ms=100.0,
            tts_ms=80.0,
            feature_extraction_ms=10.0,
            total_pipeline_ms=280.0,
        ),
    )


def test_receive_loop_stays_responsive_during_slow_inference():
    """Heartbeat ping/pong must respond immediately even while pipeline.process_audio blocks."""
    started = threading.Event()
    release = threading.Event()

    def slow_process(*args, **kwargs):
        started.set()
        release.wait(timeout=5.0)
        return _fake_pipeline_result("Slow test phrase", "धीमा परीक्षण वाक्य")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=slow_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-nonblocking-01",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            # Enqueue a slow segment via flush
            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            assert started.wait(timeout=2.0), "Background worker did not start slow_process"

            # Ping while slow_process is still blocked — must get pong before releasing!
            t0 = time.perf_counter()
            ws.send_text(json.dumps({"action": "ping"}))
            pong = ws.receive_json()
            elapsed = time.perf_counter() - t0
            assert pong["type"] == "pong"
            assert elapsed < 0.5, f"Receive loop was blocked by inference ({elapsed:.2f}s)"

            release.set()

            # Drain emitted segment events and stop cleanly
            seen = []
            for _ in range(10):
                msg = ws.receive_json()
                seen.append(msg["type"])
                if msg["type"] == "translation_chunk":
                    break
            assert "translation_chunk" in seen

            ws.send_text(json.dumps({"action": "stop"}))
            assert ws.receive_json()["type"] == "session_closed"


def test_bounded_queue_full_emits_recoverable_error():
    """When MAX_SEGMENT_QUEUE_SIZE is saturated, backend emits recoverable QUEUE_FULL and stays alive."""
    worker_entered = threading.Event()
    release = threading.Event()
    call_count = 0

    def blocking_process(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        worker_entered.set()
        release.wait(timeout=5.0)
        return _fake_pipeline_result(f"Utterance {call_count}", f"वाक्य {call_count}")

    with patch.object(ws_module, "MAX_SEGMENT_QUEUE_SIZE", 2), \
         patch.object(ws_module.pipeline, "process_audio", side_effect=blocking_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-queue-full",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            # Segment 1: picked up immediately by worker and blocks
            ws.send_bytes(_pcm16_speech(0.3))
            ws.send_text(json.dumps({"action": "flush"}))
            assert worker_entered.wait(timeout=2.0)

            # Segments 2 & 3: fill the bounded queue (maxsize=2)
            for _ in range(2):
                ws.send_bytes(_pcm16_speech(0.3))
                ws.send_text(json.dumps({"action": "flush"}))

            # Segment 4: must trigger QUEUE_FULL without crashing
            ws.send_bytes(_pcm16_speech(0.3))
            ws.send_text(json.dumps({"action": "flush"}))

            err = ws.receive_json()
            assert err["type"] == "processing_error"
            assert err["error_code"] == "QUEUE_FULL"
            assert err["recoverable"] is True

            # Verify session still responds to ping
            ws.send_text(json.dumps({"action": "ping"}))
            assert ws.receive_json()["type"] == "pong"

            release.set()
            ws.send_text(json.dumps({"action": "stop"}))
            # Drain remaining translation events until session_closed
            closed = False
            for _ in range(30):
                msg = ws.receive_json()
                if msg["type"] == "session_closed":
                    closed = True
                    break
            assert closed


def test_processing_exception_and_recovery_consecutive_segments():
    """An exception in one segment must emit recoverable error and allow the next segment to succeed."""
    calls = {"n": 0}

    def flaky_process(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Simulated transient ASR/NMT crash")
        return _fake_pipeline_result("Recovered fine", "ठीक हो गया")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=flaky_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-recover-01",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            # Segment 1 fails
            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            err = ws.receive_json()
            assert err["type"] == "processing_error"
            assert err["error_code"] == "SEGMENT_PROCESSING_FAILED"
            assert err["recoverable"] is True

            # Segment 2 succeeds
            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            types = []
            for _ in range(10):
                msg = ws.receive_json()
                types.append(msg["type"])
                if msg["type"] == "translation_chunk":
                    assert msg["source_transcript"] == "Recovered fine"
                    break
            assert "translation_chunk" in types


def test_processing_timeout_emits_recoverable_error():
    """Exceeding SEGMENT_PROCESSING_TIMEOUT_SECONDS must emit PROCESSING_TIMEOUT and keep session alive."""
    def hung_process(*args, **kwargs):
        time.sleep(0.5)
        return _fake_pipeline_result()

    with patch.object(ws_module, "SEGMENT_PROCESSING_TIMEOUT_SECONDS", 0.1), \
         patch.object(ws_module.pipeline, "process_audio", side_effect=hung_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-timeout-01",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))

            err = ws.receive_json()
            assert err["type"] == "processing_error"
            assert err["error_code"] == "PROCESSING_TIMEOUT"
            assert err["recoverable"] is True

            ws.send_text(json.dumps({"action": "ping"}))
            assert ws.receive_json()["type"] == "pong"


def test_abrupt_disconnect_during_processing_does_not_crash_backend():
    """Disconnecting abruptly while background worker is mid-inference must clean up without raising."""
    started = threading.Event()
    release = threading.Event()

    def slow_process(*args, **kwargs):
        started.set()
        release.wait(timeout=2.0)
        return _fake_pipeline_result("After disconnect", "डिस्कनेक्ट के बाद")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=slow_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-abrupt-close",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"
            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            assert started.wait(timeout=2.0)
        # Context manager exits -> abrupt client close while slow_process is running
        release.set()

    # Subsequent connection must work normally
    with client.websocket_connect("/ws/live-translate") as ws2:
        ws2.send_text(json.dumps({"action": "ping"}))
        assert ws2.receive_json()["type"] == "pong"


def test_sustained_consecutive_chunks_and_memory_stability():
    """Streams multiple consecutive VAD utterances and verifies bounded steady-state RSS memory."""
    proc = psutil.Process(os.getpid())
    counter = {"i": 0}

    def fast_process(*args, **kwargs):
        counter["i"] += 1
        return _fake_pipeline_result(f"Sentence number {counter['i']}", f"वाक्य संख्या {counter['i']}")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=fast_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-sustained-01",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            # Warmup 2 utterances (covers one-time Whisper partial ASR weight load if not yet loaded)
            for _ in range(2):
                for _ in range(4):
                    ws.send_bytes(_pcm16_speech(0.1))
                for _ in range(9):
                    ws.send_bytes(_pcm16_silence(0.1))

            # Drain warmup messages
            warmup_chunks = 0
            for _ in range(30):
                msg = ws.receive_json()
                if msg["type"] == "translation_chunk":
                    warmup_chunks += 1
                    if warmup_chunks == 2:
                        break
            assert warmup_chunks == 2

            rss_after_warmup_mb = proc.memory_info().rss / (1024 * 1024)

            # Sustained 8 utterances in 2 batches of 4 (within MAX_SEGMENT_QUEUE_SIZE=4)
            chunks_received = 0
            for _batch in range(2):
                for _ in range(4):
                    for _ in range(4):
                        ws.send_bytes(_pcm16_speech(0.1))
                    for _ in range(9):
                        ws.send_bytes(_pcm16_silence(0.1))
                batch_received = 0
                for _ in range(50):
                    msg = ws.receive_json()
                    if msg["type"] == "translation_chunk":
                        chunks_received += 1
                        batch_received += 1
                        if batch_received == 4:
                            break

            ws.send_text(json.dumps({"action": "stop"}))

            closed = False
            for _ in range(20):
                msg = ws.receive_json()
                if msg["type"] == "session_closed":
                    closed = True
                    break

            assert closed
            assert chunks_received == 8

    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    assert (rss_after_mb - rss_after_warmup_mb) < 50.0, (
        f"Steady-state RSS grew by {rss_after_mb - rss_after_warmup_mb:.2f} MB"
    )


def test_midflight_cancel_discards_stale_result():
    """If cancel arrives while pipeline.process_audio is running, stale results must not be emitted."""
    started = threading.Event()
    release = threading.Event()

    def slow_process(*args, **kwargs):
        started.set()
        release.wait(timeout=3.0)
        return _fake_pipeline_result("Stale cancelled speech", "रद्द किया गया वाक्य")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=slow_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-midflight-cancel",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            assert started.wait(timeout=2.0)

            # Cancel while slow_process is still executing in worker thread
            ws.send_text(json.dumps({"action": "cancel"}))
            cancel_msg = ws.receive_json()
            assert cancel_msg["type"] == "cancelled"

            release.set()

            # Stop session and verify no stale final_transcript/translation_chunk was emitted
            ws.send_text(json.dumps({"action": "stop"}))
            msg = ws.receive_json()
            assert msg["type"] == "session_closed"


def test_model_thread_lock_serializes_after_timeout():
    """Even after asyncio.wait_for timeout, _model_thread_lock prevents concurrent model execution."""
    active_calls = {"count": 0, "max_concurrent": 0}
    lock = threading.Lock()
    first_started = threading.Event()
    release_first = threading.Event()

    def tracked_process(*args, **kwargs):
        with lock:
            active_calls["count"] += 1
            active_calls["max_concurrent"] = max(active_calls["max_concurrent"], active_calls["count"])
        try:
            if not first_started.is_set():
                first_started.set()
                release_first.wait(timeout=2.0)
            return _fake_pipeline_result("Serialized", "क्रमबद्ध")
        finally:
            with lock:
                active_calls["count"] -= 1

    with patch.object(ws_module, "SEGMENT_PROCESSING_TIMEOUT_SECONDS", 0.1), \
         patch.object(ws_module.pipeline, "process_audio", side_effect=tracked_process):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-serialize-timeout",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            # First segment times out at 0.1s while thread continues
            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            assert first_started.wait(timeout=2.0)
            err = ws.receive_json()
            assert err["error_code"] == "PROCESSING_TIMEOUT"

            # Enqueue second segment while first thread is still running
            ws.send_bytes(_pcm16_speech(0.4))
            ws.send_text(json.dumps({"action": "flush"}))
            time.sleep(0.05)
            release_first.set()

            ws.send_text(json.dumps({"action": "stop"}))
            for _ in range(20):
                if ws.receive_json()["type"] == "session_closed":
                    break

    assert active_calls["max_concurrent"] == 1
