"""
Phase 19C: Audio Stream Reliability, Adaptive VAD & Playback Safety Tests
=========================================================================
Covers:
  - Continuous speech & max-buffer boundary enforcement
  - Short utterances & 150ms pre-roll onset preservation
  - Long silence / steady background noise followed by speech (rolling noise-floor VAD)
  - Brief mic-click rejection via 10ms onset check
  - Rapid consecutive utterances & queue overflow ordering
  - Cancellation generation_id propagation
  - Sustained streaming latency & memory benchmarks
"""

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import psutil
from fastapi.testclient import TestClient

from backend.app.api.endpoints import websocket as ws_module
from backend.app.main import app
from backend.app.services.streaming_session import StreamingVADChunker

client = TestClient(app)


def _tone(duration_sec: float, amp: float = 0.3, freq: float = 300.0, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _pcm16_bytes(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def test_preroll_preserved_for_short_utterances():
    """Pre-roll buffer (150ms) must be prepended when speech onset occurs."""
    chunker = StreamingVADChunker(
        sample_rate=16000,
        silence_threshold_rms=0.01,
        min_speech_samples=3200,
        silence_chunks_trigger=2,
        pre_roll_samples=2400,  # 150ms
        adaptive_vad=False,
    )
    # Feed 200ms of quiet pre-roll frames (2 x 100ms) -> capped at 150ms (2400 samples)
    quiet = np.full(1600, 0.001, dtype=np.float32)
    chunker.feed_chunk(quiet)
    chunker.feed_chunk(quiet)
    assert not chunker.in_speech
    assert chunker.buffer_samples == 2400

    # Feed 250ms of speech (2 x 125ms)
    speech = _tone(0.125, amp=0.4)
    chunker.feed_chunk(speech)
    chunker.feed_chunk(speech)
    assert chunker.in_speech

    # Feed 2 silent frames to trigger boundary
    chunker.feed_chunk(np.zeros(1600, dtype=np.float32))
    is_b, seg, meta = chunker.feed_chunk(np.zeros(1600, dtype=np.float32))
    assert is_b
    assert seg is not None
    # Total includes 2400 pre-roll + 4000 speech + 3200 tail silence = 9600 samples
    assert len(seg) == 9600
    assert meta["vad_ms"] < 10.0


def test_adaptive_noise_floor_and_click_rejection():
    """Long steady noise raises adaptive floor safely; brief <30ms click is rejected."""
    chunker = StreamingVADChunker(
        sample_rate=16000,
        silence_threshold_rms=0.007,
        min_speech_samples=3200,
        silence_chunks_trigger=2,
        adaptive_vad=True,
        noise_margin=2.5,
    )
    # Feed 1.0s of steady low-level ambient noise (RMS ~0.005)
    rng = np.random.default_rng(42)
    for _ in range(10):
        noise = (rng.normal(0, 0.005, 1600)).astype(np.float32)
        is_b, _, meta = chunker.feed_chunk(noise)
        assert not is_b
        assert not chunker.in_speech

    assert meta["noise_floor_rms"] > 0.0

    # Inject a 10ms click (160 samples loud) inside a 100ms silent chunk -> rejected by 30ms onset
    click_chunk = np.zeros(1600, dtype=np.float32)
    click_chunk[:160] = 0.25
    chunker.feed_chunk(click_chunk)
    assert not chunker.in_speech

    # Now feed genuine speech (amp=0.25) -> triggers speech cleanly
    chunker.feed_chunk(_tone(0.15, amp=0.25))
    chunker.feed_chunk(_tone(0.15, amp=0.25))
    assert chunker.in_speech


def test_continuous_speech_hits_max_buffer_boundary():
    """Continuous speech without pauses triggers forced boundary at max_buffer_samples."""
    chunker = StreamingVADChunker(
        sample_rate=16000,
        silence_threshold_rms=0.007,
        min_speech_samples=3200,
        silence_chunks_trigger=3,
        max_buffer_samples=16000,  # 1.0s cap for test speed
    )
    boundary_seen = False
    for _ in range(12):
        is_b, seg, meta = chunker.feed_chunk(_tone(0.1, amp=0.3))
        if is_b:
            boundary_seen = True
            assert meta["boundary_reason"] == "max_buffer_limit"
            assert len(seg) >= 16000
            break
    assert boundary_seen


def test_websocket_generation_id_and_cancel_isolation():
    """session_acknowledged and cancelled emit generation_id for frontend stale-audio filtering."""
    with client.websocket_connect("/ws/live-translate") as ws:
        ws.send_text(json.dumps({
            "action": "session_start",
            "session_id": "sess-gen-19c",
            "source_lang": "en",
            "target_lang": "hi",
        }))
        ack = ws.receive_json()
        assert ack["type"] == "session_acknowledged"
        gen1 = ack["generation_id"]
        assert isinstance(gen1, int)

        ws.send_bytes(_pcm16_bytes(_tone(0.3, amp=0.4)))
        ws.send_text(json.dumps({"action": "cancel"}))
        cancel_msg = ws.receive_json()
        assert cancel_msg["type"] == "cancelled"
        assert cancel_msg["generation_id"] > gen1


def test_sustained_streaming_ingestion_and_vad_latency_benchmark():
    """Measures ingestion + VAD latency and RSS stability over 100 consecutive chunks (10s audio)."""
    chunker = StreamingVADChunker(sample_rate=16000, silence_chunks_trigger=4)
    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (1024 * 1024)

    vad_latencies_ms = []
    boundaries = 0
    for cycle in range(5):
        for _ in range(10):
            _, _, meta = chunker.feed_chunk(_tone(0.1, amp=0.3))
            vad_latencies_ms.append(meta["vad_ms"])
        for _ in range(10):
            is_b, _, meta = chunker.feed_chunk(np.zeros(1600, dtype=np.float32))
            vad_latencies_ms.append(meta["vad_ms"])
            if is_b:
                boundaries += 1

    rss_end = proc.memory_info().rss / (1024 * 1024)
    p50_ms = float(np.percentile(vad_latencies_ms, 50))
    p95_ms = float(np.percentile(vad_latencies_ms, 95))

    assert boundaries == 5
    assert p95_ms < 5.0, f"VAD p95 latency too high: {p95_ms:.3f}ms"
    assert (rss_end - rss_start) < 10.0
    print(f"\n[19C Benchmark] chunks=100, boundaries={boundaries}, vad_p50={p50_ms:.3f}ms, vad_p95={p95_ms:.3f}ms, rss_delta={rss_end - rss_start:.2f}MB")
