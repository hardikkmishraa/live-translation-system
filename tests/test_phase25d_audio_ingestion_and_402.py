"""
Phase 25D: Zero-Audio Rejection, PCM Round-Trip, Queue Worker & Sarvam 402 Tests
===============================================================================
Covers:
  - Float32 -> PCM16 -> Float32 round-trip integrity
  - Zero-RMS pre-roll rejection in StreamingVADChunker.force_flush()
  - Silence rejection BEFORE SER model initialization in LiveTranslationPipeline
  - WebSocket silence rejection vs valid speech queue worker consumption
  - Sarvam NMT HTTP 402 (SarvamBillingError, 0 retries)
  - REST vs WebSocket pipeline comparison on real WAV fixture (with mocked NMT/TTS)
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.base import ASRResult, EmotionPreservationPlan, NMTResult, TTSResult
from backend.app.services.pipeline import LiveTranslationPipeline
from backend.app.services.sarvam_translation import (
    SarvamBillingError,
    SarvamTranslationService,
)
from backend.app.services.streaming_session import StreamingVADChunker


def _float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Matches frontend/js/audio.js Float32 -> Int16 PCM quantization."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.where(clipped < 0, clipped * 0x8000, clipped * 0x7FFF).astype(np.int16)
    return pcm16.tobytes()


def _pcm16_bytes_to_float32(chunk_bytes: bytes) -> np.ndarray:
    """Matches backend/app/api/endpoints/websocket.py Int16 -> Float32 decoding."""
    int16_samples = np.frombuffer(chunk_bytes, dtype=np.int16)
    return int16_samples.astype(np.float32) / 32768.0


def test_float32_pcm16_roundtrip_preserves_rms_peak_and_duration():
    sr = 16000
    duration_s = 0.5
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    sine = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    raw_bytes = _float32_to_pcm16_bytes(sine)
    decoded = _pcm16_bytes_to_float32(raw_bytes)

    assert len(raw_bytes) == int(sr * duration_s) * 2
    assert len(decoded) == len(sine)
    assert abs(float(np.sqrt(np.mean(decoded ** 2))) - float(np.sqrt(np.mean(sine ** 2)))) < 1e-3
    assert abs(float(np.max(np.abs(decoded))) - 0.25) < 1e-3


def test_vad_force_flush_rejects_zero_rms_preroll_and_preserves_speech():
    chunker = StreamingVADChunker(sample_rate=16000, pre_roll_samples=4000)

    # Feed 0.25s (4000 samples) of pure silence -> fills pre-roll only
    silence = np.zeros(4000, dtype=np.float32)
    boundary, seg, meta = chunker.feed_chunk(silence)
    assert boundary is False
    assert seg is None
    assert meta["in_speech"] is False

    # force_flush() must NOT emit 0.25s rms=0.0 pre-roll
    assert chunker.force_flush() is None

    # Feed quiet-but-legitimate speech (rms ~ 0.025) and flush
    t = np.linspace(0, 0.3, 4800, endpoint=False, dtype=np.float32)
    quiet_speech = 0.035 * np.sin(2.0 * np.pi * 250.0 * t).astype(np.float32)
    chunker.feed_chunk(quiet_speech)
    flushed = chunker.force_flush()
    assert flushed is not None
    assert len(flushed) >= 4800
    assert float(np.sqrt(np.mean(flushed ** 2))) > 0.01


def test_pipeline_silence_gate_never_initializes_ser_models():
    pipeline = LiveTranslationPipeline()
    silence = np.zeros(4000, dtype=np.float32)  # 0.25s rms=0.0

    with patch("backend.app.services.pipeline.model_lifecycle.get_ser") as mock_get_ser, \
         patch("backend.app.services.pipeline.model_lifecycle.get_asr") as mock_get_asr:
        res = pipeline.process_audio(silence, sample_rate=16000, forced_source_lang="hi", forced_target_lang="en")

    assert res.speech_detected is False
    assert res.asr_status == "no_speech_detected"
    assert res.ser_status == "skipped_silence"
    assert res.translation_status == "noop"
    assert res.tts_status == "skipped"
    mock_get_asr.assert_not_called()
    mock_get_ser.assert_not_called()


def test_websocket_rejects_zero_rms_silence_without_invoking_pipeline():
    with patch("backend.app.api.endpoints.websocket.pipeline.process_audio") as mock_process:
        client = TestClient(app)
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "ws-zero-rms",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            # Send 0.25s of pure zero-valued PCM16 audio + flush
            ws.send_bytes(_float32_to_pcm16_bytes(np.zeros(4000, dtype=np.float32)))
            ws.send_text(json.dumps({"action": "flush"}))

            msg = ws.receive_json()
            assert msg["type"] == "ping"
            mock_process.assert_not_called()

            ws.send_text(json.dumps({"action": "stop"}))
            assert ws.receive_json()["type"] == "session_closed"


def test_websocket_nmt_402_emits_translation_error_and_not_translation_completed():
    wav_path = "tests/test_audio/test_speech.wav"
    audio, _sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    fake_res = SimpleNamespace(
        speech_detected=True,
        source_transcript="नमस्ते",
        source_language="hi",
        target_language="en",
        translated_text="",
        asr_confidence=0.92,
        emotion_probabilities={"neutral": 0.9, "happy": 0.1},
        native_emotion_scores={"neutral": 0.9},
        valence=0.0,
        arousal=0.0,
        dominance=0.0,
        gating_weight_z=0.5,
        ser_model_id="test-ser",
        ser_model_provider="hindi",
        language_limitation_warning=None,
        latency=SimpleNamespace(
            asr_ms=10.0, ser_ms=5.0, nmt_ms=20.0, tts_ms=0.0, feature_extraction_ms=2.0, total_pipeline_ms=37.0
        ),
        audio_base64=None,
        audio_url=None,
        audio_filename=None,
        tts_status="skipped",
        translation_status="failed",
        preservation_plan=None,
        expressive_synthesis_supported=False,
        emotional_fidelity_status="Uncontrolled",
        speaker_similarity_retained=False,
        synthesis_voice_used=None,
        audio_duration_seconds=0.0,
        diagnostic_details={
            "nmt_details": {
                "status": "translation_failed",
                "error": "Sarvam billing/subscription required (HTTP 402). No credits available.",
            },
            "tts_details": {},
        },
        warnings=[],
    )

    with patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=fake_res):
        client = TestClient(app)
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "ws-402",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"
            ws.send_bytes(_float32_to_pcm16_bytes(audio))
            ws.send_text(json.dumps({"action": "flush"}))

            events = []
            for _ in range(10):
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("type") == "translation_chunk":
                    break

            types = [e.get("type") for e in events]
            assert "translation_completed" not in types
            assert "translation_error" in types
            err = next(e for e in events if e.get("type") == "translation_error")
            assert err["error_code"] == "SARVAM_BILLING_REQUIRED"
            chunk = next(e for e in events if e.get("type") == "translation_chunk")
            assert chunk["translation_status"] == "failed"
            ws.send_text(json.dumps({"action": "stop"}))
            assert ws.receive_json()["type"] == "session_closed"


def test_sarvam_nmt_http_402_raises_billing_error_without_retry():
    call_count = 0

    class _FakeClient:
        is_closed = False

        def post(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return SimpleNamespace(
                status_code=402,
                text='{"error":{"code":"insufficient_quota_error","message":"Insufficient credits"}}',
            )

    svc = SarvamTranslationService(api_key="fake-test-key", max_retries=2)
    svc._client = _FakeClient()

    with pytest.raises(SarvamBillingError) as exc_info:
        svc.translate("नमस्ते", "hi", "en")

    assert call_count == 1
    assert "402" in str(exc_info.value)


def test_rest_and_websocket_process_same_wav_fixture():
    wav_path = "tests/test_audio/test_speech.wav"
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000
    assert float(np.sqrt(np.mean(audio ** 2))) > 0.05

    fake_asr = MagicMock()
    fake_asr.transcribe.return_value = ASRResult(
        text="नमस्ते", language="hi", confidence=0.95, latency_ms=10.0, model_name="whisper-test"
    )
    fake_ser = MagicMock()
    fake_ser._provider_name = "hindi"
    fake_ser.predict_emotion.return_value = SimpleNamespace(
        top_emotion="neutral",
        probabilities={"neutral": 0.9, "happy": 0.1},
        valence=0.0,
        arousal=0.0,
        dominance=0.0,
        latency_ms=5.0,
        model_name="ser-test",
        details={"confidence": 0.9, "model_provider": "hindi"},
    )
    fake_nmt = MagicMock()
    fake_nmt.translate.return_value = NMTResult(
        source_text="नमस्ते",
        translated_text="Hello",
        source_lang="hi",
        target_lang="en",
        latency_ms=15.0,
        model_name="sarvam-mayura",
        details={"status": "success"},
    )
    fake_tts = MagicMock()
    fake_tts.synthesize.return_value = TTSResult(
        audio_bytes=_float32_to_pcm16_bytes(audio),
        audio_format="wav",
        sample_rate=16000,
        duration_seconds=0.5,
        voice_used="test-voice",
        latency_ms=10.0,
        model_name="test-tts",
        emotion_applied="neutral",
        details={"tts_status": "success", "fallback_used": False, "actual_provider": "macos_native"},
    )

    with patch("backend.app.services.pipeline.model_lifecycle.get_asr", return_value=fake_asr), \
         patch("backend.app.services.pipeline.model_lifecycle.get_ser", return_value=fake_ser), \
         patch("backend.app.services.pipeline.model_lifecycle.get_nmt", return_value=fake_nmt), \
         patch("backend.app.services.pipeline.model_lifecycle.get_tts", return_value=fake_tts):
        client = TestClient(app)

        # 1. REST upload endpoint
        with open(wav_path, "rb") as f:
            r_rest = client.post(
                "/api/v1/audio/upload",
                files={"file": ("test_speech.wav", f, "audio/wav")},
                data={"source_lang": "hi", "target_lang": "en"},
            )
        assert r_rest.status_code == 200
        rest_body = r_rest.json()
        assert rest_body["source_transcript"] == "नमस्ते"
        assert rest_body["translated_text"] == "Hello"

        # 2. Live WebSocket endpoint with identical PCM16 audio
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "ws-compare",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"
            ws.send_bytes(_float32_to_pcm16_bytes(audio))
            ws.send_text(json.dumps({"action": "flush"}))

            chunk = None
            for _ in range(12):
                ev = ws.receive_json()
                if ev.get("type") == "translation_chunk":
                    chunk = ev
                    break
            assert chunk is not None
            assert chunk["source_transcript"] == "नमस्ते"
            assert chunk["translated_text"] == "Hello"
            ws.send_text(json.dumps({"action": "stop"}))
            assert ws.receive_json()["type"] == "session_closed"


def test_websocket_nmt_402_emits_translation_error_and_not_translation_completed():
    wav_path = "tests/test_audio/test_speech.wav"
    audio, _sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    fake_res = SimpleNamespace(
        speech_detected=True,
        source_transcript="नमस्ते",
        source_language="hi",
        target_language="en",
        translated_text="",
        asr_confidence=0.92,
        emotion_probabilities={"neutral": 0.9, "happy": 0.1},
        native_emotion_scores={"neutral": 0.9},
        valence=0.0,
        arousal=0.0,
        dominance=0.0,
        gating_weight_z=0.5,
        ser_model_id="test-ser",
        ser_model_provider="hindi",
        language_limitation_warning=None,
        latency=SimpleNamespace(
            asr_ms=10.0, ser_ms=5.0, nmt_ms=20.0, tts_ms=0.0, feature_extraction_ms=2.0, total_pipeline_ms=37.0
        ),
        audio_base64=None,
        audio_url=None,
        audio_filename=None,
        tts_status="skipped",
        translation_status="failed",
        preservation_plan=None,
        expressive_synthesis_supported=False,
        emotional_fidelity_status="Uncontrolled",
        speaker_similarity_retained=False,
        synthesis_voice_used=None,
        audio_duration_seconds=0.0,
        diagnostic_details={
            "nmt_details": {
                "status": "translation_failed",
                "error": "Sarvam billing/subscription required (HTTP 402). No credits available.",
            },
            "tts_details": {},
        },
        warnings=[],
    )

    with patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=fake_res):
        client = TestClient(app)
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "ws-402",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"
            ws.send_bytes(_float32_to_pcm16_bytes(audio))
            ws.send_text(json.dumps({"action": "flush"}))

            events = []
            for _ in range(10):
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("type") == "translation_chunk":
                    break

            types = [e.get("type") for e in events]
            assert "translation_completed" not in types
            assert "translation_error" in types
            err = next(e for e in events if e.get("type") == "translation_error")
            assert err["error_code"] == "SARVAM_BILLING_REQUIRED"
            chunk = next(e for e in events if e.get("type") == "translation_chunk")
            assert chunk["translation_status"] == "failed"
            ws.send_text(json.dumps({"action": "stop"}))
            assert ws.receive_json()["type"] == "session_closed"
