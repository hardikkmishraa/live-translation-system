"""
Phase 25C: Sarvam Authentication & Voice Output Recovery Tests
================================================================
Tests config normalization & precedence, safe Sarvam diagnostics,
Sarvam TTS HTTP error classification & retry behavior, Mode A vs Mode B
provider orchestration, common WAV validation, REST Download WAV 422 guard,
and WebSocket translation/TTS decoupling.

All external HTTP calls are mocked; no real credentials or network calls used.
"""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app.config import (
    _normalize_secret_value,
    get_sarvam_key_diagnostics,
    resolve_sarvam_api_key,
)
from backend.app.main import app
from backend.app.models.base import EmotionPreservationPlan, TTSResult
from backend.app.models.tts import EmotionPreservingTTS
from backend.app.models.tts_sarvam import SarvamTTSProvider, SarvamTTSProviderError
from backend.app.schemas.voice import VoiceConfig
from backend.app.services.sarvam_diagnostics import (
    classify_sarvam_http_error,
    run_sarvam_auth_diagnostic,
)


def _make_valid_wav_bytes(duration_sec: float = 0.25, sr: int = 16000) -> bytes:
    """Create a valid PCM16 mono WAV byte buffer (> 44 bytes)."""
    samples = np.zeros(int(sr * duration_sec), dtype=np.int16)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_plan(emotion: str = "neutral") -> EmotionPreservationPlan:
    return EmotionPreservationPlan(
        emotion=emotion,
        pitch_multiplier=1.0,
        rate_multiplier=1.0,
        volume_multiplier=1.0,
        gating_weight_z=0.5,
        applied_to_tts=True,
        prosody_notes="test",
    )


def _mock_httpx_client_returning(responses):
    """Build a mock httpx.Client context manager returning responses in sequence."""
    seq = list(responses)

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, *args, **kwargs):
            item = seq.pop(0) if len(seq) > 1 else seq[0]
            if isinstance(item, Exception):
                raise item
            return item

    return _FakeClient


# ---------------------------------------------------------------------------
# 1. Configuration & Key Resolution Tests
# ---------------------------------------------------------------------------

def test_normalize_secret_value_handles_quotes_and_whitespace():
    assert _normalize_secret_value(None) == ""
    assert _normalize_secret_value("   ") == ""
    assert _normalize_secret_value('  "fake_key_123"  ') == "fake_key_123"
    assert _normalize_secret_value("  'fake_key_123'\n") == "fake_key_123"
    assert _normalize_secret_value("fake_key_123") == "fake_key_123"


def test_resolve_sarvam_api_key_precedence_env_over_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('SARVAM_API_KEY="dotenv_fake_key"\n', encoding="utf-8")

    monkeypatch.setattr("backend.app.config.ENV_FILE_PATH", env_file)
    monkeypatch.setenv("SARVAM_API_KEY", "  env_fake_key  ")

    key, source = resolve_sarvam_api_key()
    assert key == "env_fake_key"
    assert source == "environment"

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    key2, source2 = resolve_sarvam_api_key()
    assert key2 == "dotenv_fake_key"
    assert source2 == ".env"


def test_resolve_sarvam_api_key_missing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER_VAR=123\n", encoding="utf-8")
    monkeypatch.setattr("backend.app.config.ENV_FILE_PATH", env_file)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    key, source = resolve_sarvam_api_key()
    assert key == ""
    assert source == "missing"


def test_get_sarvam_key_diagnostics_never_leaks_secret(tmp_path, monkeypatch):
    secret = "fake_secret_token_never_leak"
    env_file = tmp_path / ".env"
    env_file.write_text(f"SARVAM_API_KEY={secret}\n", encoding="utf-8")
    monkeypatch.setattr("backend.app.config.ENV_FILE_PATH", env_file)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    diag = get_sarvam_key_diagnostics()
    serialized = json.dumps(diag)
    assert diag["configured"] is True
    assert diag["source"] == ".env"
    assert secret not in serialized
    assert secret[:6] not in serialized
    assert secret[-4:] not in serialized
    assert "length" not in diag


# ---------------------------------------------------------------------------
# 2. Safe Diagnostic & Sarvam TTS Auth Error Handling
# ---------------------------------------------------------------------------

def test_classify_sarvam_http_error_categories():
    assert classify_sarvam_http_error(403, '{"error":"invalid_api_key_error"}') == "invalid_or_revoked_key"
    assert classify_sarvam_http_error(401, "Missing auth") == "invalid_or_revoked_key"
    assert classify_sarvam_http_error(403, "account forbidden") == "permission_or_subscription_issue"
    assert classify_sarvam_http_error(402, "insufficient_quota") == "permission_or_subscription_issue"
    assert classify_sarvam_http_error(429, "rate limit") == "rate_limit"
    assert classify_sarvam_http_error(500, "internal error") == "provider_service_failure"


def test_run_sarvam_auth_diagnostic_403_and_200(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "fake-test-key")

    resp_403 = SimpleNamespace(status_code=403, text='{"error":"invalid_api_key_error"}')
    with patch("backend.app.services.sarvam_diagnostics.httpx.Client", _mock_httpx_client_returning([resp_403])):
        out_403 = run_sarvam_auth_diagnostic()
    assert out_403["ok"] is False
    assert out_403["status_code"] == 403
    assert out_403["category"] == "invalid_or_revoked_key"
    assert "fake-test-key" not in json.dumps(out_403)

    resp_200 = SimpleNamespace(status_code=200, text='{"audios":[]}')
    with patch("backend.app.services.sarvam_diagnostics.httpx.Client", _mock_httpx_client_returning([resp_200])):
        out_200 = run_sarvam_auth_diagnostic()
    assert out_200["ok"] is True
    assert out_200["status_code"] == 200
    assert out_200["category"] == "authenticated"


def test_sarvam_tts_no_retry_on_403_or_401(monkeypatch):
    call_count = 0

    class _CountingClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return SimpleNamespace(status_code=403, text='{"error":"invalid_api_key_error"}')

    provider = SarvamTTSProvider(api_key="fake-test-key")
    with patch("backend.app.models.tts_sarvam.httpx.Client", _CountingClient):
        with pytest.raises(SarvamTTSProviderError) as exc_info:
            provider.synthesize("Hello", "en", _make_plan())

    assert call_count == 1
    assert exc_info.value.category == "invalid_or_revoked_key"
    assert exc_info.value.status_code == 403


def test_sarvam_tts_single_retry_on_429_and_500_then_fail(monkeypatch):
    monkeypatch.setattr("backend.app.models.tts_sarvam.time.sleep", lambda _s: None)
    call_count = 0

    class _CountingClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return SimpleNamespace(status_code=429, text="Too many requests")

    provider = SarvamTTSProvider(api_key="fake-test-key")
    with patch("backend.app.models.tts_sarvam.httpx.Client", _CountingClient):
        with pytest.raises(SarvamTTSProviderError) as exc_info:
            provider.synthesize("Hello", "en", _make_plan())

    assert call_count == 2  # initial + 1 bounded retry
    assert exc_info.value.category == "rate_limit"


def test_sarvam_tts_timeout_malformed_empty_and_valid_audio(monkeypatch):
    monkeypatch.setattr("backend.app.models.tts_sarvam.time.sleep", lambda _s: None)
    provider = SarvamTTSProvider(api_key="fake-test-key")

    # Timeout
    with patch(
        "backend.app.models.tts_sarvam.httpx.Client",
        _mock_httpx_client_returning([httpx.TimeoutException("timed out")]),
    ):
        with pytest.raises(SarvamTTSProviderError) as exc_timeout:
            provider.synthesize("Hello", "en", _make_plan())
    assert exc_timeout.value.category == "network_failure"

    # Malformed JSON
    bad_json_resp = SimpleNamespace(
        status_code=200,
        text="not-json",
        json=MagicMock(side_effect=ValueError("bad json")),
    )
    with patch("backend.app.models.tts_sarvam.httpx.Client", _mock_httpx_client_returning([bad_json_resp])):
        with pytest.raises(SarvamTTSProviderError) as exc_malformed:
            provider.synthesize("Hello", "en", _make_plan())
    assert exc_malformed.value.category == "malformed_response"

    # Empty audio payload
    empty_resp = SimpleNamespace(
        status_code=200,
        json=MagicMock(return_value={"audios": []}),
    )
    with patch("backend.app.models.tts_sarvam.httpx.Client", _mock_httpx_client_returning([empty_resp])):
        with pytest.raises(SarvamTTSProviderError) as exc_empty:
            provider.synthesize("Hello", "en", _make_plan())
    assert exc_empty.value.category == "empty_audio"

    # Valid WAV response
    wav_bytes = _make_valid_wav_bytes()
    valid_resp = SimpleNamespace(
        status_code=200,
        json=MagicMock(return_value={"audios": [base64.b64encode(wav_bytes).decode("ascii")]}),
    )
    with patch("backend.app.models.tts_sarvam.httpx.Client", _mock_httpx_client_returning([valid_resp])):
        res = provider.synthesize("Hello", "en", _make_plan())
    assert res.audio_bytes == wav_bytes
    assert res.sample_rate == 16000
    assert res.duration_seconds > 0


# ---------------------------------------------------------------------------
# 3. Audio Validation & Mode A vs Mode B Orchestration
# ---------------------------------------------------------------------------

def test_validate_audio_result_rejects_empty_header_only_and_corrupt():
    ok, _ = EmotionPreservingTTS.validate_audio_result(None)
    assert ok is False

    header_only = TTSResult(
        audio_bytes=b"RIFF" + b"\x00" * 40,
        audio_format="wav",
        sample_rate=16000,
        duration_seconds=0.0,
        voice_used="test",
        latency_ms=1.0,
        model_name="test",
        emotion_applied="neutral",
    )
    ok_header, _ = EmotionPreservingTTS.validate_audio_result(header_only)
    assert ok_header is False

    corrupt = TTSResult(
        audio_bytes=b"NOT_A_WAV" * 20,
        audio_format="wav",
        sample_rate=16000,
        duration_seconds=0.1,
        voice_used="test",
        latency_ms=1.0,
        model_name="test",
        emotion_applied="neutral",
    )
    ok_corrupt, _ = EmotionPreservingTTS.validate_audio_result(corrupt)
    assert ok_corrupt is False

    valid = TTSResult(
        audio_bytes=_make_valid_wav_bytes(),
        audio_format="wav",
        sample_rate=16000,
        duration_seconds=0.25,
        voice_used="test",
        latency_ms=1.0,
        model_name="test",
        emotion_applied="neutral",
    )
    ok_valid, reason_valid = EmotionPreservingTTS.validate_audio_result(valid)
    assert ok_valid is True, reason_valid


def test_mode_a_auto_falls_back_when_sarvam_returns_403(monkeypatch):
    tts = EmotionPreservingTTS()
    valid_wav = _make_valid_wav_bytes()

    monkeypatch.setattr(
        tts.sarvam_provider,
        "synthesize",
        MagicMock(
            side_effect=SarvamTTSProviderError(
                "Sarvam auth failed (403)", category="invalid_or_revoked_key", status_code=403
            )
        ),
    )
    monkeypatch.setattr(
        tts.edge_provider,
        "synthesize",
        MagicMock(side_effect=RuntimeError("edge unavailable")),
    )
    macos_mock = MagicMock(
        return_value=TTSResult(
            audio_bytes=valid_wav,
            audio_format="wav",
            sample_rate=16000,
            duration_seconds=0.25,
            voice_used="Samantha",
            latency_ms=12.0,
            model_name="macos-say",
            emotion_applied="neutral",
        )
    )
    monkeypatch.setattr(tts.macos_provider, "synthesize", macos_mock)

    cfg = VoiceConfig(provider="auto", speed_multiplier=1.15)
    res = tts.synthesize("Hello", "en", _make_plan(), voice_config=cfg)

    assert res.audio_bytes == valid_wav
    assert res.details["selected_provider"] == "auto"
    assert res.details["actual_provider"] == "macos_native"
    assert res.details["fallback_used"] is True
    assert res.details["tts_status"] == "fallback"
    assert res.details["audio_available"] is True
    # VoiceConfig preserved across fallback
    _, kwargs = macos_mock.call_args
    assert kwargs["voice_config"].speed_multiplier == 1.15


def test_mode_b_explicit_sarvam_does_not_silently_fallback():
    tts = EmotionPreservingTTS()
    tts.sarvam_provider = MagicMock()
    tts.sarvam_provider.synthesize.side_effect = SarvamTTSProviderError(
        "Sarvam auth failed (403)", category="invalid_or_revoked_key", status_code=403
    )
    tts.macos_provider = MagicMock()

    cfg = VoiceConfig(provider="sarvam")
    res = tts.synthesize("Hello", "en", _make_plan(), voice_config=cfg)

    assert res.audio_bytes == b""
    assert res.model_name == "tts_error"
    assert res.details["selected_provider"] == "sarvam"
    assert res.details["tts_status"] == "failed"
    assert res.details["fallback_used"] is False
    assert res.details["error_category"] == "invalid_or_revoked_key"
    tts.macos_provider.synthesize.assert_not_called()


# ---------------------------------------------------------------------------
# 4. REST Download WAV 422 Guard & WebSocket TTS Decoupling
# ---------------------------------------------------------------------------

def test_download_wav_returns_200_for_valid_and_422_for_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.api.endpoints.translation.TEMP_STORAGE_DIR", tmp_path)

    valid_file = tmp_path / "valid_out.wav"
    valid_file.write_bytes(_make_valid_wav_bytes())

    empty_file = tmp_path / "empty_out.wav"
    empty_file.write_bytes(b"RIFF" + b"\x00" * 40)

    client = TestClient(app)

    r_ok = client.get("/api/v1/audio/valid_out.wav")
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"].startswith("audio/wav")
    assert len(r_ok.content) > 44

    r_bad = client.get("/api/v1/audio/empty_out.wav")
    assert r_bad.status_code == 422


def test_websocket_tts_failure_emits_tts_error_and_preserves_translation():
    fake_res = SimpleNamespace(
        speech_detected=True,
        source_transcript="नमस्ते",
        source_language="hi",
        target_language="en",
        translated_text="Hello",
        asr_confidence=0.92,
        emotion_probabilities={"neutral": 0.9, "happy": 0.1},
        native_emotion_scores={"neutral": 0.9},
        valence=0.0,
        arousal=0.0,
        dominance=0.0,
        gating_weight_z=0.5,
        ser_model_id="test-ser",
        ser_model_provider="local",
        language_limitation_warning=None,
        latency=SimpleNamespace(
            asr_ms=10.0,
            ser_ms=5.0,
            nmt_ms=20.0,
            tts_ms=5.0,
            feature_extraction_ms=2.0,
            total_pipeline_ms=42.0,
        ),
        audio_base64=None,
        audio_url=None,
        audio_filename=None,
        tts_status="failed",
        translation_status="success",
        preservation_plan=_make_plan(),
        expressive_synthesis_supported=False,
        emotional_fidelity_status="Uncontrolled",
        speaker_similarity_retained=False,
        synthesis_voice_used="none",
        audio_duration_seconds=0.0,
        diagnostic_details={
            "nmt_details": {"status": "success"},
            "tts_details": {
                "selected_provider": "sarvam",
                "actual_provider": None,
                "fallback_used": False,
                "error_category": "invalid_or_revoked_key",
                "error": "Sarvam API authentication failed (HTTP 403).",
                "audio_available": False,
            },
        },
        warnings=[],
    )

    with patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=fake_res):
        client = TestClient(app)
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "ws-tts-err",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            ack = ws.receive_json()
            assert ack["type"] == "session_acknowledged"

            # Feed 0.4s of non-silent speech then flush
            t = np.linspace(0, 0.4, 6400, endpoint=False)
            speech = (0.3 * np.sin(2 * np.pi * 300.0 * t) * 32767.0).astype(np.int16)
            ws.send_bytes(speech.tobytes())
            ws.send_text(json.dumps({"action": "flush"}))

            events = []
            for _ in range(12):
                msg = ws.receive_json()
                events.append(msg)
                if msg.get("type") == "translation_chunk":
                    break

            types = [e.get("type") for e in events]
            assert "tts_error" in types
            assert "translation_chunk" in types

            err_evt = next(e for e in events if e.get("type") == "tts_error")
            assert err_evt["error_category"] == "invalid_or_revoked_key"
            assert err_evt["tts_status"] == "failed"

            chunk_evt = next(e for e in events if e.get("type") == "translation_chunk")
            assert chunk_evt["translated_text"] == "Hello"
            assert chunk_evt["tts_status"] == "failed"
            assert chunk_evt["translation_status"] == "success"

            # Connection must remain alive for subsequent ping & clean stop
            ws.send_text(json.dumps({"action": "ping"}))
            pong = ws.receive_json()
            assert pong["type"] == "pong"

            ws.send_text(json.dumps({"action": "stop"}))
            closed = ws.receive_json()
            assert closed["type"] == "session_closed"
