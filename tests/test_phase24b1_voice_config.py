"""
Phase 24B.1 Tests: Backend Voice Configuration & Default Mode Tuning
====================================================================
Covers:
  1. VoiceConfig schema validation (defaults, valid, invalid ranges, unsupported languages).
  2. GET /api/v1/voices/capabilities and preservation of GET /api/v1/capabilities.
  3. apply_voice_tuning() (expressiveness 0/0.5/1, pitch/speed composition, clamping, immutability, neutral).
  4. TTS provider compatibility & fallback without live network calls.
  5. WebSocket session_start voice_config validation, isolation across sessions, and cancellation.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.api.endpoints import websocket as ws_module
from backend.app.main import app
from backend.app.models.base import EmotionPreservationPlan, TTSResult
from backend.app.models.emotion_preservation import apply_voice_tuning
from backend.app.models.tts import EmotionPreservingTTS
from backend.app.models.tts_edge import EdgeTTSProvider
from backend.app.models.tts_macos import MacOSTTSProvider
from backend.app.models.tts_sarvam import SarvamTTSProvider
from backend.app.schemas.voice import VoiceConfig

client = TestClient(app)


# =========================================================================
# 1. VoiceConfig Schema Tests
# =========================================================================

def test_voice_config_defaults():
    cfg = VoiceConfig()
    assert cfg.mode == "default"
    assert cfg.provider == "auto"
    assert cfg.language is None
    assert cfg.accent is None
    assert cfg.voice_id is None
    assert cfg.pitch_offset == 0.0
    assert cfg.speed_multiplier == 1.0
    assert cfg.expressiveness == 1.0
    assert cfg.pause_scale == 1.0


def test_voice_config_valid_and_language_normalization():
    cfg = VoiceConfig(
        mode="default",
        provider="sarvam",
        language="en-US",
        accent="en-IN",
        voice_id="sophia_en_conversational",
        pitch_offset=0.25,
        speed_multiplier=1.2,
        expressiveness=0.75,
        pause_scale=1.1,
    )
    assert cfg.language == "en"
    assert cfg.accent == "en-IN"
    assert cfg.voice_id == "sophia_en_conversational"


@pytest.mark.parametrize("kwargs", [
    {"pitch_offset": 0.9},
    {"pitch_offset": -0.6},
    {"speed_multiplier": 2.5},
    {"speed_multiplier": 0.2},
    {"expressiveness": 1.2},
    {"expressiveness": -0.1},
    {"pause_scale": 3.0},
    {"language": "ja"},
    {"language": "fr"},
    {"provider": "unknown_provider"},
    {"mode": "cloned"},
])
def test_voice_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        VoiceConfig(**kwargs)


# =========================================================================
# 2. Capabilities Endpoint Tests
# =========================================================================

def test_voice_capabilities_endpoint_and_legacy_capabilities_preserved():
    legacy = client.get("/api/v1/capabilities")
    assert legacy.status_code == 200
    assert "Hindi -> English" in legacy.json()["supported_translation_directions"]

    res = client.get("/api/v1/voices/capabilities")
    assert res.status_code == 200
    data = res.json()
    assert data["supported_languages"] == ["hi", "en"]
    assert set(data["providers"].keys()) == {"sarvam", "edge_tts", "macos_native"}
    assert data["providers"]["sarvam"]["accents"] == {"hi": ["hi-IN"], "en": ["en-IN"]}
    assert data["providers"]["sarvam"]["supports_pause_control"] is False
    assert data["providers"]["macos_native"]["supports_expressiveness"] is False


# =========================================================================
# 3. Emotion Tuning Composition Tests
# =========================================================================

def _sample_plan(emotion: str = "happy", pitch: float = 1.20, rate: float = 1.16, vol: float = 1.10):
    return EmotionPreservationPlan(
        emotion=emotion,
        pitch_multiplier=pitch,
        rate_multiplier=rate,
        volume_multiplier=vol,
        gating_weight_z=0.72,
        applied_to_tts=True,
        prosody_notes="Test plan",
        expressive_synthesis_supported=True,
        details={"tts_engine": "sarvam"},
    )


def test_apply_voice_tuning_expressiveness_levels_and_immutability():
    orig = _sample_plan("happy", pitch=1.20, rate=1.16, vol=1.10)

    # Expressiveness = 0.0 -> neutral prosody baseline, emotion label & applied_to_tts preserved
    p0 = apply_voice_tuning(orig, VoiceConfig(expressiveness=0.0), provider_name="sarvam")
    assert p0.emotion == "happy"
    assert p0.applied_to_tts is True
    assert p0.pitch_multiplier == 1.0
    assert p0.rate_multiplier == 1.0
    assert p0.volume_multiplier == 1.0

    # Expressiveness = 0.5 -> half of emotion deltas
    p05 = apply_voice_tuning(orig, VoiceConfig(expressiveness=0.5), provider_name="sarvam")
    assert abs(p05.pitch_multiplier - 1.10) < 1e-3
    assert abs(p05.rate_multiplier - 1.08) < 1e-3

    # Expressiveness = 1.0 -> full emotion effect
    p1 = apply_voice_tuning(orig, VoiceConfig(expressiveness=1.0), provider_name="sarvam")
    assert abs(p1.pitch_multiplier - 1.20) < 1e-3
    assert abs(p1.rate_multiplier - 1.16) < 1e-3

    # Original plan must remain completely unmodified
    assert orig.pitch_multiplier == 1.20
    assert orig.rate_multiplier == 1.16
    assert "voice_tuning" not in orig.details


def test_apply_voice_tuning_composition_clamping_and_neutral():
    orig = _sample_plan("angry", pitch=1.25, rate=1.20, vol=1.20)
    extreme = VoiceConfig(pitch_offset=0.5, speed_multiplier=2.0, expressiveness=1.0, pause_scale=1.5)

    sarvam_tuned = apply_voice_tuning(orig, extreme, provider_name="sarvam")
    assert sarvam_tuned.pitch_multiplier == 1.34  # clamped to sarvam max
    assert sarvam_tuned.rate_multiplier == 2.0
    assert sarvam_tuned.details["voice_tuning"]["pause_applied"] is False

    macos_tuned = apply_voice_tuning(orig, extreme, provider_name="macos_native")
    assert macos_tuned.pitch_multiplier == 1.40
    assert macos_tuned.rate_multiplier == 1.71

    neutral = _sample_plan("neutral", pitch=1.0, rate=1.0, vol=1.0)
    neutral_tuned = apply_voice_tuning(neutral, VoiceConfig(pitch_offset=0.1, speed_multiplier=0.9, expressiveness=0.5))
    assert neutral_tuned.emotion == "neutral"
    assert abs(neutral_tuned.pitch_multiplier - 1.10) < 1e-3
    assert abs(neutral_tuned.rate_multiplier - 0.90) < 1e-3


# =========================================================================
# 4. Provider Compatibility & Fallback Tests
# =========================================================================

def test_provider_speaker_and_accent_selection_safely_handles_unsupported():
    sarvam = SarvamTTSProvider(api_key="test-key")
    # Valid speaker override
    assert sarvam._select_speaker("en", "female", "angry", VoiceConfig(voice_id="sophia_en_conversational")) == "sophia_en_conversational"
    # Invalid speaker safely falls back
    assert sarvam._select_speaker("en", "female", "angry", VoiceConfig(voice_id="nonexistent_speaker")) == "zarina_en_conversation"
    # Expressiveness 0 uses neutral persona
    assert sarvam._select_speaker("hi", "female", "angry", VoiceConfig(expressiveness=0.0)) == "kavya_hi_conversational"

    edge = EdgeTTSProvider()
    assert edge._select_voice("en", "female", VoiceConfig(accent="en-GB")) == "en-GB-SoniaNeural"
    assert edge._select_voice("en", "male", VoiceConfig(accent="invalid-accent")) in EdgeTTSProvider.all_known_voices()

    mac = MacOSTTSProvider()
    assert mac._select_voice("en", "male", VoiceConfig(accent="en-GB")) == "Daniel"
    assert mac._select_voice("en", "female", VoiceConfig(voice_id="BadVoice")) == "Samantha"


def test_tts_orchestrator_backward_compat_and_fallback():
    import io
    import numpy as np
    import soundfile as sf

    tts = EmotionPreservingTTS(primary_engine="sarvam")
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
    fake_wav = buf.getvalue()
    fallback_result = TTSResult(
        audio_bytes=fake_wav,
        audio_format="wav",
        sample_rate=16000,
        duration_seconds=1.0,
        voice_used="Samantha",
        latency_ms=10.0,
        model_name="macos_say_Samantha",
        emotion_applied="happy",
        details={},
    )

    with patch.object(tts.sarvam_provider, "synthesize", side_effect=RuntimeError("Sarvam down")), \
         patch.object(tts.edge_provider, "synthesize", side_effect=RuntimeError("Edge unavailable")), \
         patch.object(tts.macos_provider, "synthesize", return_value=fallback_result) as mock_mac:
        # Call WITHOUT voice_config (backward compat)
        res1 = tts.synthesize("Hello", "en")
        assert res1.audio_bytes == fake_wav
        assert res1.details["fallback_used"] is True

        # Call WITH voice_config (Mode A auto fallback)
        vc = VoiceConfig(provider="auto", speed_multiplier=1.1, expressiveness=0.5)
        res2 = tts.synthesize("Hello", "en", preservation_plan=_sample_plan("happy"), voice_config=vc)
        assert res2.audio_bytes == fake_wav
        passed_plan = mock_mac.call_args.kwargs["preservation_plan"]
        assert abs(passed_plan.rate_multiplier - (1.0 + 0.16 * 0.5) * 1.1) < 1e-2


# =========================================================================
# 5. WebSocket Integration & Session Isolation Tests
# =========================================================================

def _pcm16_speech(duration_sec: float = 0.4, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    return ((0.4 * np.sin(2 * np.pi * 300.0 * t)) * 32767.0).astype(np.int16).tobytes()


def _fake_result(txt: str = "Hi"):
    return SimpleNamespace(
        request_id="r1",
        source_language="en",
        target_language="hi",
        source_transcript=txt,
        translated_text="नमस्ते",
        asr_status="success",
        ser_status="success",
        ser_model_id="iemocap",
        ser_model_provider="iemocap",
        asr_confidence=0.95,
        detected_emotion="neutral",
        emotion_confidence=0.8,
        emotion_probabilities={"neutral": 0.8, "happy": 0.2, "sad": 0.0, "angry": 0.0},
        native_emotion_scores={"neutral": 0.8},
        valence=0.5,
        arousal=0.4,
        dominance=0.5,
        gating_weight_z=0.5,
        preservation_plan={"emotion": "neutral", "pitch_multiplier": 1.0, "rate_multiplier": 1.0},
        expressive_synthesis_supported=True,
        emotional_fidelity_status="ok",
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
        latency=SimpleNamespace(asr_ms=10.0, ser_ms=10.0, nmt_ms=10.0, tts_ms=10.0, feature_extraction_ms=5.0, total_pipeline_ms=45.0),
    )


def test_websocket_voice_config_accepted_isolated_and_invalid_handled():
    captured_configs = []

    def fake_process(*args, **kwargs):
        captured_configs.append(kwargs.get("voice_config"))
        return _fake_result(f"Utterance {len(captured_configs)}")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=fake_process):
        # Session 1 with custom voice_config
        with client.websocket_connect("/ws/live-translate") as ws1:
            # Invalid config first -> recoverable error, session stays alive
            ws1.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-vc-1",
                "source_lang": "en",
                "target_lang": "hi",
                "voice_config": {"speed_multiplier": 99.0},
            }))
            err = ws1.receive_json()
            assert err["error_code"] == "INVALID_VOICE_CONFIG"
            assert err["recoverable"] is True
            err_alias = ws1.receive_json()
            assert err_alias["type"] == "processing_error"

            # Valid config
            ws1.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-vc-1",
                "source_lang": "en",
                "target_lang": "hi",
                "voice_config": {"pitch_offset": 0.2, "speed_multiplier": 1.15, "expressiveness": 0.5},
            }))
            assert ws1.receive_json()["type"] == "session_acknowledged"
            ws1.send_bytes(_pcm16_speech(0.35))
            ws1.send_text(json.dumps({"action": "flush"}))
            for _ in range(10):
                if ws1.receive_json()["type"] == "translation_chunk":
                    break

        # Session 2 WITHOUT voice_config -> must not inherit Session 1's config
        with client.websocket_connect("/ws/live-translate") as ws2:
            ws2.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-vc-2",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws2.receive_json()["type"] == "session_acknowledged"
            ws2.send_bytes(_pcm16_speech(0.35))
            ws2.send_text(json.dumps({"action": "flush"}))
            for _ in range(10):
                if ws2.receive_json()["type"] == "translation_chunk":
                    break

    assert len(captured_configs) == 2
    assert captured_configs[0] is not None
    assert captured_configs[0].pitch_offset == 0.2
    assert captured_configs[0].speed_multiplier == 1.15
    assert captured_configs[1] is None
