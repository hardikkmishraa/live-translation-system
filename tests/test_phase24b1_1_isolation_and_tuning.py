"""
Phase 24B.1.1: Voice Configuration Regression & WebSocket Isolation Audit Tests
=============================================================================
Deterministic, mocked tests verifying:
  1. Mocked equivalent of test_websocket_live_flush_and_ordered_segment (no live network/MPS).
  2. Two concurrent WebSocket sessions with independent VoiceConfigs (no leakage, cancel isolation, session_start reset).
  3. Emotion tuning correctness (no mutation, no double-application through pipeline -> tts).
  4. Full provider fallback chain (Sarvam -> Edge-TTS -> macOS) with voice_config.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app.api.endpoints import websocket as ws_module
from backend.app.main import app
from backend.app.models.base import EmotionPreservationPlan, SERResult, TTSResult
from backend.app.models.emotion_preservation import LatentDepthEmotionPreserver, apply_voice_tuning
from backend.app.models.tts import EmotionPreservingTTS
from backend.app.schemas.voice import VoiceConfig
from backend.app.services.pipeline import LiveTranslationPipeline

client = TestClient(app)


def _pcm16_speech(duration_sec: float = 0.5, freq: float = 300.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    return ((0.4 * np.sin(2 * np.pi * freq * t)) * 32767.0).astype(np.int16).tobytes()


def _fake_pipeline_result(transcript: str, translated: str):
    return SimpleNamespace(
        request_id="req-24b11",
        source_language="en",
        target_language="hi",
        source_transcript=transcript,
        translated_text=translated,
        asr_status="success",
        ser_status="success",
        ser_model_id="iemocap-wav2vec2-xlsr-4class",
        ser_model_provider="iemocap",
        asr_confidence=0.95,
        detected_emotion="happy",
        emotion_confidence=0.82,
        emotion_probabilities={"happy": 0.82, "neutral": 0.18, "sad": 0.0, "angry": 0.0},
        native_emotion_scores={"happy": 0.82},
        valence=0.8,
        arousal=0.7,
        dominance=0.6,
        gating_weight_z=0.65,
        preservation_plan={"emotion": "happy", "pitch_multiplier": 1.15, "rate_multiplier": 1.12},
        expressive_synthesis_supported=True,
        emotional_fidelity_status="ok",
        speaker_similarity_retained=False,
        synthesis_voice_used="amit_hi_conversational",
        detected_speaker_gender="male",
        gender_confidence=0.9,
        language_limitation_warning=None,
        audio_url=None,
        audio_filename=None,
        audio_base64=None,
        speech_detected=True,
        diagnostic_details={"nmt_details": {"status": "success"}},
        latency=SimpleNamespace(
            asr_ms=10.0,
            ser_ms=10.0,
            nmt_ms=10.0,
            tts_ms=10.0,
            feature_extraction_ms=5.0,
            total_pipeline_ms=45.0,
        ),
    )


def test_deterministic_mocked_live_flush_and_ordered_segment():
    """Deterministic mocked equivalent of test_websocket_live_flush_and_ordered_segment."""
    with patch.object(
        ws_module.pipeline,
        "process_audio",
        return_value=_fake_pipeline_result("Thank you very much", "बहुत बहुत धन्यवाद"),
    ), patch.object(ws_module.model_lifecycle, "get_asr") as mock_get_asr:
        mock_get_asr.return_value.transcribe.return_value = SimpleNamespace(
            text="Thank you", language="en", confidence=0.9
        )
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-mocked-flush",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws.receive_json()["type"] == "session_acknowledged"

            ws.send_bytes(_pcm16_speech(1.0))
            ws.send_text(json.dumps({"action": "flush"}))

            types = []
            for _ in range(10):
                msg = ws.receive_json()
                types.append(msg["type"])
                if msg["type"] == "translation_chunk":
                    assert msg["segment_id"] == 1
                    assert msg["source_transcript"] == "Thank you very much"
                    break
            assert "final_transcript" in types
            assert "translation_chunk" in types


def test_concurrent_websocket_sessions_voice_config_isolation():
    """Two concurrent sessions keep independent VoiceConfigs; cancel & restart do not leak."""
    seen_by_session = {}

    def record_process(*args, **kwargs):
        # Differentiate sessions by audio frequency/length or call order via a tag in voice_config
        vc = kwargs.get("voice_config")
        tag = vc.voice_id if vc else "default"
        seen_by_session.setdefault(tag, []).append(vc)
        return _fake_pipeline_result(f"Text for {tag}", f"अनुवाद {tag}")

    with patch.object(ws_module.pipeline, "process_audio", side_effect=record_process):
        with client.websocket_connect("/ws/live-translate") as ws1, \
             client.websocket_connect("/ws/live-translate") as ws2:

            # Configure Session 1
            ws1.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-iso-1",
                "source_lang": "en",
                "target_lang": "hi",
                "voice_config": {
                    "provider": "sarvam",
                    "voice_id": "sophia_en_conversational",
                    "pitch_offset": 0.3,
                    "speed_multiplier": 1.25,
                    "expressiveness": 0.8,
                },
            }))
            assert ws1.receive_json()["type"] == "session_acknowledged"

            # Configure Session 2 concurrently with different VoiceConfig
            ws2.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-iso-2",
                "source_lang": "en",
                "target_lang": "hi",
                "voice_config": {
                    "provider": "sarvam",
                    "voice_id": "aditya_hi_conversational",
                    "pitch_offset": -0.2,
                    "speed_multiplier": 0.85,
                    "expressiveness": 0.0,
                },
            }))
            assert ws2.receive_json()["type"] == "session_acknowledged"

            # Interleave flushes
            ws1.send_bytes(_pcm16_speech(0.4))
            ws1.send_text(json.dumps({"action": "flush"}))
            for _ in range(10):
                if ws1.receive_json()["type"] == "translation_chunk":
                    break

            # Cancel on ws1 must NOT affect ws2
            ws1.send_text(json.dumps({"action": "cancel"}))
            assert ws1.receive_json()["type"] == "cancelled"

            ws2.send_bytes(_pcm16_speech(0.4))
            ws2.send_text(json.dumps({"action": "flush"}))
            for _ in range(10):
                if ws2.receive_json()["type"] == "translation_chunk":
                    break

            # Restart ws1 WITHOUT voice_config -> must reset to None (default)
            ws1.send_text(json.dumps({
                "action": "session_start",
                "session_id": "sess-iso-1",
                "source_lang": "en",
                "target_lang": "hi",
            }))
            assert ws1.receive_json()["type"] == "session_acknowledged"
            ws1.send_bytes(_pcm16_speech(0.4))
            ws1.send_text(json.dumps({"action": "flush"}))
            for _ in range(10):
                if ws1.receive_json()["type"] == "translation_chunk":
                    break

    assert len(seen_by_session["sophia_en_conversational"]) == 1
    assert seen_by_session["sophia_en_conversational"][0].pitch_offset == 0.3
    assert len(seen_by_session["aditya_hi_conversational"]) == 1
    assert seen_by_session["aditya_hi_conversational"][0].expressiveness == 0.0
    assert len(seen_by_session["default"]) == 1
    assert seen_by_session["default"][0] is None


def test_no_double_application_of_voice_tuning_through_pipeline():
    """Verify pipeline + tts.synthesize applies pitch/speed tuning exactly once and leaves base plan unmutated."""
    preserver = LatentDepthEmotionPreserver()
    ser = SERResult(
        top_emotion="happy",
        probabilities={"happy": 0.9, "neutral": 0.1, "sad": 0.0, "angry": 0.0},
        valence=0.8,
        arousal=0.7,
        dominance=0.6,
        latency_ms=10.0,
        model_name="iemocap",
        is_demo=False,
        details={"confidence": 0.9},
    )
    base_plan = preserver.compute_preservation_plan(ser, target_lang="en", speaker_gender="female")
    orig_pitch = base_plan.pitch_multiplier
    orig_rate = base_plan.rate_multiplier

    vc = VoiceConfig(provider="sarvam", pitch_offset=0.1, speed_multiplier=1.1, expressiveness=0.5)
    tts = EmotionPreservingTTS(primary_engine="sarvam")
    fake_wav = b"RIFF" + b"\x00" * 100

    with patch.object(
        tts.sarvam_provider,
        "synthesize",
        return_value=TTSResult(fake_wav, "wav", 16000, 1.0, "amelia", 10.0, "bulbul", "happy"),
    ) as mock_sarvam:
        tts.synthesize("Hello", "en", preservation_plan=base_plan, speaker_gender="female", voice_config=vc)

    passed_plan = mock_sarvam.call_args.kwargs["preservation_plan"]
    expected_pitch = round(1.0 + (orig_pitch - 1.0) * 0.5 + 0.1, 3)
    expected_rate = round((1.0 + (orig_rate - 1.0) * 0.5) * 1.1, 3)
    assert abs(passed_plan.pitch_multiplier - expected_pitch) < 1e-3
    assert abs(passed_plan.rate_multiplier - expected_rate) < 1e-3
    # Original base_plan must be completely unmutated
    assert base_plan.pitch_multiplier == orig_pitch
    assert base_plan.rate_multiplier == orig_rate


def test_sarvam_to_edge_to_macos_fallback_preserves_voice_config():
    """Verify Sarvam -> Edge-TTS and Edge-TTS -> macOS fallbacks preserve voice_config safely (Mode A auto)."""
    import io
    import numpy as np
    import soundfile as sf

    tts = EmotionPreservingTTS(primary_engine="sarvam")
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
    fake_wav = buf.getvalue()
    plan = EmotionPreservationPlan("happy", 1.15, 1.10, 1.05, 0.7, True, "notes")
    vc = VoiceConfig(provider="auto", accent="en-GB", pitch_offset=0.1, speed_multiplier=1.1, expressiveness=1.0)

    # 1. Sarvam -> Edge-TTS fallback
    edge_res = TTSResult(fake_wav, "wav", 16000, 1.0, "en-GB-SoniaNeural", 10.0, "edge_tts", "happy", details={})
    with patch.object(tts.sarvam_provider, "synthesize", side_effect=RuntimeError("Sarvam 503")), \
         patch.object(tts.edge_provider, "synthesize", return_value=edge_res) as mock_edge:
        res = tts.synthesize("Hello", "en", preservation_plan=plan, voice_config=vc)
        assert res.voice_used == "en-GB-SoniaNeural"
        assert res.details["fallback_used"] is True
        assert mock_edge.call_args.kwargs["voice_config"].accent == "en-GB"

    # 2. Edge-TTS -> macOS fallback
    mac_res = TTSResult(fake_wav, "wav", 16000, 1.0, "Daniel", 10.0, "macos_say_Daniel", "happy", details={})
    with patch.object(tts.sarvam_provider, "synthesize", side_effect=RuntimeError("Sarvam 503")), \
         patch.object(tts.edge_provider, "synthesize", side_effect=RuntimeError("Edge unavailable")), \
         patch.object(tts.macos_provider, "synthesize", return_value=mac_res) as mock_mac:
        res2 = tts.synthesize("Hello", "en", preservation_plan=plan, voice_config=vc)
        assert res2.voice_used == "Daniel"
        assert res2.details["fallback_used"] is True
        assert mock_mac.call_args.kwargs["voice_config"].accent == "en-GB"
