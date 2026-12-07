from pathlib import Path
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def test_voice_studio_static_module_served():
    res = client.get("/static/js/voice_studio.js")
    assert res.status_code == 200
    assert "VoiceStudioController" in res.text
    assert "createDefaultVoiceConfig" in res.text


def test_voice_studio_html_controls_present():
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")

    expected_ids = [
        "btnToggleVoiceStudio",
        "voiceStudioPanel",
        "btnCloseVoiceStudio",
        "voiceStudioCapStatus",
        "btnRetryVoiceCaps",
        "btnVoiceModeDefault",
        "btnVoiceModeCustom",
        "voiceStudioLang",
        "voiceStudioProvider",
        "voiceStudioAccent",
        "voiceStudioVoice",
        "voiceStudioPitch",
        "voiceStudioSpeed",
        "voiceStudioExpressiveness",
        "voiceStudioPause",
        "voiceStudioPreviewText",
        "btnPreviewVoice",
        "btnStopPreviewVoice",
        "btnApplyVoiceConfig",
        "btnResetVoiceConfig",
        "voiceStudioSummaryBadge",
        "voiceStudioWorkspaceSummary",
    ]
    for elem_id in expected_ids:
        assert f'id="{elem_id}"' in html, f"Missing Voice Studio element id: {elem_id}"

    # Custom Cloned Voice must be disabled / marked Coming Soon in Phase 24B.2
    assert 'id="btnVoiceModeCustom"' in html
    assert "Coming Soon" in html


def test_voice_studio_js_client_integrations():
    api_js = (FRONTEND_DIR / "js" / "api.js").read_text(encoding="utf-8")
    assert "getVoiceCapabilities()" in api_js
    assert "/api/v1/voices/capabilities" in api_js
    assert "previewVoice(" in api_js
    assert "voice_config_json" in api_js
    assert "voice_config" in api_js

    ws_js = (FRONTEND_DIR / "js" / "websocket.js").read_text(encoding="utf-8")
    assert "voiceConfig = null" in ws_js
    assert "startPayload.voice_config = voiceConfig" in ws_js

    main_js = (FRONTEND_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert "VoiceStudioController" in main_js
    assert "voiceStudio.getActiveVoiceConfig()" in main_js


def test_voice_capabilities_and_preview_contract():
    caps_res = client.get("/api/v1/voices/capabilities")
    assert caps_res.status_code == 200
    caps = caps_res.json()
    assert "default_provider" in caps
    assert "providers" in caps
    assert "sarvam" in caps["providers"]

    # Verify identity text-translate preview path with voice_config
    mock_tts_result = MagicMock()
    mock_tts_result.audio_bytes = b"RIFFtest"
    mock_tts_result.expressive_synthesis_supported = True
    mock_tts_result.emotional_fidelity_status = "preserved"
    mock_tts_result.speaker_similarity_retained = False
    mock_tts_result.voice_used = "anushka"
    mock_tts_result.details = {"engine": "sarvam", "audio_filename": "preview_test.wav"}

    mock_nmt_res = MagicMock()
    mock_nmt_res.translated_text = "Hello! Preview test."
    mock_nmt_res.model_name = "sarvam-translate:v1"
    mock_nmt_res.details = {"status": "success"}

    with patch("backend.app.api.endpoints.translation.pipeline.nmt.translate", return_value=mock_nmt_res), \
         patch("backend.app.api.endpoints.translation.pipeline.tts.synthesize", return_value=mock_tts_result) as mock_synth:

        res = client.post(
            "/api/text-translate",
            json={
                "text": "Hello! Preview test.",
                "source_lang": "en",
                "target_lang": "en",
                "emotion": "neutral",
                "synthesize_speech": True,
                "voice_config": {
                    "mode": "default",
                    "provider": "sarvam",
                    "language": "en",
                    "accent": "en-IN",
                    "voice_id": "anushka",
                    "pitch_offset": 0.25,
                    "speed_multiplier": 1.1,
                    "expressiveness": 0.7,
                    "pause_scale": 1.0,
                },
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["translated_text"] == "Hello! Preview test."
        assert body["audio_url"] == "/api/v1/audio/preview_test.wav"
        assert body["audio_base64"] is not None
        assert body["synthesis_voice_used"] == "anushka"
        assert mock_synth.called
        assert mock_synth.call_args.kwargs.get("voice_config") is not None
