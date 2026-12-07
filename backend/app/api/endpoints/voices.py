"""
TTS Voice Capabilities Endpoint (Phase 24B.1).
==============================================
Exposes accurate, live-verified TTS provider capabilities, supported languages,
accents, voices, and parameter limits without exposing secrets or breaking /api/v1/capabilities.
"""

from fastapi import APIRouter

from backend.app.config import (
    SARVAM_API_KEY,
    TTS_ENGINE,
    MACOS_VOICE_HI_FEMALE,
    MACOS_VOICE_HI_MALE,
    MACOS_VOICE_EN_FEMALE,
    MACOS_VOICE_EN_MALE,
)
from backend.app.models.tts_sarvam import SarvamTTSProvider
from backend.app.models.tts_edge import EdgeTTSProvider
from backend.app.models.tts_macos import MacOSTTSProvider
from backend.app.schemas.voice import (
    ProviderParameterLimits,
    TTSProviderCapabilitiesSchema,
    VoiceCapabilitiesResponse,
)

router = APIRouter()


@router.get(
    "/capabilities",
    response_model=VoiceCapabilitiesResponse,
    summary="TTS Voice & Accent Capabilities",
)
async def get_voice_capabilities():
    """Returns verified TTS provider capabilities, accents, voices, and safe parameter ranges."""
    edge_probe = EdgeTTSProvider()
    macos_probe = MacOSTTSProvider()

    sarvam_hi_voices = sorted(
        set(SarvamTTSProvider.SPEAKER_PERSONAS["hi"]["female"].values())
        | set(SarvamTTSProvider.SPEAKER_PERSONAS["hi"]["male"].values())
    )
    sarvam_en_voices = sorted(
        set(SarvamTTSProvider.SPEAKER_PERSONAS["en"]["female"].values())
        | set(SarvamTTSProvider.SPEAKER_PERSONAS["en"]["male"].values())
    )

    edge_hi_voices = sorted(set(EdgeTTSProvider.ACCENT_VOICES["hi-IN"].values()))
    edge_en_voices = sorted(
        {
            v
            for acc, gmap in EdgeTTSProvider.ACCENT_VOICES.items()
            if acc.startswith("en")
            for v in gmap.values()
        }
    )

    providers = {
        "sarvam": TTSProviderCapabilitiesSchema(
            provider="sarvam",
            display_name="Sarvam AI (Bulbul)",
            available=bool(SARVAM_API_KEY),
            is_default=(TTS_ENGINE == "sarvam"),
            supported_languages=["hi", "en"],
            accents={"hi": ["hi-IN"], "en": ["en-IN"]},
            voices={"hi": sarvam_hi_voices, "en": sarvam_en_voices},
            supports_pitch=True,
            supports_speed=True,
            supports_expressiveness=True,
            supports_pause_control=False,
            parameter_limits=ProviderParameterLimits(
                pitch_range=[-0.5, 0.5],
                speed_range=[0.5, 2.0],
                expressiveness_range=[0.0, 1.0],
                pause_range=None,
            ),
            notes="Supports Hindi (hi-IN) and Indian English (en-IN) with emotion personas.",
        ),
        "edge_tts": TTSProviderCapabilitiesSchema(
            provider="edge_tts",
            display_name="Microsoft Edge-TTS",
            available=bool(edge_probe._is_available),
            is_default=(TTS_ENGINE in ("edge_tts", "edge")),
            supported_languages=["hi", "en"],
            accents={"hi": ["hi-IN"], "en": ["en-IN", "en-US", "en-GB", "en-AU"]},
            voices={"hi": edge_hi_voices, "en": edge_en_voices},
            supports_pitch=True,
            supports_speed=True,
            supports_expressiveness=True,
            supports_pause_control=False,
            parameter_limits=ProviderParameterLimits(
                pitch_range=[-0.5, 0.5],
                speed_range=[0.5, 2.0],
                expressiveness_range=[0.0, 1.0],
                pause_range=None,
            ),
            notes="Multi-accent English (en-IN, en-US, en-GB, en-AU) and Hindi (hi-IN) when edge_tts is installed.",
        ),
        "macos_native": TTSProviderCapabilitiesSchema(
            provider="macos_native",
            display_name="macOS Native Speech (say)",
            available=bool(macos_probe._has_native),
            is_default=(TTS_ENGINE not in ("sarvam", "edge_tts", "edge")),
            supported_languages=["hi", "en"],
            accents={"hi": ["hi-IN"], "en": ["en-US", "en-GB", "en-IN"]},
            voices={
                "hi": [MACOS_VOICE_HI_FEMALE, MACOS_VOICE_HI_MALE],
                "en": [MACOS_VOICE_EN_FEMALE, MACOS_VOICE_EN_MALE, MACOS_VOICE_HI_MALE],
            },
            supports_pitch=True,
            supports_speed=True,
            supports_expressiveness=False,
            supports_pause_control=False,
            parameter_limits=ProviderParameterLimits(
                pitch_range=[-0.3, 0.3],
                speed_range=[0.57, 1.71],
                expressiveness_range=[0.0, 1.0],
                pause_range=None,
            ),
            notes="Offline local fallback; fixed acoustic units with heuristic pitch/WPM adjustment.",
        ),
    }

    return VoiceCapabilitiesResponse(
        default_provider=TTS_ENGINE,
        supported_languages=["hi", "en"],
        providers=providers,
    )
