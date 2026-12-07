"""
Structured Voice Configuration & Provider Capability Schemas (Phase 24B.1).
=========================================================================
Supports Default Mode (Adaptive Voice & Accent Tuning) for Hindi <-> English
without modifying existing emotion-preservation or SER pipelines.
"""

from typing import Dict, List, Literal, Optional, Any
from pydantic import BaseModel, Field, field_validator


VoiceMode = Literal["default"]
VoiceProviderName = Literal["auto", "sarvam", "edge_tts", "macos_native"]
SupportedVoiceLanguage = Literal["hi", "en"]


class VoiceConfig(BaseModel):
    """
    Validated user voice & accent customization settings for Default Mode.
    All fields have safe defaults so omitted configurations preserve legacy behavior.
    """

    mode: VoiceMode = Field("default", description="Voice synthesis mode ('default' only in Phase 24B.1)")
    provider: VoiceProviderName = Field(
        "auto",
        description="Preferred TTS provider ('auto', 'sarvam', 'edge_tts', 'macos_native')"
    )
    language: Optional[SupportedVoiceLanguage] = Field(
        None,
        description="Optional target language override ('hi' or 'en')"
    )
    accent: Optional[str] = Field(
        None,
        max_length=32,
        description="Provider-supported accent/locale identifier (e.g. 'en-IN', 'en-US', 'en-GB', 'hi-IN')"
    )
    voice_id: Optional[str] = Field(
        None,
        max_length=80,
        description="Provider-specific voice or speaker persona identifier"
    )
    pitch_offset: float = Field(
        0.0,
        ge=-0.5,
        le=0.5,
        description="Relative pitch adjustment (-0.5 to +0.5)"
    )
    speed_multiplier: float = Field(
        1.0,
        ge=0.5,
        le=2.0,
        description="Speaking-rate multiplier (0.5 to 2.0)"
    )
    expressiveness: float = Field(
        1.0,
        ge=0.0,
        le=1.0,
        description="Emotion prosody intensity scale (0.0=neutral, 1.0=full emotion effect)"
    )
    pause_scale: float = Field(
        1.0,
        ge=0.5,
        le=2.0,
        description="Pause duration scaling where supported by the active provider (0.5 to 2.0)"
    )

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language(cls, v: Any) -> Optional[str]:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        if not isinstance(v, str):
            raise ValueError("language must be a string ('hi' or 'en')")
        cleaned = v.strip().lower().replace("_", "-")
        primary = cleaned.split("-")[0]
        if primary in ("hi", "hin", "hindi"):
            return "hi"
        if primary in ("en", "eng", "english"):
            return "en"
        raise ValueError(f"Unsupported voice language '{v}'. Supported languages: 'hi', 'en'.")

    @field_validator("accent", "voice_id", mode="before")
    @classmethod
    def _strip_empty_strings(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("must be a string")
        stripped = v.strip()
        return stripped or None


class ProviderParameterLimits(BaseModel):
    pitch_range: List[float] = Field(default_factory=lambda: [-0.5, 0.5])
    speed_range: List[float] = Field(default_factory=lambda: [0.5, 2.0])
    expressiveness_range: List[float] = Field(default_factory=lambda: [0.0, 1.0])
    pause_range: Optional[List[float]] = None


class TTSProviderCapabilitiesSchema(BaseModel):
    provider: str
    display_name: str
    available: bool
    is_default: bool = False
    supported_languages: List[str]
    accents: Dict[str, List[str]]
    voices: Dict[str, List[str]]
    supports_pitch: bool
    supports_speed: bool
    supports_expressiveness: bool
    supports_pause_control: bool
    parameter_limits: ProviderParameterLimits
    notes: Optional[str] = None


class VoiceCapabilitiesResponse(BaseModel):
    default_provider: str
    supported_languages: List[str]
    providers: Dict[str, TTSProviderCapabilitiesSchema]
