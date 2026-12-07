"""
Sarvam AI Text-to-Speech Provider (bulbul:v4-flash).
=====================================================
Integrates Sarvam AI's low-latency neural TTS API with emotion prosody modulation
(pace, pitch, loudness, and expressive persona mapping).
"""

import base64
import json
import time
import uuid
from typing import Dict, Any, Optional
import httpx
import soundfile as sf
import numpy as np

from backend.app.config import (
    SARVAM_API_KEY,
    SARVAM_TTS_MODEL,
    TEMP_STORAGE_DIR,
    TTS_VOICE_HI_FEMALE,
    TTS_VOICE_HI_MALE,
    TTS_VOICE_EN_FEMALE,
    TTS_VOICE_EN_MALE,
    resolve_sarvam_api_key,
)
from backend.app.models.base import TTSResult, EmotionPreservationPlan, ModelHealthStatus
from backend.app.models.tts_base import BaseTTSProvider
from backend.app.services.sarvam_diagnostics import classify_sarvam_http_error
from backend.app.utils.logger import logger


class SarvamTTSProviderError(RuntimeError):
    """Structured, credential-safe error for Sarvam TTS failures."""

    def __init__(self, message: str, category: str = "provider_service_failure", status_code: Optional[int] = None):
        super().__init__(message)
        self.category = category
        self.status_code = status_code


class SarvamTTSProvider(BaseTTSProvider):
    """
    Production-grade Sarvam AI TTS client using the bulbul:v4-flash neural model.
    Supports Hindi ('hi-IN') and Indian English ('en-IN') with expressive prosodic modulation.
    """

    ENDPOINT = "https://api.sarvam.ai/text-to-speech"

    # Expressive persona mapping conditioned on emotion and detected speaker gender
    SPEAKER_PERSONAS = {
        "hi": {
            "female": {
                "happy": "simran_hi_social_excited",
                "sad": "roopa_hi_narration",
                "angry": "ritu_hi_reels",
                "neutral": "kavya_hi_conversational",
                "disgust": "ritu_hi_reels",
                "fear": "roopa_hi_narration",
                "surprise": "simran_hi_social_excited",
                "sarcastic": "ritu_hi_reels",
            },
            "male": {
                "happy": "amit_hi_conversational",
                "sad": "ratan_hi_documentary",
                "angry": "shubh_hi_stories_dramatic",
                "neutral": "aditya_hi_conversational",
                "disgust": "shubh_hi_stories_dramatic",
                "fear": "ratan_hi_documentary",
                "surprise": "amit_hi_conversational",
                "sarcastic": "shubh_hi_stories_dramatic",
            },
        },
        "en": {
            "female": {
                "happy": "sophia_en_conversational",
                "sad": "chandrika_en_stories",
                "angry": "zarina_en_conversation",
                "neutral": "amelia_en_conversational",
                "disgust": "zarina_en_conversation",
                "fear": "chandrika_en_stories",
                "surprise": "sophia_en_conversational",
                "sarcastic": "zarina_en_conversation",
            },
            "male": {
                "happy": "ashwin_en_sports_energetic",
                "sad": "rohan_en_recovery",
                "angry": "rustom_en_suspense",
                "neutral": "dev_en_conversational",
                "disgust": "rustom_en_suspense",
                "fear": "rohan_en_recovery",
                "surprise": "ashwin_en_sports_energetic",
                "sarcastic": "rustom_en_suspense",
            },
        },
    }

    BASELINE_SPEAKERS = {
        "kavya", "aditya", "simran", "dev", "amelia", "rohan", "ritu",
        "roopa", "amit", "ratan", "shubh", "sophia", "chandrika", "zarina",
        "ashwin", "rustom",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 12.0,
    ):
        self._explicit_api_key = api_key
        resolved_key, _ = resolve_sarvam_api_key()
        self.api_key = (api_key if api_key is not None else (resolved_key or SARVAM_API_KEY or "")).strip()
        self.model = model or SARVAM_TTS_MODEL
        self.timeout = timeout
        self.temp_dir = TEMP_STORAGE_DIR

    @classmethod
    def all_known_speakers(cls) -> set:
        speakers = set(cls.BASELINE_SPEAKERS)
        for lang_map in cls.SPEAKER_PERSONAS.values():
            for gender_map in lang_map.values():
                speakers.update(gender_map.values())
        return speakers

    def _select_speaker(
        self,
        lang_code: str,
        gender: str,
        emotion: str,
        voice_config: Optional[Any] = None,
    ) -> str:
        lang_key = "hi" if lang_code.startswith("hi") else "en"
        gender_key = "male" if gender == "male" else "female"

        requested_voice = getattr(voice_config, "voice_id", None) if voice_config else None
        if requested_voice:
            if requested_voice in self.all_known_speakers():
                return requested_voice
            logger.warning(
                f"[SarvamTTSProvider] Unknown voice_id '{requested_voice}'; falling back to emotion persona."
            )

        # If user sets expressiveness=0.0, keep neutral persona instead of expressive persona
        expr = getattr(voice_config, "expressiveness", 1.0) if voice_config else 1.0
        emotion_key = "neutral" if expr <= 0.0 else emotion.lower()

        # Fallback to configured default if persona mapping not found
        lang_dict = self.SPEAKER_PERSONAS.get(lang_key, {}).get(gender_key, {})
        speaker = lang_dict.get(emotion_key, lang_dict.get("neutral"))

        if not speaker:
            if lang_key == "hi":
                speaker = TTS_VOICE_HI_MALE if gender_key == "male" else TTS_VOICE_HI_FEMALE
            else:
                speaker = TTS_VOICE_EN_MALE if gender_key == "male" else TTS_VOICE_EN_FEMALE
        return speaker

    def synthesize(
        self,
        text: str,
        target_lang: str,
        preservation_plan: EmotionPreservationPlan,
        speaker_gender: Optional[str] = None,
        voice_config: Optional[Any] = None,
    ) -> TTSResult:
        t_start = time.perf_counter()
        clean_text = text.strip()

        if not self.api_key:
            raise SarvamTTSProviderError(
                "Sarvam API key is missing.",
                category="missing_key",
            )

        if not clean_text:
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            return TTSResult(
                audio_bytes=b"",
                audio_format="wav",
                sample_rate=16000,
                duration_seconds=0.0,
                voice_used="none",
                latency_ms=round(latency_ms, 2),
                model_name=self.model,
                emotion_applied=preservation_plan.emotion,
            )

        # Sarvam API limits input string to max 500 characters
        if len(clean_text) > 490:
            logger.warning(f"[SarvamTTSProvider] Text length {len(clean_text)} exceeds 490 chars. Truncating to avoid 400 rejection.")
            cut = clean_text[:490].rfind(" ")
            if cut > 200:
                clean_text = clean_text[:cut] + "..."
            else:
                clean_text = clean_text[:487] + "..."

        # Map target language code (Sarvam supports hi-IN and en-IN only)
        t_code = target_lang.lower().strip()
        is_hindi = t_code.startswith("hi") or t_code == "hin"
        sarvam_lang = "hi-IN" if is_hindi else "en-IN"

        requested_accent = getattr(voice_config, "accent", None) if voice_config else None
        if requested_accent and requested_accent.lower() != sarvam_lang.lower():
            logger.warning(
                f"[SarvamTTSProvider] Accent '{requested_accent}' is not supported by Sarvam; "
                f"using '{sarvam_lang}'."
            )

        # Determine gender and speaker persona
        gender = (speaker_gender or preservation_plan.detected_gender or "female").strip().lower()
        speaker = self._select_speaker(
            "hi" if is_hindi else "en",
            gender,
            preservation_plan.emotion,
            voice_config=voice_config,
        )

        # Acoustic parameter mapping
        # Sarvam bulbul v3 & v4 accepts pitch [-0.5, 0.5], pace [0.5, 2.0], loudness [0.5, 2.0]
        pace = float(np.clip(preservation_plan.rate_multiplier, 0.50, 2.00))
        # Map pitch_multiplier (e.g. 1.15) to additive offset in [-0.5, 0.5]
        pitch_offset = float(np.clip(round((preservation_plan.pitch_multiplier - 1.0) * 1.5, 2), -0.5, 0.5))
        loudness = float(np.clip(preservation_plan.volume_multiplier, 0.50, 2.00))

        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "inputs": [clean_text],
            "target_language_code": sarvam_lang,
            "speaker": speaker,
            "pitch": pitch_offset,
            "pace": pace,
            "loudness": loudness,
            "speech_sample_rate": 16000,
            "enable_preprocessing": True,
            "model": self.model,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.ENDPOINT, headers=headers, json=payload)

            # Bounded single retry for 429 or 503 transient errors; NEVER retry 401/403/402
            active_model = self.model
            if response.status_code == 503 and "bulbul:v4-flash" in self.model:
                logger.warning("[SarvamTTSProvider] bulbul:v4-flash 503 unavailable; retrying with bulbul:v3 fallback")
                fallback_model = "bulbul:v3"
                if is_hindi:
                    fallback_speaker = "kavya" if gender == "female" else "aditya"
                else:
                    fallback_speaker = "simran" if gender == "female" else "dev"
                payload["model"] = fallback_model
                payload["speaker"] = fallback_speaker
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(self.ENDPOINT, headers=headers, json=payload)
                if response.status_code == 200:
                    speaker = fallback_speaker
                    active_model = fallback_model
            elif response.status_code in (429, 500, 502, 504):
                time.sleep(0.35)
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(self.ENDPOINT, headers=headers, json=payload)

            if response.status_code != 200:
                category = classify_sarvam_http_error(response.status_code, response.text)
                if response.status_code in (401, 403):
                    msg = f"Sarvam authentication failed (HTTP {response.status_code})."
                elif response.status_code == 402 or category == "permission_or_subscription_issue":
                    msg = f"Sarvam subscription or quota issue (HTTP {response.status_code})."
                elif response.status_code == 429:
                    msg = "Sarvam TTS rate limit exceeded (HTTP 429)."
                else:
                    msg = f"Sarvam TTS service error (HTTP {response.status_code})."
                raise SarvamTTSProviderError(msg, category=category, status_code=response.status_code)

            try:
                data = response.json()
            except Exception as json_err:
                raise SarvamTTSProviderError(
                    "Sarvam TTS returned malformed JSON.",
                    category="malformed_response",
                ) from json_err

            audios = data.get("audios", []) if isinstance(data, dict) else []
            if not audios or not audios[0]:
                raise SarvamTTSProviderError(
                    "Sarvam TTS API returned an empty audio list.",
                    category="empty_audio",
                )

            audio_bytes = base64.b64decode(audios[0])
            if len(audio_bytes) < 44:
                raise SarvamTTSProviderError(
                    "Sarvam TTS returned corrupt or empty audio bytes.",
                    category="empty_audio",
                )

            uid = uuid.uuid4().hex
            wav_out = self.temp_dir / f"tts_{uid}.wav"
            with open(wav_out, "wb") as f:
                f.write(audio_bytes)

            # Probe duration using soundfile
            try:
                info = sf.info(str(wav_out))
                duration_sec = info.duration
                sample_rate = info.samplerate
            except Exception:
                # Estimate for 16kHz 16-bit mono PCM (32,000 bytes/sec)
                duration_sec = max(0.1, (len(audio_bytes) - 44) / 32000.0)
                sample_rate = 16000

            latency_ms = (time.perf_counter() - t_start) * 1000.0

            return TTSResult(
                audio_bytes=audio_bytes,
                audio_format="wav",
                sample_rate=sample_rate,
                duration_seconds=round(duration_sec, 2),
                voice_used=preservation_plan.synthesis_voice_used or speaker,
                latency_ms=round(latency_ms, 2),
                model_name=f"sarvam_{active_model}_{speaker}",
                emotion_applied=preservation_plan.emotion,
                is_demo=False,
                details={
                    "provider": "sarvam",
                    "model": active_model,
                    "speaker": speaker,
                    "target_language_code": sarvam_lang,
                    "pace": pace,
                    "pitch_offset": pitch_offset,
                    "loudness": loudness,
                    "audio_filename": wav_out.name,
                    "download_ready": True,
                    "expressive_synthesis": True,
                }
            )
        except SarvamTTSProviderError:
            raise
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as net_err:
            logger.error(f"[SarvamTTSProvider] Network error: {type(net_err).__name__}")
            raise SarvamTTSProviderError(
                f"Sarvam TTS network/timeout error ({type(net_err).__name__}).",
                category="network_failure",
            ) from net_err
        except Exception as e:
            logger.error(f"[SarvamTTSProvider] Synthesis failed: {type(e).__name__}")
            raise SarvamTTSProviderError(
                f"Sarvam TTS synthesis failed ({type(e).__name__}).",
                category="provider_service_failure",
            ) from e

    def get_health(self) -> ModelHealthStatus:
        has_key = bool(self.api_key)
        return ModelHealthStatus(
            module="TTS (Sarvam bulbul:v4-flash)",
            model_name=f"sarvam/{self.model}",
            is_loaded=has_key,
            device="cloud_rest",
            status_message=(
                "Sarvam AI TTS API configured and ready."
                if has_key
                else "SARVAM_API_KEY is missing."
            ),
            details={
                "provider": "sarvam",
                "model": self.model,
                "endpoint": self.ENDPOINT,
                "has_api_key": has_key,
            }
        )
