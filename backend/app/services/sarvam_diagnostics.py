"""
Safe Sarvam API Authentication & Connectivity Diagnostics (Phase 25C).
======================================================================
Verifies Sarvam TTS authentication using the exact configuration resolved by
`backend.app.config` without ever printing, returning, or logging credentials.
"""

from typing import Dict, Any
import httpx

from backend.app.config import (
    SARVAM_TTS_MODEL,
    get_sarvam_key_diagnostics,
    resolve_sarvam_api_key,
)
from backend.app.utils.logger import logger


SARVAM_TTS_ENDPOINT = "https://api.sarvam.ai/text-to-speech"


def classify_sarvam_http_error(status_code: int, body_text: str = "") -> str:
    """Classify HTTP status & sanitized body into a structured failure category."""
    lower = (body_text or "").lower()
    if status_code in (401, 403):
        if "invalid_api_key" in lower or "invalid" in lower or "missing" in lower:
            return "invalid_or_revoked_key"
        return "permission_or_subscription_issue"
    if status_code == 402 or "insufficient_quota" in lower or "no credits" in lower:
        return "permission_or_subscription_issue"
    if status_code == 429:
        return "rate_limit"
    if status_code in (400, 422):
        return "invalid_request_payload"
    if status_code == 404:
        return "incorrect_endpoint_or_header"
    if status_code >= 500:
        return "provider_service_failure"
    return "provider_service_failure"


def run_sarvam_auth_diagnostic(timeout: float = 8.0) -> Dict[str, Any]:
    """
    Make one minimal, controlled Sarvam TTS request using resolved backend config.
    Never logs or returns any credential value or header.
    """
    key_meta = get_sarvam_key_diagnostics()
    api_key, source = resolve_sarvam_api_key()

    if not api_key:
        logger.warning("[SarvamDiag] SARVAM_API_KEY is missing or empty after normalization.")
        return {
            "ok": False,
            "category": "missing_key",
            "status_code": None,
            "source": source,
            "configured": False,
            "message": "SARVAM_API_KEY is not configured.",
        }

    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": ["Hello."],
        "target_language_code": "en-IN",
        "speaker": "amelia_en_conversational",
        "speech_sample_rate": 16000,
        "model": SARVAM_TTS_MODEL,
    }

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(SARVAM_TTS_ENDPOINT, headers=headers, json=payload)

        if resp.status_code == 200:
            logger.info(f"[SarvamDiag] Authentication succeeded (source={source}, status=200).")
            return {
                "ok": True,
                "category": "authenticated",
                "status_code": 200,
                "source": source,
                "configured": True,
                "message": "Sarvam TTS authentication succeeded.",
            }

        category = classify_sarvam_http_error(resp.status_code, resp.text)
        logger.warning(
            f"[SarvamDiag] Authentication/service check failed: "
            f"source={source} status={resp.status_code} category={category}"
        )
        return {
            "ok": False,
            "category": category,
            "status_code": resp.status_code,
            "source": source,
            "configured": True,
            "message": f"Sarvam returned HTTP {resp.status_code} ({category}).",
        }
    except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as net_err:
        logger.warning(f"[SarvamDiag] Network error during check: {type(net_err).__name__}")
        return {
            "ok": False,
            "category": "network_failure",
            "status_code": None,
            "source": source,
            "configured": True,
            "message": f"Network failure reaching Sarvam API ({type(net_err).__name__}).",
        }
    except Exception as exc:
        logger.warning(f"[SarvamDiag] Unexpected diagnostic failure: {type(exc).__name__}")
        return {
            "ok": False,
            "category": "provider_service_failure",
            "status_code": None,
            "source": source,
            "configured": True,
            "message": f"Unexpected diagnostic failure ({type(exc).__name__}).",
        }


if __name__ == "__main__":
    import json
    print(json.dumps(run_sarvam_auth_diagnostic(), indent=2))
