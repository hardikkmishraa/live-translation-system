import os
from pathlib import Path
from typing import Literal, List, Set, Tuple, Dict, Any
import torch
from dotenv import load_dotenv, dotenv_values

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = BASE_DIR / ".env"


def _normalize_secret_value(raw: str) -> str:
    """Trim surrounding whitespace and matching surrounding quotes from env values."""
    val = (raw or "").strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        val = val[1:-1].strip()
    return val


def resolve_sarvam_api_key() -> Tuple[str, str]:
    """
    Resolve SARVAM_API_KEY using documented precedence:
      1. Process/shell environment variable (if non-empty after normalization)
      2. Project-root .env file (BASE_DIR / '.env')
    Returns (normalized_key, source_label) without mutating shell env vars.
    """
    shell_raw = os.environ.get("SARVAM_API_KEY")
    if shell_raw is not None:
        normalized_shell = _normalize_secret_value(shell_raw)
        if normalized_shell:
            return normalized_shell, "environment"

    if ENV_FILE_PATH.is_file():
        env_map = dotenv_values(ENV_FILE_PATH)
        file_raw = env_map.get("SARVAM_API_KEY")
        if file_raw is not None:
            normalized_file = _normalize_secret_value(str(file_raw))
            if normalized_file:
                return normalized_file, ".env"

    return "", "missing"


def get_sarvam_key_diagnostics() -> Dict[str, Any]:
    """Return safe, non-secret metadata about SARVAM_API_KEY configuration."""
    key, source = resolve_sarvam_api_key()
    return {
        "configured": bool(key),
        "empty_after_normalization": not bool(key),
        "source": source,
        "env_file_exists": ENV_FILE_PATH.is_file(),
    }


load_dotenv(ENV_FILE_PATH, override=False)

DOCS_DIR = BASE_DIR / "docs"
TEMP_STORAGE_DIR = BASE_DIR / os.getenv("TEMP_STORAGE_DIR", "temp_storage")
TEMP_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Hardware Device Detection
def get_optimal_device() -> str:
    device_override = os.getenv("DEVICE", "").lower()
    if device_override in ["cpu", "cuda", "mps"]:
        return device_override
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"

DEVICE = get_optimal_device()

# Audio Settings
SAMPLE_RATE: int = int(os.getenv("SAMPLE_RATE", "16000"))
MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
MAX_DURATION_SECONDS: float = float(os.getenv("MAX_DURATION_SECONDS", "180.0"))
ALLOWED_AUDIO_EXTENSIONS: Set[str] = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4"}

# Model Identifiers
ASR_MODEL_ID: str = os.getenv("ASR_MODEL_ID", "openai/whisper-tiny")
SER_MODEL_ID: str = os.getenv("SER_MODEL_ID", "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition")
SER_MODEL_PROVIDER: str = os.getenv("SER_MODEL_PROVIDER", "router").lower()
SER_IEMOCAP_CHECKPOINT_DIR: Path = Path(os.getenv("SER_IEMOCAP_CHECKPOINT_DIR", str(BASE_DIR / "models/ser_iemocap")))
SER_HINDI_CHECKPOINT_DIR: Path = Path(os.getenv("SER_HINDI_CHECKPOINT_DIR", str(BASE_DIR / "models/ser_hindi")))
SER_RAVDESS_MODEL_ID: str = os.getenv("SER_RAVDESS_MODEL_ID", "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition")
# NMT Settings
# NMT_BACKEND: "sarvam" (default, Sarvam AI cloud API)
#            | "local"  (Helsinki-NLP MarianMT, fully offline, ~300 MB download)
NMT_BACKEND: str = os.getenv("NMT_BACKEND", "sarvam")

# Sarvam AI API key — required when NMT_BACKEND=sarvam.
# Resolved authoritatively from shell env > project-root .env. Never print or log.
SARVAM_API_KEY, SARVAM_API_KEY_SOURCE = resolve_sarvam_api_key()

# Local MarianMT model identifiers (used only when NMT_BACKEND=local)
NMT_HI_TO_EN_MODEL: str = os.getenv("NMT_HI_TO_EN_MODEL", "Helsinki-NLP/opus-mt-hi-en")
NMT_EN_TO_HI_MODEL: str = os.getenv("NMT_EN_TO_HI_MODEL", "Helsinki-NLP/opus-mt-en-hi")

# TTS Settings
TTS_ENGINE: str = os.getenv("TTS_ENGINE", "sarvam").lower()
SARVAM_TTS_MODEL: str = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash")

TTS_VOICE_HI_FEMALE: str = os.getenv("TTS_VOICE_HI_FEMALE", "kavya_hi_conversational")
TTS_VOICE_HI_MALE: str = os.getenv("TTS_VOICE_HI_MALE", "aditya_hi_conversational")
TTS_VOICE_EN_FEMALE: str = os.getenv("TTS_VOICE_EN_FEMALE", "amelia_en_conversational")
TTS_VOICE_EN_MALE: str = os.getenv("TTS_VOICE_EN_MALE", "dev_en_conversational")

# Edge-TTS voice defaults
EDGE_TTS_VOICE_HI_FEMALE: str = os.getenv("EDGE_TTS_VOICE_HI_FEMALE", "hi-IN-SwaraNeural")
EDGE_TTS_VOICE_HI_MALE: str = os.getenv("EDGE_TTS_VOICE_HI_MALE", "hi-IN-MadhurNeural")
EDGE_TTS_VOICE_EN_FEMALE: str = os.getenv("EDGE_TTS_VOICE_EN_FEMALE", "en-US-JennyNeural")
EDGE_TTS_VOICE_EN_MALE: str = os.getenv("EDGE_TTS_VOICE_EN_MALE", "en-US-GuyNeural")

# macOS native voice defaults (fallback)
MACOS_VOICE_HI_FEMALE: str = "Lekha"
MACOS_VOICE_HI_MALE: str = "Rishi"
MACOS_VOICE_EN_FEMALE: str = "Samantha"
MACOS_VOICE_EN_MALE: str = "Daniel"

# Backwards compatibility aliases
TTS_VOICE_HI: str = os.getenv("TTS_DEFAULT_VOICE_HI", TTS_VOICE_HI_FEMALE)
TTS_VOICE_EN: str = os.getenv("TTS_DEFAULT_VOICE_EN", TTS_VOICE_EN_FEMALE)

# Emotion Modulation & Gating Thresholds
ENABLE_EMOTION_GATING: bool = os.getenv("ENABLE_EMOTION_GATING", "True").lower() in ("true", "1")
VOICE_PITCH_MODULATION: bool = os.getenv("VOICE_PITCH_MODULATION", "True").lower() in ("true", "1")
VOICE_RATE_MODULATION: bool = os.getenv("VOICE_RATE_MODULATION", "True").lower() in ("true", "1")
TTS_CONFIDENCE_THRESHOLD: float = float(os.getenv("TTS_CONFIDENCE_THRESHOLD", "0.50"))
TTS_MIN_CONFIDENCE_THRESHOLD: float = float(os.getenv("TTS_MIN_CONFIDENCE_THRESHOLD", "0.35"))

# CORS Settings
CORS_ORIGINS: List[str] = [
    origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()
]

# Cleanup temp directory
def cleanup_temp_dir():
    try:
        for file in TEMP_STORAGE_DIR.glob("*"):
            if file.is_file():
                file.unlink(missing_ok=True)
    except Exception as e:
        print(f"Warning: Failed to clean temp storage: {e}")
