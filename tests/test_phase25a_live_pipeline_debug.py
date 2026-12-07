from unittest.mock import MagicMock, patch
import numpy as np

from backend.app.models.asr import WhisperASRModel
from backend.app.models.base import ASRResult
from backend.app.services.pipeline import LiveTranslationPipeline


def test_whisper_asr_does_not_pass_incompatible_transformers_kwargs():
    asr = WhisperASRModel()
    asr._is_loaded = True
    asr._ensure_loaded = MagicMock()

    captured_kwargs = {}

    def fake_pipeline(inputs, **kwargs):
        captured_kwargs.update(kwargs.get("generate_kwargs", {}))
        return {"text": "Hello world"}

    asr.pipeline = fake_pipeline
    speech = (np.sin(np.linspace(0, 300 * 2 * np.pi, 16000)) * 0.2).astype(np.float32)
    res = asr.transcribe(speech, 16000, language="en")

    assert res.text == "Hello world"
    assert "condition_on_previous_text" not in captured_kwargs
    assert "no_speech_threshold" not in captured_kwargs
    assert "compression_ratio_threshold" not in captured_kwargs


def test_pipeline_skips_ser_when_asr_returns_empty_or_fails():
    pipe = LiveTranslationPipeline()
    speech = (np.sin(np.linspace(0, 300 * 2 * np.pi, 16000)) * 0.2).astype(np.float32)

    empty_asr = ASRResult(
        text="",
        language="en",
        confidence=None,
        latency_ms=10.0,
        model_name="openai/whisper-tiny",
        is_demo=False,
        details={"status": "transcription_error", "error": "simulated failure"},
    )

    with patch.object(pipe, "_run_asr_safe", return_value=(empty_asr, "failed", None, "ASR failed")), \
         patch.object(pipe, "_run_ser_safe") as mock_ser:
        res = pipe.process_audio(speech, sample_rate=16000, forced_source_lang="en", forced_target_lang="hi")
        assert res.source_transcript == ""
        assert res.translated_text == ""
        assert not mock_ser.called
