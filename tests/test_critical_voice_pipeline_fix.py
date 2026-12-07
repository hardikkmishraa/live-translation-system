import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.asr import WhisperASRModel
from backend.app.services.streaming_session import StreamingVADChunker, TranscriptStabilizer


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
client = TestClient(app)


def test_audio_js_resampling_and_agc_in_node():
    audio_js_path = (FRONTEND_DIR / "js" / "audio.js").as_posix()
    script = f"""
    const {{ AudioCaptureManager }} = await import('file://{audio_js_path}');
    const mgr = new AudioCaptureManager();
    // 48kHz -> 16kHz downsampling of 4800 samples should yield 1600 samples
    const input48k = new Float32Array(4800);
    for (let i = 0; i < input48k.length; i++) {{
      input48k[i] = Math.sin(2 * Math.PI * 440 * (i / 48000)) * 0.5;
    }}
    const out16k = mgr._resampleTo16k(input48k, 48000);
    if (out16k.length !== 1600) {{
      throw new Error('Expected 1600 samples, got ' + out16k.length);
    }}
    const rms = Math.sqrt(out16k.reduce((acc, v) => acc + v * v, 0) / out16k.length);
    if (rms < 0.25 || rms > 0.45) {{
      throw new Error('Unexpected resampled RMS: ' + rms);
    }}
    console.log('AUDIO_JS_OK');
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "AUDIO_JS_OK" in proc.stdout

    audio_src = (FRONTEND_DIR / "js" / "audio.js").read_text(encoding="utf-8")
    assert "autoGainControl: false" in audio_src


def test_asr_rejects_silence_and_facebook_hallucination_preserves_legit_repetition():
    asr = WhisperASRModel()
    asr._is_loaded = True
    asr._ensure_loaded = MagicMock()

    # 1. Pure silence is rejected before Whisper
    silence = np.zeros(16000, dtype=np.float32)
    res_sil = asr.transcribe(silence, 16000, language="en")
    assert res_sil.text == ""
    assert res_sil.details["status"] == "silence_detected"

    # 2. Whisper hallucinating Facebook page phrase on low-level noise is filtered
    speech_like = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.04).astype(np.float32)
    asr.pipeline = MagicMock(return_value={"text": "You can also check out this app on your Facebook page."})
    res_hall = asr.transcribe(speech_like, 16000, language="en")
    assert res_hall.text == ""

    # 3. Degenerate 3+ word n-gram loop is filtered
    asr.pipeline = MagicMock(return_value={
        "text": "check out this app check out this app check out this app check out this app"
    })
    res_loop = asr.transcribe(speech_like, 16000, language="en")
    assert res_loop.text == ""

    # 4. Legitimate user repetition ("very very good" / "wait wait wait") is preserved
    asr.pipeline = MagicMock(return_value={"text": "This is very very good, please wait."})
    res_legit = asr.transcribe(speech_like, 16000, language="en")
    assert res_legit.text == "This is very very good, please wait."


def test_vad_chunker_clears_buffer_and_stabilizer_dedups_punctuation_jitter():
    chunker = StreamingVADChunker(silence_threshold_rms=0.01, silence_chunks_trigger=2, min_speech_samples=3200)
    # Silence only -> no boundary
    sil = np.zeros(1600, dtype=np.float32)
    for _ in range(4):
        boundary, seg, _ = chunker.feed_chunk(sil)
        assert not boundary and seg is None

    # Speech then silence -> emits segment and clears speech buffer
    voiced = (np.sin(np.linspace(0, 300 * 2 * np.pi, 2400)) * 0.2).astype(np.float32)
    chunker.feed_chunk(voiced)
    chunker.feed_chunk(voiced)
    chunker.feed_chunk(sil)
    boundary, seg, _ = chunker.feed_chunk(sil)
    assert boundary and seg is not None and len(seg) >= 3200
    assert chunker._speech_samples == 0

    # TranscriptStabilizer deduplicates punctuation-only differences on consecutive finals
    stab = TranscriptStabilizer()
    assert stab.filter_final("Hello world.") == "Hello world."
    assert stab.filter_final("hello world") is None
    assert stab.filter_final("How are you?") == "How are you?"


def test_websocket_pipeline_trace_logs_and_single_segment_emission(caplog):
    import base64
    buf_bytes = b"RIFFtest"
    fake_b64 = base64.b64encode(buf_bytes).decode("ascii")

    mock_result = SimpleNamespace(
        speech_detected=True,
        source_transcript="नमस्ते",
        translated_text="Hello there.",
        source_language="hi",
        target_language="en",
        asr_confidence=0.95,
        detected_emotion="neutral",
        ser_model_id="iemocap",
        ser_model_provider="iemocap",
        emotion_confidence=0.9,
        emotion_probabilities={"neutral": 0.9},
        native_emotion_scores={"neutral": 0.9},
        valence=0.5,
        arousal=0.5,
        dominance=0.5,
        gating_weight_z=0.5,
        preservation_plan={"emotion": "neutral"},
        expressive_synthesis_supported=True,
        emotional_fidelity_status="preserved",
        speaker_similarity_retained=False,
        synthesis_voice_used="Samantha",
        language_limitation_warning=None,
        diagnostic_details={"nmt_details": {"status": "success"}},
        audio_base64=fake_b64,
        audio_url="/api/v1/audio/trace_test.wav",
        audio_filename="trace_test.wav",
        latency=SimpleNamespace(asr_ms=5.0, ser_ms=5.0, nmt_ms=5.0, tts_ms=5.0, feature_extraction_ms=1.0, total_pipeline_ms=21.0),
    )

    with caplog.at_level(logging.INFO, logger="voiceaffect"), \
         patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=mock_result):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "trace_sess_01",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            ack = ws.receive_json()
            assert ack["type"] == "session_acknowledged"

            pcm = (np.sin(np.linspace(0, 440 * 2 * np.pi, 9600)) * 12000).astype(np.int16)
            ws.send_bytes(pcm.tobytes())
            ws.send_text(json.dumps({"action": "stop"}))

            chunks = []
            for _ in range(15):
                msg = ws.receive_json()
                if msg.get("type") == "translation_chunk":
                    chunks.append(msg)
                if msg.get("type") in ("translation_chunk", "session_closed"):
                    break

            assert len(chunks) == 1
            assert chunks[0]["translated_text"] == "Hello there."
            assert "[PipelineTrace]" in caplog.text
