import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.tts import EmotionPreservingTTS


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
client = TestClient(app)


def _make_fake_wav_bytes(duration_s: float = 0.2, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    samples = np.zeros(int(duration_s * sr), dtype=np.float32)
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_tts_provider_generates_valid_wav_for_en_and_hi():
    tts = EmotionPreservingTTS()
    for text, lang in [("Namaskar. How are you?", "en"), ("नमस्ते। आप कैसे हैं?", "hi")]:
        res = tts.synthesize(text, lang)
        assert res.audio_bytes is not None and len(res.audio_bytes) > 100
        assert res.audio_format == "wav"
        data, sr = sf.read(io.BytesIO(res.audio_bytes))
        assert sr == 16000
        assert len(data) > 0


def test_rest_text_translate_returns_audio_payload_both_directions():
    fake_wav = _make_fake_wav_bytes()
    mock_tts_res = MagicMock()
    mock_tts_res.audio_bytes = fake_wav
    mock_tts_res.expressive_synthesis_supported = True
    mock_tts_res.emotional_fidelity_status = "preserved"
    mock_tts_res.speaker_similarity_retained = False
    mock_tts_res.voice_used = "Samantha"
    mock_tts_res.details = {"engine": "macos_native", "audio_filename": "rest_test.wav"}

    for src, tgt, src_text, out_text in [
        ("hi", "en", "नमस्ते, आप कैसे हैं?", "Namaskar. How are you?"),
        ("en", "hi", "How are you?", "आप कैसे हैं?"),
    ]:
        mock_nmt_res = MagicMock()
        mock_nmt_res.translated_text = out_text
        mock_nmt_res.model_name = "sarvam-translate:v1"
        mock_nmt_res.details = {"status": "success"}

        with patch("backend.app.api.endpoints.translation.pipeline.nmt.translate", return_value=mock_nmt_res), \
             patch("backend.app.api.endpoints.translation.pipeline.tts.synthesize", return_value=mock_tts_res):
            res = client.post(
                "/api/text-translate",
                json={
                    "text": src_text,
                    "source_lang": src,
                    "target_lang": tgt,
                    "emotion": "neutral",
                    "synthesize_speech": True,
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["translated_text"] == out_text
            assert body["audio_base64"] is not None and len(body["audio_base64"]) > 10
            assert body["audio_url"] == "/api/v1/audio/rest_test.wav"


def test_websocket_session_generation_id_and_audio_ready_contract():
    fake_wav = _make_fake_wav_bytes()
    import base64
    fake_b64 = base64.b64encode(fake_wav).decode("ascii")

    mock_latency = SimpleNamespace(
        asr_ms=5.0,
        ser_ms=5.0,
        nmt_ms=5.0,
        tts_ms=5.0,
        feature_extraction_ms=1.0,
        total_pipeline_ms=21.0,
    )

    mock_result = SimpleNamespace(
        speech_detected=True,
        source_transcript="नमस्ते",
        translated_text="Namaskar. How are you?",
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
        preservation_plan={
            "emotion": "neutral",
            "pitch_multiplier": 1.0,
            "speaking_rate_multiplier": 1.0,
            "energy_multiplier": 1.0,
            "pause_scale": 1.0,
            "gating_weight_z": 0.5,
            "prosody_notes": "neutral",
        },
        expressive_synthesis_supported=True,
        emotional_fidelity_status="preserved",
        speaker_similarity_retained=False,
        synthesis_voice_used="Samantha",
        language_limitation_warning=None,
        diagnostic_details={"nmt_details": {"status": "success"}},
        audio_base64=fake_b64,
        audio_url="/api/v1/audio/ws_test.wav",
        audio_filename="ws_test.wav",
        latency=mock_latency,
    )

    with patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=mock_result):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "test_playback_fix",
                "source_lang": "hi",
                "target_lang": "en",
            }))
            ack = ws.receive_json()
            assert ack["type"] == "session_acknowledged"
            gen_id = ack["generation_id"]
            assert gen_id >= 1

            # Send 0.6s of non-silent PCM16 audio then stop to trigger flush
            pcm = (np.sin(np.linspace(0, 440 * 2 * np.pi, 9600)) * 12000).astype(np.int16)
            ws.send_bytes(pcm.tobytes())
            ws.send_text(json.dumps({"action": "stop"}))

            events = []
            for _ in range(15):
                msg = ws.receive_json()
                events.append(msg)
                if msg.get("type") in ("translation_chunk", "session_closed"):
                    break

            types = [e.get("type") for e in events]
            assert "audio_ready" in types
            assert "translation_chunk" in types
            audio_evt = next(e for e in events if e["type"] == "audio_ready")
            assert audio_evt["generation_id"] == gen_id
            assert audio_evt["audio_base64"] == fake_b64


def test_frontend_main_js_no_dead_session_branch():
    main_js = (FRONTEND_DIR / "js" / "main.js").read_text(encoding="utf-8")
    # Ensure playbackQueue.setSession is called directly on session_acknowledged / recording_started
    idx_first = main_js.index("if (msg.type === 'recording_started' || msg.type === 'session_acknowledged')")
    idx_set_session = main_js.index("playbackQueue.setSession(msg.session_id, msg.generation_id, true)")
    idx_next_branch = main_js.index("} else if (msg.type === 'audio_chunk_received')", idx_first)
    assert idx_first < idx_set_session < idx_next_branch
    assert "preserveSequence: true" in main_js
    assert "btnManualPlayAudio" in (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")


def test_playback_queue_js_behavior_in_node():
    pq_path = (FRONTEND_DIR / "js" / "playback_queue.js").as_posix()
    script = f"""
    const played = [];
    let shouldRejectAutoplay = false;
    let autoplayBlockedCount = 0;
    const revoked = [];

    globalThis.URL = {{
      createObjectURL: (b) => 'blob:mock/' + Math.random(),
      revokeObjectURL: (u) => revoked.push(u),
    }};
    globalThis.Blob = class MockBlob {{
      constructor(parts, opts) {{ this.parts = parts; this.type = opts?.type; }}
    }};
    globalThis.Audio = class MockAudio {{
      constructor() {{ this.paused = false; }}
      play() {{
        if (shouldRejectAutoplay) {{
          return Promise.reject(new Error('NotAllowedError'));
        }}
        played.push(this.src);
        setTimeout(() => this.onended && this.onended(), 5);
        return Promise.resolve();
      }}
      pause() {{ this.paused = true; }}
    }};

    const {{ ProgressivePlaybackQueue }} = await import('file://{pq_path}');
    const q = new ProgressivePlaybackQueue({{
      autoPlay: true,
      onAutoplayBlocked: () => {{ autoplayBlockedCount += 1; }},
    }});

    q.setSession('sess1', 1, true);
    const ok1 = q.enqueueSegment(1, 'UklGRg==', true, {{ sessionId: 'sess1', generationId: 1 }});
    if (!ok1) throw new Error('Expected segment 1 to enqueue');
    await new Promise(r => setTimeout(r, 25));
    if (played.length !== 1) throw new Error('Expected segment 1 to play, got ' + played.length);

    // Simulate Stop button preserving sequence before stop-flush segment 2 arrives
    q.stopAndClear({{ preserveSequence: true }});
    const ok2 = q.enqueueSegment(2, 'UklGRg==', true, {{ sessionId: 'sess1', generationId: 1 }});
    if (!ok2) throw new Error('Expected segment 2 after preserveSequence stopAndClear to enqueue');
    await new Promise(r => setTimeout(r, 25));
    if (played.length !== 2) throw new Error('Expected segment 2 to play immediately, got ' + played.length);

    // Simulate autoplay block callback
    shouldRejectAutoplay = true;
    q.enqueueSegment(3, 'UklGRg==', true, {{ sessionId: 'sess1', generationId: 1 }});
    await new Promise(r => setTimeout(r, 25));
    if (autoplayBlockedCount !== 1) throw new Error('Expected autoplayBlockedCount === 1');

    console.log('NODE_PQ_OK');
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "NODE_PQ_OK" in proc.stdout
