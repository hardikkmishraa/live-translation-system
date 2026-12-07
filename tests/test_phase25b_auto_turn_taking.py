import base64
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app.main import app


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
client = TestClient(app)


def test_frontend_vad_controller_and_turn_manager_in_node():
    vad_path = (FRONTEND_DIR / "js" / "vad_controller.js").as_posix()
    tm_path = (FRONTEND_DIR / "js" / "turn_manager.js").as_posix()

    script = f"""
    const events = [];
    globalThis.document = {{ body: {{ dataset: {{}} }} }};
    globalThis.CustomEvent = class MockCustomEvent {{
      constructor(name, init) {{ this.type = name; this.detail = init?.detail; }}
    }};
    globalThis.window = {{
      dispatchEvent: (ev) => events.push(ev),
    }};

    const {{ VADController }} = await import('file://{vad_path}');
    const {{ TurnManager, VoiceState }} = await import('file://{tm_path}');

    let speechStarts = 0;
    let utteranceEnds = 0;
    let bargeIns = 0;

    const tm = new TurnManager({{
      onInterrupt: () => {{ bargeIns += 1; }},
    }});

    const vad = new VADController({{
      sampleRate: 16000,
      speechStartMs: 250,
      endpointingSilenceMs: 800,
      minUtteranceMs: 300,
      preRollMs: 300,
      onSpeechStart: ({{ utteranceId }}) => {{
        speechStarts += 1;
        tm.setState(VoiceState.USER_SPEAKING, {{ utteranceId }});
      }},
      onUtteranceEnd: ({{ utteranceId }}) => {{
        utteranceEnds += 1;
        tm.setState(VoiceState.PROCESSING, {{ utteranceId }});
      }},
      onBargeIn: ({{ utteranceId }}) => {{
        tm.handleBargeIn(utteranceId);
      }},
    }});

    tm.setState(VoiceState.LISTENING);
    if (globalThis.document.body.dataset.voiceState !== 'listening') {{
      throw new Error('Expected body.dataset.voiceState === listening');
    }}

    const frameSamples = 1600; // 100 ms @ 16kHz
    const speechFrame = new Float32Array(frameSamples).fill(0.2);
    const silenceFrame = new Float32Array(frameSamples).fill(0.0);

    // 1. Short blip (200ms < 250ms onset) -> zero speech_start, zero utterance_end
    vad.processFrame(speechFrame, 16000);
    vad.processFrame(speechFrame, 16000);
    vad.processFrame(silenceFrame, 16000);
    if (speechStarts !== 0 || utteranceEnds !== 0) {{
      throw new Error('Short 200ms blip should not trigger speech');
    }}

    // 2. Sustained speech (500ms) + 800ms silence -> exactly 1 speech_start & 1 utterance_end
    for (let i = 0; i < 5; i++) vad.processFrame(speechFrame, 16000);
    for (let i = 0; i < 8; i++) vad.processFrame(silenceFrame, 16000);
    if (speechStarts !== 1 || utteranceEnds !== 1) {{
      throw new Error(`Expected 1 start & 1 end, got ${{speechStarts}}/${{utteranceEnds}}`);
    }}
    if (globalThis.document.body.dataset.voiceState !== 'processing') {{
      throw new Error('Expected processing state after utterance_end');
    }}

    // 3. Speaking translation -> barge-in with loud speech (0.45 RMS for 300ms) -> interrupt
    tm.setState(VoiceState.SPEAKING_TRANSLATION);
    vad.setPlaybackSpeaking(true);
    const loudFrame = new Float32Array(frameSamples).fill(0.45);
    for (let i = 0; i < 3; i++) vad.processFrame(loudFrame, 16000);
    if (bargeIns !== 1 || globalThis.document.body.dataset.voiceState !== 'user_speaking') {{
      throw new Error(`Expected barge-in & user_speaking, got bargeIns=${{bargeIns}} state=${{globalThis.document.body.dataset.voiceState}}`);
    }}
    if (events.length < 4) {{
      throw new Error('Expected CustomEvent voiceaffect:statechange dispatches');
    }}

    console.log('PHASE25B_FRONTEND_OK');
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "PHASE25B_FRONTEND_OK" in proc.stdout


def test_websocket_utterance_end_and_interrupt_protocol():
    fake_b64 = base64.b64encode(b"RIFFp25b").decode("ascii")
    mock_res = SimpleNamespace(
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
        audio_url="/api/v1/audio/p25b.wav",
        audio_filename="p25b.wav",
        latency=SimpleNamespace(asr_ms=5.0, ser_ms=5.0, nmt_ms=5.0, tts_ms=5.0, feature_extraction_ms=1.0, total_pipeline_ms=21.0),
    )

    with patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=mock_res):
        with client.websocket_connect("/ws/live-translate") as ws:
            ws.send_text(json.dumps({
                "action": "session_start",
                "session_id": "p25b_proto_01",
                "source_lang": "hi",
                "target_lang": "en",
                "endpointing_silence_ms": 600,
            }))
            ack = ws.receive_json()
            assert ack["type"] == "session_acknowledged"
            gen1 = ack["generation_id"]

            # Send 0.4s speech + client utterance_end (no manual stop)
            pcm = (np.sin(np.linspace(0, 300 * 2 * np.pi, 6400)) * 12000).astype(np.int16)
            ws.send_bytes(pcm.tobytes())
            ws.send_text(json.dumps({"action": "utterance_end", "utterance_id": 1}))

            chunk = None
            for _ in range(12):
                msg = ws.receive_json()
                if msg.get("type") == "translation_chunk":
                    chunk = msg
                    break
            assert chunk is not None
            assert chunk["utterance_id"] == 1
            assert chunk["translated_text"] == "Hello there."

            # Test barge-in interrupt
            ws.send_text(json.dumps({"action": "interrupt", "utterance_id": 2}))
            cancelled = ws.receive_json()
            assert cancelled["type"] == "cancelled"
            assert cancelled["generation_id"] > gen1

            ws.send_text(json.dumps({"action": "session_end"}))
            closed = ws.receive_json()
            assert closed["type"] == "session_closed"
