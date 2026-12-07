import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.streaming_session import StreamingVADChunker


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
client = TestClient(app)


def _pcm16_tone(duration_s: float, amp: int = 12000, sr: int = 16000) -> bytes:
    n = int(round(duration_s * sr))
    t = np.linspace(0, duration_s, n, endpoint=False)
    samples = (np.sin(2 * np.pi * 320 * t) * amp).astype(np.int16)
    return samples.tobytes()


def _pcm16_silence(duration_s: float, sr: int = 16000) -> bytes:
    return np.zeros(int(round(duration_s * sr)), dtype=np.int16).tobytes()


def test_vad_sample_accurate_turn_detection_and_short_pause_tolerance():
    chunker = StreamingVADChunker(
        sample_rate=16000,
        silence_threshold_rms=0.008,
        min_speech_samples=4800,     # 300 ms
        silence_duration_ms=850.0,   # 850 ms
        max_buffer_samples=480000,   # 30 s
        pre_roll_samples=4000,       # 250 ms
    )

    # 1. Background noise / silence should not enter speech
    noise = (np.random.default_rng(42).normal(0, 0.002, 1600)).astype(np.float32)
    for _ in range(5):
        boundary, seg, meta = chunker.feed_chunk(noise)
        assert not boundary and seg is None and not meta["in_speech"]

    # 2. Speech onset + continuous speech (600 ms)
    voiced = (np.sin(np.linspace(0, 300 * 2 * np.pi, 3200)) * 0.25).astype(np.float32)
    for _ in range(3):
        boundary, seg, meta = chunker.feed_chunk(voiced)
        assert not boundary and meta["in_speech"]

    # 3. Short natural pause (300 ms < 850 ms) must NOT finalize the utterance
    sil_300ms = np.zeros(4800, dtype=np.float32)
    boundary, seg, meta = chunker.feed_chunk(sil_300ms)
    assert not boundary and seg is None and meta["in_speech"]

    # Resume speaking briefly, then pause 900 ms (> 850 ms) -> MUST finalize once
    boundary, seg, _ = chunker.feed_chunk(voiced)
    assert not boundary
    sil_900ms = np.zeros(14400, dtype=np.float32)
    boundary, seg, meta = chunker.feed_chunk(sil_900ms)
    assert boundary and seg is not None
    assert meta.get("boundary_reason") == "silence_trigger"
    assert len(seg) >= 4800


def test_vad_max_utterance_duration_30s_limit():
    chunker = StreamingVADChunker(
        sample_rate=16000,
        silence_threshold_rms=0.008,
        min_speech_samples=4800,
        silence_duration_ms=850.0,
        max_buffer_samples=16000 * 30,  # 30 seconds
    )
    # Feed 30.2 seconds of continuous speech in 1s chunks
    voiced_1s = (np.sin(np.linspace(0, 300 * 2 * np.pi, 16000)) * 0.2).astype(np.float32)
    triggered = False
    for _ in range(31):
        boundary, seg, meta = chunker.feed_chunk(voiced_1s)
        if boundary:
            triggered = True
            assert meta.get("boundary_reason") == "max_buffer_limit"
            assert seg is not None and len(seg) >= 16000 * 30
            break
    assert triggered


def test_websocket_automatic_turn_detection_without_manual_flush():
    import base64
    fake_b64 = base64.b64encode(b"RIFFturn").decode("ascii")

    for src, tgt, src_txt, tgt_txt in [
        ("hi", "en", "नमस्ते, आप कैसे हैं?", "Hello, how are you?"),
        ("en", "hi", "Good morning.", "सुप्रभात।"),
    ]:
        mock_res = SimpleNamespace(
            speech_detected=True,
            source_transcript=src_txt,
            translated_text=tgt_txt,
            source_language=src,
            target_language=tgt,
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
            audio_url="/api/v1/audio/turn_test.wav",
            audio_filename="turn_test.wav",
            latency=SimpleNamespace(asr_ms=5.0, ser_ms=5.0, nmt_ms=5.0, tts_ms=5.0, feature_extraction_ms=1.0, total_pipeline_ms=21.0),
        )

        with patch("backend.app.api.endpoints.websocket.pipeline.process_audio", return_value=mock_res):
            with client.websocket_connect("/ws/live-translate") as ws:
                ws.send_text(json.dumps({
                    "action": "session_start",
                    "session_id": f"auto_turn_{src}_{tgt}",
                    "source_lang": src,
                    "target_lang": tgt,
                }))
                assert ws.receive_json()["type"] == "session_acknowledged"

                # Send 600ms speech followed by 950ms silence WITHOUT sending flush/stop
                ws.send_bytes(_pcm16_tone(0.3))
                ws.send_bytes(_pcm16_tone(0.3))
                ws.send_bytes(_pcm16_silence(0.95))

                events = []
                for _ in range(15):
                    msg = ws.receive_json()
                    events.append(msg)
                    if msg.get("type") == "translation_chunk":
                        break

                types = [e.get("type") for e in events]
                assert "final_transcript" in types
                assert "audio_ready" in types
                assert "translation_chunk" in types
                chunks = [e for e in events if e.get("type") == "translation_chunk"]
                assert len(chunks) == 1
                assert chunks[0]["translated_text"] == tgt_txt


def test_conversation_state_machine_and_echo_suppression_in_node():
    cs_path = (FRONTEND_DIR / "js" / "conversation_state.js").as_posix()
    pq_path = (FRONTEND_DIR / "js" / "playback_queue.js").as_posix()
    audio_path = (FRONTEND_DIR / "js" / "audio.js").as_posix()

    script = f"""
    globalThis.URL = {{ createObjectURL: () => 'blob:mock/1', revokeObjectURL: () => {{}} }};
    globalThis.Blob = class MockBlob {{ constructor(p, o) {{ this.p = p; this.o = o; }} }};
    globalThis.Audio = class MockAudio {{
      play() {{
        setTimeout(() => this.onended && this.onended(), 10);
        return Promise.resolve();
      }}
      pause() {{}}
    }};

    const {{ ConversationState, ConversationStateMachine }} = await import('file://{cs_path}');
    const {{ ProgressivePlaybackQueue }} = await import('file://{pq_path}');
    const {{ AudioCaptureManager }} = await import('file://{audio_path}');

    const transitions = [];
    const sm = new ConversationStateMachine((next) => transitions.push(next));
    const mgr = new AudioCaptureManager();

    // Invalid transition IDLE -> SPEAKING must be rejected
    if (sm.transition(ConversationState.SPEAKING)) {{
      throw new Error('Invalid transition IDLE -> SPEAKING was allowed');
    }}

    // Valid turn lifecycle with echo suppression
    if (!sm.transition(ConversationState.LISTENING)) throw new Error('LISTENING failed');
    if (!sm.transition(ConversationState.SPEECH_DETECTED)) throw new Error('SPEECH_DETECTED failed');
    if (!sm.transition(ConversationState.SPEECH_FINALIZING)) throw new Error('SPEECH_FINALIZING failed');
    if (!sm.transition(ConversationState.PROCESSING)) throw new Error('PROCESSING failed');
    if (!sm.transition(ConversationState.TRANSLATION_READY)) throw new Error('TRANSLATION_READY failed');

    let playbackStarted = false;
    let playbackCompleted = false;
    const pq = new ProgressivePlaybackQueue({{
      autoPlay: true,
      onPlaybackStart: () => {{
        playbackStarted = true;
        mgr.setEchoSuppressed(true);
        sm.transition(ConversationState.SPEAKING);
      }},
      onPlaybackComplete: () => {{
        playbackCompleted = true;
        mgr.setEchoSuppressed(false);
        sm.transition(ConversationState.LISTENING);
      }},
    }});

    pq.setSession('s_turn', 1, true);
    pq.enqueueSegment(1, 'UklGRg==', true, {{ sessionId: 's_turn', generationId: 1 }});
    if (!playbackStarted || !mgr.isEchoSuppressed) {{
      throw new Error('Echo suppression must activate on playback start');
    }}

    await new Promise(r => setTimeout(r, 35));
    if (!playbackCompleted || mgr.isEchoSuppressed || sm.state !== ConversationState.LISTENING) {{
      throw new Error('Expected playback completion to disable echo suppression and return to LISTENING');
    }}

    console.log('TURN_SM_OK');
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "TURN_SM_OK" in proc.stdout
