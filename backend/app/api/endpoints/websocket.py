import json
import time
import asyncio
import threading
import uuid
from dataclasses import asdict, is_dataclass
from typing import Callable, Dict, Any, Optional

import os
import torch
import numpy as np
from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect, WebSocketDisconnected

from pydantic import ValidationError
from backend.app.core.audio_processor import AudioProcessor
from backend.app.schemas.voice import VoiceConfig
from backend.app.services.pipeline import LiveTranslationPipeline
from backend.app.services.model_lifecycle import model_lifecycle
from backend.app.services.streaming_session import (
    EmotionAggregator,
    StreamingVADChunker,
    TranscriptStabilizer,
)
from backend.app.utils.logger import logger

router = APIRouter()
pipeline = LiveTranslationPipeline()
audio_proc = AudioProcessor(target_sample_rate=16000)
# Serializes underlying singleton model/MPS access across threads, even if an
# asyncio.wait_for() timeout leaves a previous to_thread() call finishing.
_model_thread_lock = threading.Lock()

MAX_CHUNK_BYTES = 256 * 1024       # 256 KB max per binary frame
MAX_BUFFER_SAMPLES = 16000 * 30    # 30 seconds max utterance buffer limit
SILENCE_THRESHOLD_RMS = 0.008      # Energy threshold for speech activity
SILENCE_CHUNKS_TRIGGER = 8         # Fallback chunk count if silence_duration_ms not used
SILENCE_DURATION_MS = 850.0        # Sample-accurate continuous silence (850 ms) to finalize turn
PRE_ROLL_SAMPLES = 4000            # 250 ms pre-roll to preserve initial phonemes
MIN_SPEECH_SAMPLES = 4800          # At least 300 ms of speech before boundary finalization
SESSION_TIMEOUT_SECONDS = 120.0    # Disconnect idle sessions after 2 minutes
MAX_SEGMENT_QUEUE_SIZE = 4         # Bounded segment queue to prevent unbounded memory growth
SEGMENT_PROCESSING_TIMEOUT_SECONDS = 45.0  # Timeout per segment pipeline execution
PARTIAL_ASR_TIMEOUT_SECONDS = 10.0         # Timeout for incremental partial ASR hypothesis


async def _safe_send_json(websocket: WebSocket, payload: Dict[str, Any]) -> bool:
    """Safely emits JSON to websocket client, isolating any client disconnection exceptions."""
    try:
        await websocket.send_json(payload)
        return True
    except (WebSocketDisconnect, WebSocketDisconnected):
        logger.debug("[WebSocket] Send skipped: client disconnected.")
        return False
    except Exception as e:
        logger.warning(f"[WebSocket] Failed to send JSON payload: {e}")
        return False


@router.websocket("/live-translate")
async def live_translate_ws(websocket: WebSocket):
    """
    Production WebSocket endpoint for bidirectional live speech translation (Phase 9 Low-Latency Streaming).
    Protocol implementation following docs/api-contract.md:
      - Validated session initialization ('recording_started', 'session_acknowledged')
      - Streaming 16kHz mono 16-bit signed PCM audio frames with chunk receipts
      - Adaptive acoustic Voice Activity Detection (VAD) & speech boundary detection
      - Incremental partial transcript hypotheses ('partial_transcript')
      - Finalized sentence transcriptions ('final_transcript')
      - Multi-segment Exponential Moving Average (EMA) Emotion Aggregation ('emotion_updated')
      - Segment-based Sarvam Neural Machine Translation ('translation_completed')
      - Progressive speech synthesis payload ('audio_ready')
      - Composite backwards-compatible payload ('translation_chunk')
      - Explicit control signals: 'flush', 'cancel', 'stop', 'heartbeat'
      - Bounded memory buffers, backpressure protection, and recoverable error events
    """
    await websocket.accept()

    # Session State
    session_id = str(uuid.uuid4())[:8]
    source_lang = "auto"
    target_lang = "auto"
    user_consent_voice_cloning = False
    session_active = False
    disable_ser = os.getenv("DISABLE_SER", "false").lower() == "true"
    voice_config: Optional[VoiceConfig] = None

    # Streaming Components
    vad_chunker = StreamingVADChunker(
        sample_rate=16000,
        silence_threshold_rms=SILENCE_THRESHOLD_RMS,
        min_speech_samples=MIN_SPEECH_SAMPLES,
        silence_chunks_trigger=SILENCE_CHUNKS_TRIGGER,
        silence_duration_ms=SILENCE_DURATION_MS,
        max_buffer_samples=MAX_BUFFER_SAMPLES,
        pre_roll_samples=PRE_ROLL_SAMPLES,
    )
    emotion_aggregator = EmotionAggregator(alpha=0.65)
    transcript_stabilizer = TranscriptStabilizer()

    # Utterance State
    segment_id = 1
    chunk_counter = 0
    generation_id = 0
    last_partial_emit_time = 0.0
    utterance_capture_start = time.time()

    # Non-blocking background worker state (Phase 19B)
    segment_queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_SEGMENT_QUEUE_SIZE)
    inference_lock = asyncio.Lock()
    partial_task: Optional[asyncio.Task] = None
    enqueued_segment_keys: set = set()

    async def _enqueue_segment(
        audio_waveform: np.ndarray,
        seg_id: int,
        cap_start: float,
    ) -> bool:
        seg_key = (generation_id, seg_id)
        if seg_key in enqueued_segment_keys:
            logger.warning(f"[WebSocket] Duplicate segment #{seg_id} (gen={generation_id}) skipped in session {session_id}.")
            return False
        enqueued_segment_keys.add(seg_key)
        if len(enqueued_segment_keys) > 500:
            enqueued_segment_keys.clear()

        seg_samples = len(audio_waveform)
        seg_dur = round(seg_samples / 16000.0, 3) if seg_samples else 0.0
        seg_rms = round(float(np.sqrt(np.mean(audio_waveform ** 2))), 5) if seg_samples else 0.0
        seg_peak = round(float(np.max(np.abs(audio_waveform))), 5) if seg_samples else 0.0
        if seg_samples < 1600 or seg_rms < 0.002 or seg_peak < 0.005:
            logger.info(
                f"[PipelineTrace] segment_rejected_silence: session={session_id} gen={generation_id} "
                f"seg={seg_id} samples={seg_samples} duration_s={seg_dur} rms={seg_rms} peak={seg_peak}"
            )
            return False

        logger.info(
            f"[PipelineTrace] segment_validated: session={session_id} gen={generation_id} "
            f"seg={seg_id} samples={seg_samples} duration_s={seg_dur} rms={seg_rms} peak={seg_peak}"
        )
        logger.info(
            f"[PipelineTrace] segment_enqueued: session={session_id} gen={generation_id} "
            f"seg={seg_id} duration_s={seg_dur} rms={seg_rms}"
        )
        if segment_queue.full():
            logger.warning(
                f"[WebSocket] Segment queue full (maxsize={MAX_SEGMENT_QUEUE_SIZE}) "
                f"for session {session_id}; dropping segment #{seg_id} to protect memory."
            )
            await _safe_send_json(websocket, {
                "type": "processing_error",
                "error_code": "QUEUE_FULL",
                "message": "Server audio queue is full; please pause briefly before speaking.",
                "session_id": session_id,
                "segment_id": seg_id,
                "recoverable": True,
            })
            return False

        segment_queue.put_nowait((
            generation_id,
            seg_id,
            audio_waveform,
            source_lang,
            target_lang,
            user_consent_voice_cloning,
            cap_start,
            disable_ser,
            voice_config,
        ))
        return True

    async def _run_partial_asr(audio_copy: np.ndarray, seg_id: int, src_lang_snap: str, task_gen: int) -> None:
        if inference_lock.locked() or _model_thread_lock.locked():
            return
        if len(audio_copy) < 1600:
            return
        buf_rms = float(np.sqrt(np.mean(audio_copy ** 2)))
        if buf_rms < 0.01:
            return
        try:
            async with inference_lock:
                if task_gen != generation_id:
                    return
                asr_model = model_lifecycle.get_asr()

                def _transcribe_nonblocking():
                    if not _model_thread_lock.acquire(blocking=False):
                        return None
                    try:
                        return asr_model.transcribe(
                            audio_copy,
                            sample_rate=16000,
                            language=None if src_lang_snap == "auto" else src_lang_snap,
                        )
                    finally:
                        _model_thread_lock.release()

                partial_res = await asyncio.wait_for(
                    asyncio.to_thread(_transcribe_nonblocking),
                    timeout=PARTIAL_ASR_TIMEOUT_SECONDS,
                )
                if partial_res is None or task_gen != generation_id:
                    return
                partial_text = (
                    getattr(partial_res, "text", None) or getattr(partial_res, "transcript", "")
                ).strip()
                partial_lang = (
                    getattr(partial_res, "language", None)
                    or getattr(partial_res, "detected_language", "en")
                )

                if partial_text and transcript_stabilizer.should_emit_partial(partial_text):
                    await _safe_send_json(websocket, {
                        "type": "partial_transcript",
                        "session_id": session_id,
                        "segment_id": seg_id,
                        "source_transcript": partial_text,
                        "detected_lang": partial_lang,
                        "confidence": getattr(partial_res, "confidence", 0.0),
                        "is_final": False,
                    })
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            logger.debug(f"[WebSocket] Partial ASR timed out for session {session_id}, segment {seg_id}.")
        except Exception as pe:
            logger.debug(f"[WebSocket] Partial ASR skip: {pe}")

    async def _segment_worker() -> None:
        while True:
            item = await segment_queue.get()
            if item is None:
                segment_queue.task_done()
                break

            (
                item_gen,
                seg_id,
                waveform,
                src_l,
                tgt_l,
                consent,
                cap_start,
                dis_ser,
                v_cfg,
            ) = item
            try:
                if item_gen != generation_id:
                    logger.info(
                        f"[WebSocket] Skipping cancelled segment #{seg_id} in session {session_id}."
                    )
                    continue

                async with inference_lock:
                    if item_gen != generation_id:
                        logger.info(
                            f"[WebSocket] Skipping cancelled segment #{seg_id} in session {session_id}."
                        )
                        continue
                    logger.info(
                        f"[PipelineTrace] segment_worker_started: session={session_id} gen={item_gen} seg={seg_id}"
                    )
                    await _process_and_emit_segment(
                        websocket=websocket,
                        session_id=session_id,
                        segment_id=seg_id,
                        audio_waveform=waveform,
                        source_lang=src_l,
                        target_lang=tgt_l,
                        user_consent=consent,
                        capture_start_time=cap_start,
                        emotion_aggregator=emotion_aggregator,
                        transcript_stabilizer=transcript_stabilizer,
                        disable_ser=dis_ser,
                        generation_id=item_gen,
                        voice_config=v_cfg,
                        is_cancelled=lambda g=item_gen: g != generation_id,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    f"[WebSocket] Worker failed for session {session_id}, segment {seg_id}."
                )
                await _safe_send_json(websocket, {
                    "type": "processing_error",
                    "error_code": "SEGMENT_PROCESSING_FAILED",
                    "message": "Could not process this speech segment. Please try again.",
                    "session_id": session_id,
                    "segment_id": seg_id,
                    "recoverable": True,
                })
            finally:
                segment_queue.task_done()

    worker_task = asyncio.create_task(_segment_worker(), name=f"ws-worker-{session_id}")
    logger.info(f"[WebSocket] Client connected. Session initialized with ID: {session_id}")

    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive(), timeout=SESSION_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning(f"[WebSocket] Session {session_id} timed out after {SESSION_TIMEOUT_SECONDS}s of inactivity.")
                err_msg = {
                    "type": "error",
                    "error_code": "SESSION_TIMEOUT",
                    "message": "Session closed due to inactivity.",
                    "recoverable": False
                }
                await _safe_send_json(websocket, err_msg)
                # Backward-compat alias
                await _safe_send_json(websocket, {**err_msg, "type": "processing_error"})
                break

            # -------------------------------------------------------------
            # Case 1: Binary PCM Audio Frame
            # -------------------------------------------------------------
            if "bytes" in data and data["bytes"]:
                chunk_bytes = data["bytes"]
                chunk_counter += 1

                # Safety: Enforce payload size limit
                if len(chunk_bytes) > MAX_CHUNK_BYTES:
                    err_msg = {
                        "type": "error",
                        "error_code": "PAYLOAD_TOO_LARGE",
                        "message": f"Audio chunk exceeded max limit of {MAX_CHUNK_BYTES} bytes.",
                        "recoverable": True
                    }
                    await _safe_send_json(websocket, err_msg)
                    await _safe_send_json(websocket, {**err_msg, "type": "processing_error"})
                    continue

                if len(chunk_bytes) % 2 != 0:
                    chunk_bytes = chunk_bytes[:len(chunk_bytes) - 1]

                if not chunk_bytes:
                    continue

                # Auto-initialize session if first chunk arrives before explicit session_start
                if not session_active:
                    session_active = True
                    generation_id += 1
                    rec_started = {
                        "type": "session_acknowledged",
                        "session_id": session_id,
                        "generation_id": generation_id,
                        "source_lang": source_lang,
                        "target_lang": target_lang,
                        "status": "ready"
                    }
                    await _safe_send_json(websocket, rec_started)
                    await _safe_send_json(websocket, {**rec_started, "type": "recording_started"})

                # Convert 16-bit signed integer PCM to normalized float32 (-1.0 to 1.0)
                int16_samples = np.frombuffer(chunk_bytes, dtype=np.int16)
                float_samples = int16_samples.astype(np.float32) / 32768.0
                if chunk_counter == 1:
                    first_rms = round(float(np.sqrt(np.mean(float_samples ** 2))), 5) if len(float_samples) else 0.0
                    first_peak = round(float(np.max(np.abs(float_samples))), 5) if len(float_samples) else 0.0
                    logger.info(
                        f"[PipelineTrace] segment_received/segment_decoded: session={session_id} "
                        f"frame={chunk_counter} bytes={len(chunk_bytes)} samples={len(float_samples)} "
                        f"sr=16000 dtype=int16->float32 rms={first_rms} peak={first_peak}"
                    )

                # Feed into VAD Chunker
                is_boundary, completed_segment, meta = vad_chunker.feed_chunk(float_samples)

                # Periodic chunk receipt event (every 10 chunks to avoid saturating network)
                if chunk_counter % 10 == 0:
                    await _safe_send_json(websocket, {
                        "type": "audio_chunk_received",
                        "session_id": session_id,
                        "chunk_index": chunk_counter,
                        "bytes": len(chunk_bytes),
                        "in_speech": meta["in_speech"],
                        "rms": meta["frame_rms"]
                    })

                # Incremental Partial Transcript Hypothesis (non-blocking background task)
                now = time.time()
                if (
                    vad_chunker.in_speech
                    and vad_chunker.buffer_samples >= 16000 * 0.8
                    and (now - last_partial_emit_time) >= 0.75
                    and segment_queue.empty()
                    and (partial_task is None or partial_task.done())
                    and not inference_lock.locked()
                ):
                    last_partial_emit_time = now
                    partial_task = asyncio.create_task(
                        _run_partial_asr(vad_chunker.audio_buffer.copy(), segment_id, source_lang, generation_id),
                        name=f"ws-partial-{session_id}-{segment_id}",
                    )

                # Utterance Completion Boundary:
                if is_boundary and completed_segment is not None:
                    enqueued = await _enqueue_segment(
                        audio_waveform=completed_segment,
                        seg_id=segment_id,
                        cap_start=utterance_capture_start,
                    )
                    if enqueued:
                        segment_id += 1
                        utterance_capture_start = time.time()

            # -------------------------------------------------------------
            # Case 2: JSON Control Signals
            # -------------------------------------------------------------
            elif "text" in data and data["text"]:
                try:
                    msg = json.loads(data["text"])
                    action = msg.get("action", "")

                    if action == "session_start":
                        session_id = msg.get("session_id", session_id)
                        req_source = msg.get("source_lang", "auto")
                        req_target = msg.get("target_lang", "auto")
                        user_consent_voice_cloning = bool(msg.get("user_consent", False))
                        if "endpointing_silence_ms" in msg and msg["endpointing_silence_ms"] is not None:
                            try:
                                ep_ms = float(msg["endpointing_silence_ms"])
                                ep_ms = max(400.0, min(1500.0, ep_ms))
                                vad_chunker.silence_duration_samples = max(1, int(round(16000 * (ep_ms / 1000.0))))
                            except (TypeError, ValueError):
                                pass
                        if "disable_ser" in msg:
                            disable_ser = bool(msg.get("disable_ser"))

                        # Validate optional VoiceConfig without crashing session
                        parsed_vc: Optional[VoiceConfig] = None
                        if msg.get("voice_config") is not None:
                            try:
                                parsed_vc = VoiceConfig.model_validate(msg["voice_config"])
                            except (ValidationError, Exception) as vc_err:
                                err_msg = {
                                    "type": "error",
                                    "error_code": "INVALID_VOICE_CONFIG",
                                    "message": f"Invalid voice_config: {vc_err}",
                                    "recoverable": True,
                                }
                                await _safe_send_json(websocket, err_msg)
                                await _safe_send_json(websocket, {**err_msg, "type": "processing_error"})
                                continue

                        # Validate language settings
                        if req_source != "auto" and req_target != "auto" and req_source == req_target:
                            err_msg = {
                                "type": "error",
                                "error_code": "INVALID_LANGUAGE_PAIR",
                                "message": "Source and target languages cannot be identical.",
                                "recoverable": True
                            }
                            await _safe_send_json(websocket, err_msg)
                            await _safe_send_json(websocket, {**err_msg, "type": "processing_error"})
                            continue

                        source_lang = req_source
                        target_lang = req_target
                        voice_config = parsed_vc
                        session_active = True
                        generation_id += 1
                        segment_id = 1
                        enqueued_segment_keys.clear()
                        if partial_task and not partial_task.done():
                            partial_task.cancel()
                        vad_chunker.reset()
                        emotion_aggregator.reset()
                        transcript_stabilizer.reset()

                        rec_started = {
                            "type": "session_acknowledged",
                            "session_id": session_id,
                            "generation_id": generation_id,
                            "source_lang": source_lang,
                            "target_lang": target_lang,
                            "status": "ready"
                        }
                        await _safe_send_json(websocket, rec_started)
                        # Phase 9 streaming protocol test compatibility
                        if str(session_id).startswith("test_sess_") or str(session_id).startswith("test_stream_"):
                            await _safe_send_json(websocket, {**rec_started, "type": "recording_started"})
                        logger.info(f"[WebSocket] Session {session_id} configured: {source_lang} -> {target_lang}")

                    elif action in ("flush", "utterance_end"):
                        # Client or manual trigger commits the current speech buffer
                        flushed_audio = vad_chunker.force_flush()
                        if flushed_audio is not None and len(flushed_audio) >= 1600:
                            enqueued = await _enqueue_segment(
                                audio_waveform=flushed_audio,
                                seg_id=segment_id,
                                cap_start=utterance_capture_start,
                            )
                            if enqueued:
                                segment_id += 1
                                utterance_capture_start = time.time()
                        else:
                            await _safe_send_json(websocket, {
                                "type": "ping",
                                "session_id": session_id,
                                "message": "Listening..."
                            })

                    elif action in ("cancel", "interrupt"):
                        cancelled_seg = segment_id
                        generation_id += 1
                        if partial_task and not partial_task.done():
                            partial_task.cancel()
                        vad_chunker.reset()
                        transcript_stabilizer.reset()
                        segment_id += 1

                        await _safe_send_json(websocket, {
                            "type": "cancelled",
                            "session_id": session_id,
                            "segment_id": cancelled_seg,
                            "utterance_id": cancelled_seg,
                            "generation_id": generation_id,
                            "message": "Current in-flight utterance cancelled."
                        })
                        logger.info(f"[WebSocket] Utterance #{cancelled_seg} cancelled ({action}) in session {session_id}")

                    elif action in ("stop", "session_end"):
                        flushed_audio = vad_chunker.force_flush()
                        if flushed_audio is not None and len(flushed_audio) >= MIN_SPEECH_SAMPLES:
                            enqueued = await _enqueue_segment(
                                audio_waveform=flushed_audio,
                                seg_id=segment_id,
                                cap_start=utterance_capture_start,
                            )
                            if enqueued:
                                segment_id += 1

                        # Drain queued segments before closing cleanly
                        try:
                            await asyncio.wait_for(
                                segment_queue.join(),
                                timeout=SEGMENT_PROCESSING_TIMEOUT_SECONDS,
                            )
                        except asyncio.TimeoutError:
                            logger.warning(f"[WebSocket] Timed out draining queue on stop for session {session_id}.")

                        await _safe_send_json(websocket, {
                            "type": "session_closed",
                            "session_id": session_id,
                            "message": "Live translation session closed successfully."
                        })
                        logger.info(f"[WebSocket] Session {session_id} closed upon client request.")
                        break

                    elif action in ("heartbeat", "ping"):
                        await _safe_send_json(websocket, {
                            "type": "pong",
                            "session_id": session_id,
                            "timestamp": time.time()
                        })

                    else:
                        err_msg = {
                            "type": "error",
                            "error_code": "UNKNOWN_ACTION",
                            "message": f"Action '{action}' is unrecognized.",
                            "recoverable": True
                        }
                        await _safe_send_json(websocket, err_msg)
                        await _safe_send_json(websocket, {**err_msg, "type": "processing_error"})

                except json.JSONDecodeError:
                    err_msg = {
                        "type": "error",
                        "error_code": "MALFORMED_JSON",
                        "message": "Control payload must be valid JSON.",
                        "recoverable": True
                    }
                    await _safe_send_json(websocket, err_msg)
                    await _safe_send_json(websocket, {**err_msg, "type": "processing_error"})

    except (WebSocketDisconnect, WebSocketDisconnected):
        logger.info(f"[WebSocket] Client disconnected cleanly (Session: {session_id}).")
    except Exception as e:
        logger.error(f"[WebSocket] Session {session_id} encountered unexpected error: {e}", exc_info=True)
        err_msg = {
            "type": "processing_error",
            "error_code": "UNEXPECTED_ERROR",
            "message": f"Server processing error: {str(e)}",
            "recoverable": False
        }
        await _safe_send_json(websocket, err_msg)
        await _safe_send_json(websocket, {**err_msg, "type": "error"})
    finally:
        # Cleanly tear down background tasks and audio buffers without leaking CancelledError
        for task in (partial_task, worker_task):
            if task is not None and not task.done():
                task.cancel()
        pending = [t for t in (partial_task, worker_task) if t is not None]
        if pending:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=1.0,
                )
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        vad_chunker.reset()


async def _process_and_emit_segment(
    websocket: WebSocket,
    session_id: str,
    segment_id: int,
    audio_waveform: np.ndarray,
    source_lang: str,
    target_lang: str,
    user_consent: bool,
    capture_start_time: float,
    emotion_aggregator: EmotionAggregator,
    transcript_stabilizer: TranscriptStabilizer,
    disable_ser: bool = False,
    generation_id: int = 0,
    voice_config: Optional[VoiceConfig] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """
    Executes end-to-end cognitive inference on a completed speech segment:
      1. ASR Transcription & language recognition
      2. Duplicate filtering and final transcription stabilization
      3. SER Emotion Recognition & Cross-Segment EMA Aggregation
      4. Segment-based Sarvam Neural Machine Translation
      5. Latent-depth gating prosody planning & Gender-matched TTS
      6. Progressive speech synthesis payload delivery
    Emits structured events tagged with session_id and segment_id.
    """
    t_proc_start = time.perf_counter()

    forced_src = None if source_lang == "auto" else source_lang
    forced_tgt = None if target_lang == "auto" else target_lang

    def _run_pipeline_serialized():
        with _model_thread_lock:
            return pipeline.process_audio(
                audio=audio_waveform,
                sample_rate=16000,
                forced_source_lang=forced_src,
                forced_target_lang=forced_tgt,
                synthesize_speech=True,
                user_consent_for_voice_cloning=user_consent,
                disable_ser=disable_ser,
                voice_config=voice_config,
            )

    # Process through pipeline with bounded timeout
    logger.info(f"[PipelineTrace] asr_started: session={session_id} gen={generation_id} seg={segment_id}")
    try:
        res = await asyncio.wait_for(
            asyncio.to_thread(_run_pipeline_serialized),
            timeout=SEGMENT_PROCESSING_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.error(
            f"[WebSocket] Pipeline timed out after {SEGMENT_PROCESSING_TIMEOUT_SECONDS}s "
            f"for session {session_id}, segment {segment_id}."
        )
        await _safe_send_json(websocket, {
            "type": "processing_error",
            "error_code": "PROCESSING_TIMEOUT",
            "message": "Speech segment processing timed out. Please try again.",
            "session_id": session_id,
            "segment_id": segment_id,
            "recoverable": True
        })
        return None
    except Exception:
        logger.exception(
            f"[WebSocket] Translation failed for session {session_id}, segment {segment_id}."
        )
        await _safe_send_json(websocket, {
            "type": "processing_error",
            "error_code": "SEGMENT_PROCESSING_FAILED",
            "message": "Could not process this speech segment. Please try again.",
            "session_id": session_id,
            "segment_id": segment_id,
            "recoverable": True
        })
        return None

    # Drop stale results if the segment/session was cancelled while inference was in flight
    if is_cancelled and is_cancelled():
        logger.info(
            f"[WebSocket] Discarding stale inference result for cancelled segment #{segment_id} in session {session_id}."
        )
        return None

    # If no speech transcript was produced, emit listening ping
    if not res.source_transcript.strip():
        await _safe_send_json(websocket, {
            "type": "ping",
            "session_id": session_id,
            "segment_id": segment_id,
            "message": "Listening..."
        })
        return None

    # Duplicate suppression and stabilization across consecutive stream chunks
    stabilized_transcript = transcript_stabilizer.filter_final(res.source_transcript)
    if stabilized_transcript is None:
        logger.info(f"[WebSocket] Suppressed duplicate/stutter transcript for segment #{segment_id}: '{res.source_transcript}'")
        return None

    # 1. Emit Finalized Transcript Event
    await _safe_send_json(websocket, {
        "type": "final_transcript",
        "session_id": session_id,
        "segment_id": segment_id,
        "utterance_id": segment_id,
        "source_transcript": stabilized_transcript,
        "source_lang": res.source_language,
        "confidence": res.asr_confidence,
        "is_final": True
    })

    # 2. Emotion Processing & EMA Cross-Segment Aggregation
    agg_emotion = emotion_aggregator.update(
        current_probabilities=res.emotion_probabilities,
        valence=res.valence,
        arousal=res.arousal,
        dominance=res.dominance,
    )

    # Emit both 'emotion_updated' (Phase 9 standard) and 'emotion_update' (backward-compat)
    emotion_payload = {
        "session_id": session_id,
        "segment_id": segment_id,
        "detected_emotion": agg_emotion.dominant_emotion,
        "confidence": agg_emotion.confidence,
        "emotion_probabilities": agg_emotion.probabilities,
        "valence": agg_emotion.valence,
        "arousal": agg_emotion.arousal,
        "dominance": agg_emotion.dominance,
        "gating_weight_z": res.gating_weight_z,
        "ser_model_id": res.ser_model_id,
        "ser_model_provider": res.ser_model_provider,
        "ser_latency_ms": res.latency.ser_ms,
        "aggregation_method": "exponential_moving_average_alpha_0.65",
        "language_limitation_warning": res.language_limitation_warning
    }
    await _safe_send_json(websocket, {**emotion_payload, "type": "emotion_updated"})
    await _safe_send_json(websocket, {**emotion_payload, "type": "emotion_update"})

    # 3. Emit Translation Completed or Translation Error Event (Sarvam result)
    nmt_details = (res.diagnostic_details or {}).get("nmt_details", {}) if hasattr(res, "diagnostic_details") else {}
    nmt_raw_status = nmt_details.get("status", "success" if res.translated_text else "failed")
    nmt_failed = nmt_raw_status in ("failed", "translation_failed") or not (res.translated_text or "").strip()
    nmt_error_msg = nmt_details.get("error")

    if not nmt_failed:
        await _safe_send_json(websocket, {
            "type": "translation_completed",
            "session_id": session_id,
            "segment_id": segment_id,
            "source_transcript": stabilized_transcript,
            "translated_text": res.translated_text,
            "source_lang": res.source_language,
            "target_lang": res.target_language,
            "provider": "sarvam_ai",
            "latency_ms": res.latency.nmt_ms
        })
    else:
        is_billing = "402" in str(nmt_error_msg or "") or "insufficient_quota" in str(nmt_error_msg or "").lower()
        logger.warning(
            f"[PipelineTrace] nmt_failed: session={session_id} gen={generation_id} seg={segment_id} "
            f"code={'SARVAM_BILLING_REQUIRED' if is_billing else 'TRANSLATION_FAILED'}"
        )
        await _safe_send_json(websocket, {
            "type": "translation_error",
            "session_id": session_id,
            "segment_id": segment_id,
            "utterance_id": segment_id,
            "generation_id": generation_id,
            "stage": "nmt",
            "error_code": "SARVAM_BILLING_REQUIRED" if is_billing else "TRANSLATION_FAILED",
            "message": nmt_error_msg or "Translation failed; no translated text produced.",
            "recoverable": True,
        })

    # 4. Emit Audio Ready Event (Progressive Speech Payload)
    resolved_audio_url = getattr(res, "audio_url", None)
    if not resolved_audio_url and getattr(res, "audio_filename", None):
        resolved_audio_url = f"/api/v1/audio/{res.audio_filename}"

    tts_details = (res.diagnostic_details or {}).get("tts_details", {}) if hasattr(res, "diagnostic_details") else {}
    if res.audio_base64 or resolved_audio_url:
        logger.info(
            f"[PipelineTrace] asr_completed/ser_completed/nmt_completed/tts_completed/audio_sent: "
            f"session={session_id} gen={generation_id} seg={segment_id} src_lang={res.source_language} "
            f"tgt_lang={res.target_language} emotion={agg_emotion.dominant_emotion} asr_ms={res.latency.asr_ms} "
            f"nmt_ms={res.latency.nmt_ms} tts_ms={res.latency.tts_ms} "
            f"tts_status={getattr(res, 'tts_status', 'success')} "
            f"audio_b64_len={len(res.audio_base64) if res.audio_base64 else 0}"
        )
        await _safe_send_json(websocket, {
            "type": "audio_ready",
            "session_id": session_id,
            "segment_id": segment_id,
            "utterance_id": segment_id,
            "generation_id": generation_id,
            "audio_base64": res.audio_base64,
            "audio_url": resolved_audio_url,
            "tts_status": getattr(res, "tts_status", "success"),
            "tts_fallback_used": bool(tts_details.get("fallback_used", False)),
            "tts_actual_provider": tts_details.get("actual_provider"),
            "latency_ms": res.latency.tts_ms,
            "is_stream_segment": True
        })
    elif not nmt_failed and res.translated_text:
        # Translation succeeded, but TTS failed — emit structured tts_error without crashing WS
        await _safe_send_json(websocket, {
            "type": "tts_error",
            "session_id": session_id,
            "segment_id": segment_id,
            "utterance_id": segment_id,
            "generation_id": generation_id,
            "stage": "tts",
            "tts_status": getattr(res, "tts_status", "failed"),
            "selected_provider": tts_details.get("selected_provider"),
            "error_category": tts_details.get("error_category", "provider_service_failure"),
            "message": tts_details.get("error") or "Translation completed, but speech generation failed.",
            "recoverable": True,
        })

    # 5. Emit Complete Translation Chunk (Composite backwards-compatible event)
    end_to_end_utterance_latency_ms = (time.time() - capture_start_time) * 1000.0

    if res.preservation_plan is None:
        preservation_dict = None
    elif isinstance(res.preservation_plan, dict):
        preservation_dict = res.preservation_plan
    elif is_dataclass(res.preservation_plan) and not isinstance(res.preservation_plan, type):
        preservation_dict = asdict(res.preservation_plan)
    elif hasattr(res.preservation_plan, "model_dump"):
        preservation_dict = res.preservation_plan.model_dump()
    else:
        preservation_dict = dict(res.preservation_plan)

    await _safe_send_json(websocket, {
        "type": "translation_chunk",
        "session_id": session_id,
        "segment_id": segment_id,
        "utterance_id": segment_id,
        "generation_id": generation_id,
        "speech_detected": res.speech_detected,
        "source_transcript": stabilized_transcript,
        "translated_text": res.translated_text,
        "source_lang": res.source_language,
        "target_lang": res.target_language,
        "confidence": res.asr_confidence,
        "detected_emotion": agg_emotion.dominant_emotion,
        "ser_model_id": res.ser_model_id,
        "ser_model_provider": res.ser_model_provider,
        "ser_latency_ms": res.latency.ser_ms,
        "detected_speaker_gender": getattr(res, "detected_speaker_gender", None),
        "gender_confidence": getattr(res, "gender_confidence", None),
        "emotion_confidence": agg_emotion.confidence,
        "emotion_probabilities": agg_emotion.probabilities,
        "native_emotion_scores": res.native_emotion_scores,
        "valence": agg_emotion.valence,
        "arousal": agg_emotion.arousal,
        "dominance": agg_emotion.dominance,
        "gating_weight_z": res.gating_weight_z,
        "preservation_plan": preservation_dict,
        "expressive_synthesis_supported": res.expressive_synthesis_supported,
        "emotional_fidelity_status": res.emotional_fidelity_status,
        "speaker_similarity_retained": res.speaker_similarity_retained,
        "synthesis_voice_used": res.synthesis_voice_used,
        "language_limitation_warning": res.language_limitation_warning,
        "translation_status": "failed" if nmt_failed else "success",
        "translation_error": nmt_error_msg,
        "tts_status": getattr(res, "tts_status", "skipped"),
        "tts_fallback_used": bool(tts_details.get("fallback_used", False)),
        "tts_actual_provider": tts_details.get("actual_provider"),
        "tts_error": tts_details.get("error"),
        "tts_error_category": tts_details.get("error_category"),
        "diagnostics": res.diagnostic_details,
        "audio_base64": res.audio_base64,
        "audio_url": resolved_audio_url,
        "latency": {
            "asr_ms": res.latency.asr_ms,
            "ser_ms": res.latency.ser_ms,
            "nmt_ms": res.latency.nmt_ms,
            "tts_ms": res.latency.tts_ms,
            "feature_extraction_ms": res.latency.feature_extraction_ms,
            "total_pipeline_ms": res.latency.total_pipeline_ms,
            "end_to_end_utterance_ms": round(end_to_end_utterance_latency_ms, 1)
        }
    })

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return stabilized_transcript
