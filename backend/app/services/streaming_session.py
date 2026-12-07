"""
Streaming Session Management & Cognitive State Accumulator (Phase 9)
=====================================================================
Provides low-latency speech chunking, VAD boundary detection, incremental ASR
hypothesis stabilization, and cross-segment emotional state aggregation.

Core Components:
  1. EmotionAggregator:
     Exponential Moving Average (EMA) smoothing for acoustic emotion probabilities
     and dimensional Valence-Arousal-Dominance (VAD) vectors across consecutive
     speech segments:
         P_smooth(t) = alpha * P_curr(t) + (1 - alpha) * P_smooth(t - 1)
         V_smooth(t) = alpha * V_curr(t) + (1 - alpha) * V_smooth(t - 1)
     Prevents sudden unnatural emotional shifts between short continuous utterances.

  2. StreamingVADChunker:
     Adaptive real-time acoustic frame energy analysis, speech onset detection,
     silence window tracking, and safe pre/post-roll audio preservation.

  3. TranscriptStabilizer:
     Monitors incremental partial ASR hypotheses, stabilizes committed phrases,
     and prevents duplicate word emission.
"""

from collections import deque
from dataclasses import dataclass, field
import re
import time
from typing import Deque, Dict, List, Optional, Tuple, Any
import numpy as np

from backend.app.utils.logger import logger


@dataclass
class AggregatedEmotion:
    """Represents temporally-smoothed emotional cognition across segments."""
    dominant_emotion: str
    confidence: float
    probabilities: Dict[str, float]
    valence: float
    arousal: float
    dominance: float
    update_count: int


class EmotionAggregator:
    """
    Maintains and smooths paralinguistic and emotion predictions across adjacent
    dialogue segments using an Exponential Moving Average (EMA) filter.
    """

    def __init__(self, alpha: float = 0.65):
        """
        Args:
            alpha: Smoothing factor in [0.0, 1.0].
                   alpha=1.0 uses only current segment.
                   alpha=0.65 provides 65% weight on current segment,
                   35% weight on historical conversational momentum.
        """
        self.alpha = float(np.clip(alpha, 0.1, 1.0))
        self.smoothed_probabilities: Optional[Dict[str, float]] = None
        self.smoothed_valence: Optional[float] = None
        self.smoothed_arousal: Optional[float] = None
        self.smoothed_dominance: Optional[float] = None
        self.update_count: int = 0

    def update(
        self,
        current_probabilities: Optional[Dict[str, float]],
        valence: Optional[float] = None,
        arousal: Optional[float] = None,
        dominance: Optional[float] = None,
    ) -> AggregatedEmotion:
        """
        Integrates a newly recognized emotion distribution into the rolling state.
        """
        self.update_count += 1
        curr_p = current_probabilities or {"neutral": 1.0}
        v = valence if valence is not None else 0.5
        a = arousal if arousal is not None else 0.5
        d = dominance if dominance is not None else 0.5

        if self.smoothed_probabilities is None:
            # First segment initializes baseline directly
            self.smoothed_probabilities = {k: float(v) for k, v in curr_p.items()}
            self.smoothed_valence = float(v)
            self.smoothed_arousal = float(a)
            self.smoothed_dominance = float(d)
        else:
            # Union of keys across dictionaries
            all_keys = set(self.smoothed_probabilities.keys()) | set(curr_p.keys())
            updated_probs: Dict[str, float] = {}
            for k in all_keys:
                prior = self.smoothed_probabilities.get(k, 0.0)
                curr = curr_p.get(k, 0.0)
                updated_probs[k] = float(self.alpha * curr + (1.0 - self.alpha) * prior)

            # Re-normalize to sum to 1.0
            sum_prob = sum(updated_probs.values())
            if sum_prob > 1e-6:
                self.smoothed_probabilities = {k: p / sum_prob for k, p in updated_probs.items()}
            else:
                self.smoothed_probabilities = updated_probs

            # EMA on dimensional axes
            self.smoothed_valence = float(self.alpha * v + (1.0 - self.alpha) * (self.smoothed_valence or 0.5))
            self.smoothed_arousal = float(self.alpha * a + (1.0 - self.alpha) * (self.smoothed_arousal or 0.5))
            self.smoothed_dominance = float(self.alpha * d + (1.0 - self.alpha) * (self.smoothed_dominance or 0.5))

        # Determine dominant emotion from smoothed distribution
        top_emo = max(self.smoothed_probabilities.items(), key=lambda item: item[1])
        top_name = top_emo[0]
        top_conf = float(top_emo[1])

        return AggregatedEmotion(
            dominant_emotion=top_name,
            confidence=round(top_conf, 3),
            probabilities={k: round(v, 4) for k, v in self.smoothed_probabilities.items()},
            valence=round(self.smoothed_valence or 0.5, 3),
            arousal=round(self.smoothed_arousal or 0.5, 3),
            dominance=round(self.smoothed_dominance or 0.5, 3),
            update_count=self.update_count
        )

    def reset(self):
        """Clears accumulated emotional history."""
        self.smoothed_probabilities = None
        self.smoothed_valence = None
        self.smoothed_arousal = None
        self.smoothed_dominance = None
        self.update_count = 0


class StreamingVADChunker:
    """
    Manages streaming PCM audio frames, adaptive energy Voice Activity Detection (VAD),
    speech boundary triggering, and O(1)-append pre-roll/speech deque buffering.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_threshold_rms: float = 0.007,
        min_speech_samples: int = 4800,        # 300 ms minimum speech
        min_chunk_samples_for_ser: int = 12800, # 800 ms minimum for full SER model
        silence_chunks_trigger: int = 3,       # Legacy chunk-count trigger
        silence_duration_ms: Optional[float] = None,  # Sample-accurate silence trigger (e.g. 850 ms)
        max_buffer_samples: int = 240000,      # 15s default (overrideable to 30s)
        pre_roll_samples: int = 2400,          # 150 ms pre-roll (overrideable to 250 ms)
        adaptive_vad: bool = True,
        noise_margin: float = 3.0,
        hold_ratio: float = 0.5,
        onset_ms: float = 30.0,
    ):
        self.sample_rate = sample_rate
        self.silence_threshold_rms = silence_threshold_rms
        self.min_speech_samples = min_speech_samples
        self.min_chunk_samples_for_ser = min_chunk_samples_for_ser
        self.silence_chunks_trigger = silence_chunks_trigger
        self.silence_duration_samples = (
            max(1, int(round(sample_rate * (silence_duration_ms / 1000.0))))
            if silence_duration_ms is not None
            else None
        )
        self.max_buffer_samples = max_buffer_samples
        self.pre_roll_samples = pre_roll_samples
        self.adaptive_vad = adaptive_vad
        self.noise_margin = noise_margin
        self.hold_ratio = hold_ratio
        self.onset_samples = max(1, int(round(sample_rate * (onset_ms / 1000.0))))

        # O(1) bounded chunk deques eliminate per-chunk np.concatenate O(N^2) copies
        self._speech_chunks: Deque[np.ndarray] = deque()
        self._speech_samples: int = 0
        self._pre_roll_chunks: Deque[np.ndarray] = deque()
        self._pre_roll_count: int = 0

        # Rolling noise-floor estimator (Cicada HandsFreeDetector-inspired)
        self._rms_history: Deque[float] = deque(maxlen=60)
        self._noise_floor_rms: float = silence_threshold_rms / max(1.0, noise_margin)

        self.in_speech: bool = False
        self.speech_chunks_count: int = 0
        self.silence_chunks_count: int = 0
        self._silence_samples: int = 0

    @property
    def audio_buffer(self) -> np.ndarray:
        """Backward-compatible materialized view of the currently buffered audio."""
        if self._speech_chunks:
            return np.concatenate(list(self._speech_chunks))
        if self._pre_roll_chunks:
            return np.concatenate(list(self._pre_roll_chunks))
        return np.zeros(0, dtype=np.float32)

    @property
    def buffer_samples(self) -> int:
        return self._speech_samples if self.in_speech else self._pre_roll_count

    def _effective_threshold(self) -> float:
        if not self.adaptive_vad or len(self._rms_history) < 5:
            return self.silence_threshold_rms
        # 20th percentile of recent frame RMS approximates ambient noise floor
        sorted_rms = sorted(self._rms_history)
        floor = sorted_rms[max(0, len(sorted_rms) // 5)]
        self._noise_floor_rms = floor
        # Cap adaptive floor so loud bursts don't deafen speech detection
        adaptive_line = min(self.silence_threshold_rms * 3.0, floor * self.noise_margin)
        return max(self.silence_threshold_rms, adaptive_line)

    def _has_speech_onset(self, float_samples: np.ndarray, threshold: float) -> bool:
        """Checks 10ms sub-frames for sustained onset to reject brief mic clicks."""
        step = max(1, int(self.sample_rate / 100))  # 10 ms
        required_steps = max(1, self.onset_samples // step)
        consecutive = 0
        n = len(float_samples)
        if n <= step:
            return float(np.sqrt(np.mean(float_samples ** 2))) >= threshold
        for start in range(0, n, step):
            end = min(n, start + step)
            sub_rms = float(np.sqrt(np.mean(float_samples[start:end] ** 2)))
            if sub_rms >= threshold:
                consecutive += 1
                if consecutive >= required_steps:
                    return True
            else:
                consecutive = 0
        return False

    def _append_pre_roll(self, chunk: np.ndarray) -> None:
        if self.pre_roll_samples <= 0:
            return
        self._pre_roll_chunks.append(chunk)
        self._pre_roll_count += len(chunk)
        while self._pre_roll_count > self.pre_roll_samples and len(self._pre_roll_chunks) > 1:
            oldest = self._pre_roll_chunks[0]
            if self._pre_roll_count - len(oldest) >= self.pre_roll_samples:
                self._pre_roll_chunks.popleft()
                self._pre_roll_count -= len(oldest)
            else:
                # Trim front of oldest chunk only when strictly needed
                excess = self._pre_roll_count - self.pre_roll_samples
                self._pre_roll_chunks[0] = oldest[excess:]
                self._pre_roll_count -= excess
                break

    def feed_chunk(self, float_samples: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Dict[str, Any]]:
        """
        Ingests a 16kHz float32 audio chunk.
        Returns:
            (is_utterance_boundary, completed_segment_audio_or_None, metadata)
        """
        t0 = time.perf_counter()
        if len(float_samples) == 0:
            return False, None, {"in_speech": self.in_speech, "frame_rms": 0.0, "vad_ms": 0.0}

        chunk = np.asarray(float_samples, dtype=np.float32)
        frame_rms = float(np.sqrt(np.mean(chunk ** 2)))
        threshold = self._effective_threshold()
        self._rms_history.append(frame_rms)

        if self.in_speech:
            # Hysteresis hold avoids chopping quiet word endings
            is_voiced = frame_rms >= (threshold * self.hold_ratio)
        else:
            is_voiced = frame_rms >= threshold and self._has_speech_onset(chunk, threshold)

        if is_voiced:
            if not self.in_speech:
                self.in_speech = True
                # Move pre-roll chunks into active speech buffer without extra copies
                while self._pre_roll_chunks:
                    pre = self._pre_roll_chunks.popleft()
                    self._speech_chunks.append(pre)
                    self._speech_samples += len(pre)
                self._pre_roll_count = 0
            self.silence_chunks_count = 0
            self._silence_samples = 0
            self.speech_chunks_count += 1
        else:
            if self.in_speech:
                self.silence_chunks_count += 1
                self._silence_samples += len(chunk)

        if self.in_speech:
            self._speech_chunks.append(chunk)
            self._speech_samples += len(chunk)
        else:
            self._append_pre_roll(chunk)

        meta: Dict[str, Any] = {
            "in_speech": self.in_speech,
            "frame_rms": round(frame_rms, 5),
            "noise_floor_rms": round(self._noise_floor_rms, 5),
            "effective_threshold_rms": round(threshold, 5),
            "buffer_samples": self.buffer_samples,
        }

        # Safety: clamp max buffer size to avoid memory overflow
        max_hit = False
        if self.in_speech and self._speech_samples >= self.max_buffer_samples:
            logger.warning(f"[VADChunker] Max buffer limit ({self.max_buffer_samples}) exceeded. Forcing boundary.")
            self.silence_chunks_count = self.silence_chunks_trigger
            max_hit = True
            meta["boundary_reason"] = "max_buffer_limit"

        silence_met = (
            (self._silence_samples >= self.silence_duration_samples)
            if self.silence_duration_samples is not None
            else (self.silence_chunks_count >= self.silence_chunks_trigger)
        )

        # Check for completed utterance boundary
        if (
            self.in_speech
            and (silence_met or max_hit)
            and self._speech_samples >= self.min_speech_samples
            and (self.speech_chunks_count >= 2 or max_hit)
        ):
            utterance_audio = np.concatenate(list(self._speech_chunks))
            self._speech_chunks.clear()
            self._speech_samples = 0
            self.in_speech = False
            self.speech_chunks_count = 0
            self.silence_chunks_count = 0
            self._silence_samples = 0
            meta.setdefault("boundary_reason", "silence_trigger")
            meta["vad_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return True, utterance_audio, meta

        meta["vad_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return False, None, meta

    def force_flush(self) -> Optional[np.ndarray]:
        """Forces commitment of accumulated speech; rejects pure-silence pre-roll."""
        if self._speech_chunks and self._speech_samples >= 1600:
            utterance_audio = np.concatenate(list(self._speech_chunks))
            self.reset()
            return utterance_audio

        if self._pre_roll_chunks and self._pre_roll_count >= 1600:
            candidate = np.concatenate(list(self._pre_roll_chunks))
            rms = float(np.sqrt(np.mean(candidate ** 2))) if len(candidate) else 0.0
            peak = float(np.max(np.abs(candidate))) if len(candidate) else 0.0
            min_rms = max(1e-4, self.silence_threshold_rms * 0.5)
            self.reset()
            if rms >= min_rms and peak >= 0.002:
                return candidate
            logger.debug(
                f"[VADChunker] force_flush discarded silent pre-roll "
                f"(samples={len(candidate)}, rms={rms:.5f}, peak={peak:.5f})."
            )
            return None

        return None

    def reset(self):
        """Resets the chunker buffer and state."""
        self._speech_chunks.clear()
        self._speech_samples = 0
        self._pre_roll_chunks.clear()
        self._pre_roll_count = 0
        self.in_speech = False
        self.speech_chunks_count = 0
        self.silence_chunks_count = 0
        self._silence_samples = 0


class TranscriptStabilizer:
    """
    Stabilizes streaming ASR hypotheses, suppressing stutter and duplicate
    transcripts across adjacent chunks.
    """

    def __init__(self):
        self.last_emitted_partial: str = ""
        self.last_emitted_final: str = ""
        self.committed_history: List[str] = []

    def should_emit_partial(self, partial_text: str) -> bool:
        """Determines whether a partial transcript represents meaningful new text."""
        clean = (partial_text or "").strip()
        if not clean:
            return False
        if clean.lower() == self.last_emitted_partial.lower():
            return False
        # Do not emit partial if it merely repeats the committed final
        if clean.lower() == self.last_emitted_final.lower():
            return False
        self.last_emitted_partial = clean
        return True

    def filter_final(self, final_text: str) -> Optional[str]:
        """
        Validates and deduplicates a final transcript candidate before NMT and synthesis.
        Returns cleaned text or None if duplicate.
        """
        clean = (final_text or "").strip()
        if not clean:
            return None
        norm_clean = re.sub(r"[^\w\s]", "", clean.lower()).strip()
        norm_last = re.sub(r"[^\w\s]", "", (self.last_emitted_final or "").lower()).strip()
        # Suppress identical consecutive finals (ignoring punctuation jitter)
        if norm_last and norm_clean == norm_last:
            return None

        self.last_emitted_final = clean
        self.last_emitted_partial = ""
        self.committed_history.append(clean)
        return clean

    def reset(self):
        """Resets stabilization state."""
        self.last_emitted_partial = ""
        self.last_emitted_final = ""
        self.committed_history = []
