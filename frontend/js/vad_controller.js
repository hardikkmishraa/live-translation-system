/**
 * VoiceAffect Client-Side VAD Controller (Phase 25B)
 * Adaptive RMS energy + noise-floor hysteresis VAD with:
 *  - ~250 ms speech start onset
 *  - Configurable endpointing_silence_ms (400-1500 ms, default 800 ms)
 *  - >= 300 ms minimum utterance duration (ignores coughs/clicks)
 *  - ~300 ms pre-roll ring buffer
 *  - 30 s hard utterance cap
 *  - Echo-protected barge-in detection during TTS playback
 */

export class VADController {
  constructor(options = {}) {
    this.sampleRate = options.sampleRate || 16000;
    this.speechStartMs = options.speechStartMs ?? 250;
    this.endpointingSilenceMs = this._clampSilenceMs(options.endpointingSilenceMs ?? 800);
    this.minUtteranceMs = options.minUtteranceMs ?? 300;
    this.preRollMs = options.preRollMs ?? 300;
    this.maxUtteranceMs = options.maxUtteranceMs ?? 30000;
    this.baseThresholdRms = options.baseThresholdRms ?? 0.012;
    this.noiseMargin = options.noiseMargin ?? 2.8;
    this.holdRatio = options.holdRatio ?? 0.55;
    this.bargeInMultiplier = options.bargeInMultiplier ?? 2.6;

    this.onSpeechStart = options.onSpeechStart || (() => {});
    this.onUtteranceEnd = options.onUtteranceEnd || (() => {});
    this.onBargeIn = options.onBargeIn || (() => {});
    this.onLevel = options.onLevel || (() => {});

    this.inSpeech = false;
    this.isSpeakingPlayback = false;
    this.activeSpeechMs = 0;
    this.onsetMs = 0;
    this.silenceMs = 0;
    this.bargeInMs = 0;
    this.noiseFloorRms = this.baseThresholdRms / this.noiseMargin;
    this._rmsHistory = [];
    this._preRollFrames = [];
    this._preRollMsAccum = 0;
    this.utteranceId = 1;
  }

  _clampSilenceMs(ms) {
    const num = Number(ms);
    if (!Number.isFinite(num)) return 800;
    return Math.min(1500, Math.max(400, num));
  }

  setEndpointingSilenceMs(ms) {
    this.endpointingSilenceMs = this._clampSilenceMs(ms);
  }

  setPlaybackSpeaking(speaking) {
    this.isSpeakingPlayback = Boolean(speaking);
    this.bargeInMs = 0;
  }

  reset(nextUtteranceId = null) {
    this.inSpeech = false;
    this.activeSpeechMs = 0;
    this.onsetMs = 0;
    this.silenceMs = 0;
    this.bargeInMs = 0;
    this._preRollFrames = [];
    this._preRollMsAccum = 0;
    if (nextUtteranceId !== null && nextUtteranceId !== undefined) {
      this.utteranceId = Number(nextUtteranceId);
    }
  }

  _computeRms(samples) {
    if (!samples || samples.length === 0) return 0;
    let sum = 0;
    for (let i = 0; i < samples.length; i++) {
      sum += samples[i] * samples[i];
    }
    return Math.sqrt(sum / samples.length);
  }

  _effectiveThreshold() {
    if (this._rmsHistory.length < 5) return this.baseThresholdRms;
    const sorted = [...this._rmsHistory].sort((a, b) => a - b);
    const floor = sorted[Math.floor(sorted.length * 0.2)];
    this.noiseFloorRms = floor;
    const adaptive = Math.min(this.baseThresholdRms * 3.0, floor * this.noiseMargin);
    return Math.max(this.baseThresholdRms, adaptive);
  }

  _pushPreRoll(samples, frameMs) {
    this._preRollFrames.push({ samples, frameMs });
    this._preRollMsAccum += frameMs;
    while (this._preRollMsAccum > this.preRollMs && this._preRollFrames.length > 1) {
      const removed = this._preRollFrames.shift();
      this._preRollMsAccum -= removed.frameMs;
    }
  }

  /**
   * Process one mono PCM float32 frame at `sampleRate`.
   * Returns { event: 'speech_start' | 'utterance_end' | 'barge_in' | null, rms, inSpeech }.
   */
  processFrame(floatSamples, sampleRate = this.sampleRate) {
    if (!floatSamples || floatSamples.length === 0) {
      return { event: null, rms: 0, inSpeech: this.inSpeech };
    }

    const frameMs = (floatSamples.length / sampleRate) * 1000.0;
    const rms = this._computeRms(floatSamples);
    this.onLevel(rms);

    const threshold = this._effectiveThreshold();
    if (!this.isSpeakingPlayback) {
      this._rmsHistory.push(rms);
      if (this._rmsHistory.length > 60) this._rmsHistory.shift();
    }

    // Echo-protected barge-in detection during TTS playback
    if (this.isSpeakingPlayback) {
      const bargeThreshold = threshold * this.bargeInMultiplier;
      if (rms >= bargeThreshold) {
        this.bargeInMs += frameMs;
        if (this.bargeInMs >= this.speechStartMs) {
          this.isSpeakingPlayback = false;
          this.inSpeech = true;
          this.activeSpeechMs = this.bargeInMs;
          this.silenceMs = 0;
          this.bargeInMs = 0;
          const uid = this.utteranceId;
          this.onBargeIn({ utteranceId: uid, rms });
          this.onSpeechStart({ utteranceId: uid, preRollFrames: [...this._preRollFrames] });
          this._preRollFrames = [];
          this._preRollMsAccum = 0;
          return { event: 'barge_in', rms, inSpeech: true, utteranceId: uid };
        }
      } else {
        this.bargeInMs = 0;
      }
      return { event: null, rms, inSpeech: false };
    }

    const isVoiced = this.inSpeech ? rms >= threshold * this.holdRatio : rms >= threshold;

    if (!this.inSpeech) {
      this._pushPreRoll(floatSamples, frameMs);
      if (isVoiced) {
        this.onsetMs += frameMs;
        if (this.onsetMs >= this.speechStartMs) {
          this.inSpeech = true;
          this.activeSpeechMs = this.onsetMs;
          this.onsetMs = 0;
          this.silenceMs = 0;
          const uid = this.utteranceId;
          this.onSpeechStart({ utteranceId: uid, preRollFrames: [...this._preRollFrames] });
          this._preRollFrames = [];
          this._preRollMsAccum = 0;
          return { event: 'speech_start', rms, inSpeech: true, utteranceId: uid };
        }
      } else {
        this.onsetMs = 0;
      }
      return { event: null, rms, inSpeech: false };
    }

    // Currently inSpeech === true
    this.activeSpeechMs += frameMs;
    if (isVoiced) {
      this.silenceMs = 0;
    } else {
      this.silenceMs += frameMs;
    }

    const hardCapHit = this.activeSpeechMs >= this.maxUtteranceMs;
    const silenceHit = this.silenceMs >= this.endpointingSilenceMs;

    if (hardCapHit || silenceHit) {
      const totalSpeechMs = this.activeSpeechMs;
      const reason = hardCapHit ? 'max_utterance_cap' : 'silence_endpointing';
      this.inSpeech = false;
      this.activeSpeechMs = 0;
      this.silenceMs = 0;
      this.onsetMs = 0;

      if (totalSpeechMs < this.minUtteranceMs && !hardCapHit) {
        // Ignore brief coughs/clicks < 300ms
        return { event: null, rms, inSpeech: false, ignoredShortBlip: true };
      }

      const uid = this.utteranceId;
      this.utteranceId += 1;
      this.onUtteranceEnd({ utteranceId: uid, durationMs: Math.round(totalSpeechMs), reason });
      return { event: 'utterance_end', rms, inSpeech: false, utteranceId: uid, reason };
    }

    return { event: null, rms, inSpeech: true };
  }
}
