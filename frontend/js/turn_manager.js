/**
 * VoiceAffect Turn Manager (Phase 25B)
 * Single-source-of-truth state machine for hands-free voice turns:
 *   idle -> listening -> user_speaking -> processing -> speaking_translation -> listening
 * Exposes state via `document.body.dataset.voiceState` and `voiceaffect:statechange`.
 */

export const VoiceState = Object.freeze({
  IDLE: 'idle',
  LISTENING: 'listening',
  USER_SPEAKING: 'user_speaking',
  PROCESSING: 'processing',
  SPEAKING_TRANSLATION: 'speaking_translation',
  ERROR: 'error',
});

const VALID_TRANSITIONS = {
  [VoiceState.IDLE]: new Set([VoiceState.LISTENING, VoiceState.ERROR]),
  [VoiceState.LISTENING]: new Set([
    VoiceState.USER_SPEAKING,
    VoiceState.PROCESSING,
    VoiceState.SPEAKING_TRANSLATION,
    VoiceState.ERROR,
    VoiceState.IDLE,
  ]),
  [VoiceState.USER_SPEAKING]: new Set([
    VoiceState.PROCESSING,
    VoiceState.LISTENING,
    VoiceState.ERROR,
    VoiceState.IDLE,
  ]),
  [VoiceState.PROCESSING]: new Set([
    VoiceState.SPEAKING_TRANSLATION,
    VoiceState.USER_SPEAKING,
    VoiceState.LISTENING,
    VoiceState.ERROR,
    VoiceState.IDLE,
  ]),
  [VoiceState.SPEAKING_TRANSLATION]: new Set([
    VoiceState.LISTENING,
    VoiceState.USER_SPEAKING,
    VoiceState.ERROR,
    VoiceState.IDLE,
  ]),
  [VoiceState.ERROR]: new Set([VoiceState.LISTENING, VoiceState.IDLE]),
};

export const VOICE_STATE_LABELS = Object.freeze({
  [VoiceState.IDLE]: 'Tap the orb to start conversation',
  [VoiceState.LISTENING]: 'Listening...',
  [VoiceState.USER_SPEAKING]: 'Listening to you...',
  [VoiceState.PROCESSING]: 'Translating...',
  [VoiceState.SPEAKING_TRANSLATION]: 'Speaking...',
  [VoiceState.ERROR]: 'Connection or pipeline error',
});

export class TurnManager {
  constructor(options = {}) {
    this.state = VoiceState.IDLE;
    this.currentUtteranceId = 1;
    this.onStateChange = options.onStateChange || (() => {});
    this.onInterrupt = options.onInterrupt || (() => {});
    this.timings = {
      utteranceEndAt: null,
      firstAudioAt: null,
      endToAudioMs: null,
    };
  }

  canTransition(nextState) {
    if (nextState === this.state) return true;
    const allowed = VALID_TRANSITIONS[this.state];
    return Boolean(allowed && allowed.has(nextState));
  }

  setState(nextState, detail = {}) {
    if (!Object.values(VoiceState).includes(nextState)) return false;
    if (!this.canTransition(nextState)) {
      return false;
    }

    const prevState = this.state;
    this.state = nextState;

    const now = typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();
    if (nextState === VoiceState.PROCESSING) {
      this.timings.utteranceEndAt = now;
    } else if (nextState === VoiceState.SPEAKING_TRANSLATION) {
      this.timings.firstAudioAt = now;
      if (this.timings.utteranceEndAt !== null) {
        this.timings.endToAudioMs = Math.round(now - this.timings.utteranceEndAt);
      }
    }

    if (typeof document !== 'undefined' && document.body) {
      document.body.dataset.voiceState = nextState;
    }

    const payload = {
      state: nextState,
      prevState,
      utteranceId: detail.utteranceId ?? this.currentUtteranceId,
      label: detail.label || VOICE_STATE_LABELS[nextState] || nextState,
      timings: { ...this.timings },
      ...detail,
    };

    if (typeof window !== 'undefined' && typeof CustomEvent !== 'undefined') {
      window.dispatchEvent(new CustomEvent('voiceaffect:statechange', { detail: payload }));
    }
    this.onStateChange(payload);
    return true;
  }

  handleBargeIn(newUtteranceId = null) {
    if (newUtteranceId !== null && newUtteranceId !== undefined) {
      this.currentUtteranceId = Number(newUtteranceId);
    } else {
      this.currentUtteranceId += 1;
    }
    this.onInterrupt({ utteranceId: this.currentUtteranceId });
    this.setState(VoiceState.USER_SPEAKING, {
      utteranceId: this.currentUtteranceId,
      label: 'Listening to you...',
      interrupted: true,
    });
  }

  reset() {
    this.state = VoiceState.IDLE;
    this.currentUtteranceId = 1;
    this.timings = { utteranceEndAt: null, firstAudioAt: null, endToAudioMs: null };
    if (typeof document !== 'undefined' && document.body) {
      document.body.dataset.voiceState = VoiceState.IDLE;
    }
    this.onStateChange({
      state: VoiceState.IDLE,
      prevState: null,
      utteranceId: 1,
      label: VOICE_STATE_LABELS[VoiceState.IDLE],
      timings: { ...this.timings },
    });
  }
}
