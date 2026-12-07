/**
 * VoiceAffect Automatic Conversation State Machine
 * Enforces valid turn-taking transitions and tracks per-turn latency metrics.
 */

export const ConversationState = Object.freeze({
  IDLE: 'IDLE',
  LISTENING: 'LISTENING',
  SPEECH_DETECTED: 'SPEECH_DETECTED',
  SPEECH_FINALIZING: 'SPEECH_FINALIZING',
  PROCESSING: 'PROCESSING',
  TRANSLATION_READY: 'TRANSLATION_READY',
  SPEAKING: 'SPEAKING',
  ERROR: 'ERROR',
  STOPPED: 'STOPPED',
});

const VALID_TRANSITIONS = {
  [ConversationState.IDLE]: new Set([
    ConversationState.LISTENING,
    ConversationState.ERROR,
    ConversationState.STOPPED,
  ]),
  [ConversationState.LISTENING]: new Set([
    ConversationState.SPEECH_DETECTED,
    ConversationState.SPEECH_FINALIZING,
    ConversationState.PROCESSING,
    ConversationState.SPEAKING,
    ConversationState.ERROR,
    ConversationState.STOPPED,
    ConversationState.IDLE,
  ]),
  [ConversationState.SPEECH_DETECTED]: new Set([
    ConversationState.SPEECH_FINALIZING,
    ConversationState.PROCESSING,
    ConversationState.LISTENING,
    ConversationState.ERROR,
    ConversationState.STOPPED,
  ]),
  [ConversationState.SPEECH_FINALIZING]: new Set([
    ConversationState.PROCESSING,
    ConversationState.TRANSLATION_READY,
    ConversationState.LISTENING,
    ConversationState.ERROR,
    ConversationState.STOPPED,
  ]),
  [ConversationState.PROCESSING]: new Set([
    ConversationState.TRANSLATION_READY,
    ConversationState.SPEAKING,
    ConversationState.LISTENING,
    ConversationState.ERROR,
    ConversationState.STOPPED,
  ]),
  [ConversationState.TRANSLATION_READY]: new Set([
    ConversationState.SPEAKING,
    ConversationState.LISTENING,
    ConversationState.ERROR,
    ConversationState.STOPPED,
  ]),
  [ConversationState.SPEAKING]: new Set([
    ConversationState.LISTENING,
    ConversationState.SPEECH_DETECTED,
    ConversationState.ERROR,
    ConversationState.STOPPED,
    ConversationState.IDLE,
  ]),
  [ConversationState.ERROR]: new Set([
    ConversationState.LISTENING,
    ConversationState.IDLE,
    ConversationState.STOPPED,
  ]),
  [ConversationState.STOPPED]: new Set([
    ConversationState.IDLE,
    ConversationState.LISTENING,
  ]),
};

export const STATE_LABELS = Object.freeze({
  [ConversationState.IDLE]: 'Tap the orb to start conversation',
  [ConversationState.LISTENING]: 'Listening...',
  [ConversationState.SPEECH_DETECTED]: 'Speech detected...',
  [ConversationState.SPEECH_FINALIZING]: 'Finalizing speech...',
  [ConversationState.PROCESSING]: 'Translating...',
  [ConversationState.TRANSLATION_READY]: 'Translation ready...',
  [ConversationState.SPEAKING]: 'Speaking...',
  [ConversationState.ERROR]: 'Error — check status',
  [ConversationState.STOPPED]: 'Conversation ended',
});

export class ConversationStateMachine {
  constructor(onStateChange = null) {
    this.state = ConversationState.IDLE;
    this.onStateChange = onStateChange;
    this.turnMetrics = {
      speechEndedAt: null,
      translationReadyAt: null,
      playbackStartedAt: null,
      lastSpeechEndToPlaybackMs: null,
    };
  }

  canTransition(nextState) {
    if (nextState === this.state) return true;
    const allowed = VALID_TRANSITIONS[this.state];
    return Boolean(allowed && allowed.has(nextState));
  }

  transition(nextState, detail = {}) {
    if (!ConversationState[nextState]) {
      return false;
    }
    if (!this.canTransition(nextState)) {
      console.warn(`[ConversationState] Rejected invalid transition: ${this.state} -> ${nextState}`);
      return false;
    }

    const prevState = this.state;
    this.state = nextState;

    const now = performance.now ? performance.now() : Date.now();
    if (nextState === ConversationState.SPEECH_FINALIZING) {
      this.turnMetrics.speechEndedAt = now;
    } else if (nextState === ConversationState.TRANSLATION_READY) {
      this.turnMetrics.translationReadyAt = now;
    } else if (nextState === ConversationState.SPEAKING) {
      this.turnMetrics.playbackStartedAt = now;
      if (this.turnMetrics.speechEndedAt !== null) {
        this.turnMetrics.lastSpeechEndToPlaybackMs = Math.round(now - this.turnMetrics.speechEndedAt);
      }
    }

    if (this.onStateChange) {
      this.onStateChange(nextState, prevState, {
        label: detail.label || STATE_LABELS[nextState] || nextState,
        metrics: { ...this.turnMetrics },
        ...detail,
      });
    }
    return true;
  }

  reset() {
    this.state = ConversationState.IDLE;
    this.turnMetrics = {
      speechEndedAt: null,
      translationReadyAt: null,
      playbackStartedAt: null,
      lastSpeechEndToPlaybackMs: null,
    };
    if (this.onStateChange) {
      this.onStateChange(ConversationState.IDLE, null, {
        label: STATE_LABELS[ConversationState.IDLE],
        metrics: { ...this.turnMetrics },
      });
    }
  }
}
