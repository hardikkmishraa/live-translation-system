/**
 * VoiceAffect Progressive Speech Playback Queue (Phase 6)
 * Manages ordered progressive audio playback for translated speech segments.
 *
 * Guarantees:
 *  - Strict monotonic segment ordering (prevents out-of-order execution)
 *  - Single-channel serialized playback (no audio overlapping)
 *  - Bounded memory growth (bounded FIFO buffer with URL revocation)
 *  - Graceful recovery on segment decoding failure
 *  - Immediate cancellation & cleanup on session stop
 */

export class ProgressivePlaybackQueue {
  constructor(options = {}) {
    this.maxQueueSize = options.maxQueueSize || 10;
    this.stallTimeoutMs = options.stallTimeoutMs || 15000;
    this.onStatusChange = options.onStatusChange || null;
    this.onPlaybackStart = options.onPlaybackStart || null;
    this.onPlaybackComplete = options.onPlaybackComplete || null;
    this.onAutoplayBlocked = options.onAutoplayBlocked || null;
    this.onPlaybackError = options.onPlaybackError || null;
    this.autoPlay = options.autoPlay !== undefined ? options.autoPlay : true;

    this.queue = [];             // Array of { segmentId, generationId, blobUrl, enqueuedAt }
    this.currentPlaying = null;  // Currently playing segment item
    this.currentAudio = null;    // Active HTMLAudioElement for instant interruption
    this.stallTimer = null;
    this.isPlaying = false;
    this.expectedNextSegmentId = 1;
    this.stashedOutOfOrder = new Map(); // Stashes future segments if arrived early
    this.sessionId = null;
    this.generationId = 0;
    this.seenSegments = new Set(); // Deduplicates audio_ready + translation_chunk
  }

  setSession(sessionId, generationId = null, resetSequence = false) {
    const sessionChanged = sessionId && this.sessionId && sessionId !== this.sessionId;
    this.sessionId = sessionId || null;
    if (generationId !== null && generationId !== undefined) {
      this.generationId = Number(generationId);
    }
    if (resetSequence || sessionChanged) {
      this.expectedNextSegmentId = 1;
      this.seenSegments.clear();
      this.stashedOutOfOrder.clear();
    }
  }

  bumpGeneration(newGenerationId = null) {
    this.generationId = (newGenerationId !== null && newGenerationId !== undefined)
      ? Number(newGenerationId)
      : this.generationId + 1;
  }

  setAutoPlay(enabled) {
    this.autoPlay = Boolean(enabled);
  }

  enqueueSegment(segmentId, audioBlobOrBase64, isBase64 = true, meta = {}) {
    if (!this.autoPlay) {
      console.log(`[PlaybackQueue] Auto-play is disabled. Segment #${segmentId} stashed for manual replay.`);
      return false;
    }

    // Reject stale audio from a previous session or cancelled generation
    if (meta.sessionId && this.sessionId && meta.sessionId !== this.sessionId) {
      console.warn(`[PlaybackQueue] Dropped stale segment #${segmentId} from old session ${meta.sessionId}.`);
      return false;
    }
    if (meta.generationId !== undefined && meta.generationId !== null && Number(meta.generationId) !== this.generationId) {
      console.warn(`[PlaybackQueue] Dropped cancelled segment #${segmentId} (gen ${meta.generationId} != ${this.generationId}).`);
      return false;
    }

    const numericSegId = Number(segmentId) || this.expectedNextSegmentId;
    const dedupKey = `${this.generationId}:${numericSegId}`;
    if (this.seenSegments.has(dedupKey)) {
      return false;
    }
    this.seenSegments.add(dedupKey);
    if (this.seenSegments.size > 200) {
      const oldestKey = this.seenSegments.values().next().value;
      this.seenSegments.delete(oldestKey);
    }

    // Convert to Blob URL
    let blobUrl = null;
    if (isBase64) {
      const blob = this._base64ToBlob(audioBlobOrBase64, 'audio/wav');
      blobUrl = URL.createObjectURL(blob);
    } else if (audioBlobOrBase64 instanceof Blob) {
      blobUrl = URL.createObjectURL(audioBlobOrBase64);
    } else if (typeof audioBlobOrBase64 === 'string') {
      blobUrl = audioBlobOrBase64;
    }

    if (!blobUrl) return false;

    const item = {
      segmentId: numericSegId,
      generationId: this.generationId,
      blobUrl: blobUrl,
      enqueuedAt: Date.now()
    };

    // Stash or enqueue in strict sequential order
    if (item.segmentId > this.expectedNextSegmentId) {
      console.warn(`[PlaybackQueue] Segment #${item.segmentId} arrived early (expected #${this.expectedNextSegmentId}). Stashing.`);
      this.stashedOutOfOrder.set(item.segmentId, item);
      return true;
    }

    this._pushToQueue(item);
    this._drainStashed();

    // Trigger playback loop if idle
    if (!this.isPlaying) {
      this._playNext();
    }
    return true;
  }

  skipSegment(segmentId) {
    const numId = Number(segmentId);
    if (!numId) return;
    if (numId === this.expectedNextSegmentId) {
      this.expectedNextSegmentId += 1;
      this._drainStashed();
      if (!this.isPlaying && this.queue.length > 0) {
        this._playNext();
      }
    }
  }

  _pushToQueue(item) {
    // Memory limit safety: if queue exceeds max capacity, drop oldest non-playing item
    if (this.queue.length >= this.maxQueueSize) {
      const dropped = this.queue.shift();
      if (dropped && dropped.blobUrl && dropped.blobUrl.startsWith('blob:')) {
        URL.revokeObjectURL(dropped.blobUrl);
      }
      console.warn(`[PlaybackQueue] Queue full. Dropped segment #${dropped ? dropped.segmentId : 'unknown'}`);
    }

    this.queue.push(item);
    this.expectedNextSegmentId = Math.max(this.expectedNextSegmentId, item.segmentId + 1);
    this._notify();
  }

  _drainStashed() {
    while (this.stashedOutOfOrder.has(this.expectedNextSegmentId)) {
      const item = this.stashedOutOfOrder.get(this.expectedNextSegmentId);
      this.stashedOutOfOrder.delete(this.expectedNextSegmentId);
      this._pushToQueue(item);
    }
  }

  _playNext() {
    if (this.queue.length === 0) {
      const wasPlaying = this.isPlaying;
      this.isPlaying = false;
      this.currentPlaying = null;
      this._notify();
      if (wasPlaying && this.onPlaybackComplete) {
        this.onPlaybackComplete();
      }
      return;
    }

    const wasIdle = !this.isPlaying;
    this.isPlaying = true;
    const item = this.queue.shift();
    this.currentPlaying = item;
    this._notify();
    if (wasIdle && this.onPlaybackStart) {
      this.onPlaybackStart({ segmentId: item.segmentId, generationId: item.generationId });
    }

    const audio = new Audio();
    audio.src = item.blobUrl;
    audio.preload = 'auto';
    this.currentAudio = audio;
    const itemGen = item.generationId;
    let settled = false;

    const finalizeAndAdvance = () => {
      if (settled) return;
      settled = true;
      if (this.stallTimer) {
        clearTimeout(this.stallTimer);
        this.stallTimer = null;
      }
      if (this.currentAudio === audio) {
        this.currentAudio = null;
      }
      // Clean up temporary blob URL to prevent memory leaks
      if (item.blobUrl && item.blobUrl.startsWith('blob:')) {
        URL.revokeObjectURL(item.blobUrl);
      }
      audio.onended = null;
      audio.onerror = null;
      if (itemGen !== this.generationId) {
        this.isPlaying = false;
        this.currentPlaying = null;
        this._notify();
        return;
      }
      this._playNext();
    };

    // Watchdog prevents queue freeze if browser fails to fire onended (Cicada waitPlayed pattern)
    this.stallTimer = setTimeout(() => {
      console.warn(`[PlaybackQueue] Playback watchdog triggered for segment #${item.segmentId}.`);
      try { audio.pause(); } catch (_) {}
      finalizeAndAdvance();
    }, this.stallTimeoutMs);

    audio.onloadedmetadata = () => {
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        if (this.stallTimer) clearTimeout(this.stallTimer);
        const boundedMs = Math.max(3000, Math.round((audio.duration + 3.0) * 1000));
        this.stallTimer = setTimeout(() => {
          console.warn(`[PlaybackQueue] Playback duration watchdog triggered for segment #${item.segmentId}.`);
          try { audio.pause(); } catch (_) {}
          finalizeAndAdvance();
        }, boundedMs);
      }
    };

    audio.onended = () => {
      finalizeAndAdvance();
    };

    audio.onerror = (e) => {
      console.error(`[PlaybackQueue] Playback failed for segment #${item.segmentId}:`, e);
      if (this.onPlaybackError) {
        this.onPlaybackError({ segmentId: item.segmentId, event: e });
      }
      finalizeAndAdvance();
    };

    audio.play().catch((playErr) => {
      console.warn(`[PlaybackQueue] Browser autoplay policy prevented playback for segment #${item.segmentId}:`, playErr);
      if (this.onAutoplayBlocked) {
        this.onAutoplayBlocked({ segmentId: item.segmentId, error: playErr });
      }
      finalizeAndAdvance();
    });
  }

  stopAndClear(options = {}) {
    const preserveSequence = Boolean(options && options.preserveSequence);
    this.isPlaying = false;
    this.currentPlaying = null;
    if (this.stallTimer) {
      clearTimeout(this.stallTimer);
      this.stallTimer = null;
    }
    if (this.currentAudio) {
      try {
        this.currentAudio.pause();
        this.currentAudio.onended = null;
        this.currentAudio.onerror = null;
        this.currentAudio.src = '';
      } catch (_) {}
      this.currentAudio = null;
    }

    // Revoke all pending queue URLs
    while (this.queue.length > 0) {
      const item = this.queue.shift();
      if (item.blobUrl && item.blobUrl.startsWith('blob:')) {
        URL.revokeObjectURL(item.blobUrl);
      }
    }

    // Revoke all stashed items
    for (const item of this.stashedOutOfOrder.values()) {
      if (item.blobUrl && item.blobUrl.startsWith('blob:')) {
        URL.revokeObjectURL(item.blobUrl);
      }
    }
    this.stashedOutOfOrder.clear();
    if (!preserveSequence) {
      this.seenSegments.clear();
      this.expectedNextSegmentId = 1;
    }
    this._notify();
  }

  getStatus() {
    return {
      isPlaying: this.isPlaying,
      queueLength: this.queue.length,
      currentPlayingSegmentId: this.currentPlaying ? this.currentPlaying.segmentId : null,
      stashedCount: this.stashedOutOfOrder.size
    };
  }

  _notify() {
    if (this.onStatusChange) {
      this.onStatusChange(this.getStatus());
    }
  }

  _base64ToBlob(base64Data, contentType = 'audio/wav') {
    const byteCharacters = atob(base64Data);
    const byteArrays = [];
    const sliceSize = 512;
    for (let offset = 0; offset < byteCharacters.length; offset += sliceSize) {
      const slice = byteCharacters.slice(offset, offset + sliceSize);
      const byteNumbers = new Array(slice.length);
      for (let i = 0; i < slice.length; i++) {
        byteNumbers[i] = slice.charCodeAt(i);
      }
      byteArrays.push(new Uint8Array(byteNumbers));
    }
    return new Blob(byteArrays, { type: contentType });
  }
}
