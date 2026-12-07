/**
 * VoiceAffect Main Bootstrap & Event Controller
 * Integrates ApiClient, WebSocket, AudioCapture, Results, Research Insights,
 * History drawer, Settings modal, and Premium Voice workspace controls.
 */

import { ApiClient } from './api.js';
import { LiveWebSocketClient } from './websocket.js';
import { AudioCaptureManager, WaveformVisualizer } from './audio.js';
import { ResultsRenderer } from './results.js';
import { ResearchInsightsRenderer } from './research.js';
import { ProgressivePlaybackQueue } from './playback_queue.js';
import { VoiceStudioController } from './voice_studio.js';
import { initDotGridBackground } from './dot_grid.js';
import { ConversationState, ConversationStateMachine } from './conversation_state.js';
import { VADController } from './vad_controller.js';
import { TurnManager, VoiceState } from './turn_manager.js';

document.addEventListener('DOMContentLoaded', () => {
  const destroyDotGrid = initDotGridBackground('dotGridCanvas');
  window.addEventListener('beforeunload', destroyDotGrid, { once: true });
  // --- Appearance: explicit light / dark theme, independent of system changes ---
  const themeButton = document.getElementById('btnToggleTheme');
  const themeIcon = themeButton?.querySelector('.theme-toggle-icon');
  const themeLabel = themeButton?.querySelector('.theme-toggle-label');
  const applyTheme = (theme) => {
    document.documentElement.dataset.theme = theme;
    const isDark = theme === 'dark';
    if (themeIcon) themeIcon.textContent = isDark ? '☀' : '☾';
    if (themeLabel) themeLabel.textContent = isDark ? 'Light' : 'Dark';
    if (themeButton) {
      themeButton.setAttribute('aria-label', `Switch to ${isDark ? 'light' : 'dark'} theme`);
      themeButton.setAttribute('aria-pressed', String(isDark));
      themeButton.title = `Switch to ${isDark ? 'light' : 'dark'} theme`;
    }
  };
  let savedTheme = null;
  try { savedTheme = localStorage.getItem('voiceaffect-theme'); } catch (_) {}
  applyTheme(savedTheme === 'light' || savedTheme === 'dark'
    ? savedTheme
    : (window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  themeButton?.addEventListener('click', () => {
    const nextTheme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(nextTheme);
    try { localStorage.setItem('voiceaffect-theme', nextTheme); } catch (_) {}
  });

  // --- Service Instances ---
  const api = new ApiClient();
  const wsClient = new LiveWebSocketClient();
  const results = new ResultsRenderer();
  const research = new ResearchInsightsRenderer(api);
  research.init();

  const voiceStudio = new VoiceStudioController(api, {
    isLiveSessionActive: () => wsClient.isConnected
  });
  voiceStudio.init();

  // Opening editorial phrase in #sayText
  results.renderEditorialStage('Speak. Be heard in every language, in your own tone.', undefined, 'calm', 'en', true);

  // Progressive Audio Playback Queue (Phase 6)
  const toggleAutoPlay = document.getElementById('toggleAutoPlaySpeech');
  let echoTailTimer = null;
  const hearEmotionEl = document.getElementById('hearEmotion');

  const turnManager = new TurnManager({
    onInterrupt: ({ utteranceId }) => {
      playbackQueue.bumpGeneration();
      playbackQueue.stopAndClear({ preserveSequence: true });
      wsClient.sendInterrupt(utteranceId);
    },
  });

  const vadController = new VADController({
    endpointingSilenceMs: 800,
    onSpeechStart: ({ utteranceId }) => {
      turnManager.setState(VoiceState.USER_SPEAKING, { utteranceId, label: 'Listening to you...' });
    },
    onUtteranceEnd: ({ utteranceId }) => {
      turnManager.setState(VoiceState.PROCESSING, { utteranceId, label: 'Translating...' });
      wsClient.sendUtteranceEnd(utteranceId);
    },
    onBargeIn: ({ utteranceId }) => {
      turnManager.handleBargeIn(utteranceId);
    },
    onLevel: (rms) => {
      if (mainMicButton && document.body.dataset.voiceState === VoiceState.USER_SPEAKING) {
        const scale = Math.min(1.18, 1.0 + rms * 1.4);
        mainMicButton.style.setProperty('--orb-mic-scale', scale.toFixed(3));
      }
    },
  });

  const convState = new ConversationStateMachine((nextState, _prevState, detail) => {
    const label = detail?.label || '';
    const stateMap = {
      [ConversationState.IDLE]: VoiceState.IDLE,
      [ConversationState.LISTENING]: VoiceState.LISTENING,
      [ConversationState.SPEECH_DETECTED]: VoiceState.USER_SPEAKING,
      [ConversationState.SPEECH_FINALIZING]: VoiceState.PROCESSING,
      [ConversationState.PROCESSING]: VoiceState.PROCESSING,
      [ConversationState.TRANSLATION_READY]: VoiceState.PROCESSING,
      [ConversationState.SPEAKING]: VoiceState.SPEAKING_TRANSLATION,
      [ConversationState.ERROR]: VoiceState.ERROR,
      [ConversationState.STOPPED]: VoiceState.IDLE,
    };
    turnManager.setState(stateMap[nextState] || VoiceState.IDLE, { label });
    if (voiceStatusTitle && label) voiceStatusTitle.textContent = label;
    if (hearEmotionEl && label && nextState !== ConversationState.TRANSLATION_READY) {
      hearEmotionEl.textContent = label;
    }
    if (mainMicButton) {
      mainMicButton.classList.toggle('listening', nextState === ConversationState.LISTENING || nextState === ConversationState.SPEECH_DETECTED);
      mainMicButton.classList.toggle('processing', nextState === ConversationState.PROCESSING || nextState === ConversationState.SPEECH_FINALIZING);
    }
  });

  const playbackQueue = new ProgressivePlaybackQueue({
    maxQueueSize: 10,
    autoPlay: toggleAutoPlay ? toggleAutoPlay.checked : true,
    onStatusChange: (status) => {
      results.renderPlaybackQueueStatus(status);
    },
    onPlaybackStart: () => {
      if (echoTailTimer) {
        clearTimeout(echoTailTimer);
        echoTailTimer = null;
      }
      vadController.setPlaybackSpeaking(true);
      audioManager.setEchoSuppressed(true);
      convState.transition(ConversationState.SPEAKING, { label: 'Speaking...' });
    },
    onPlaybackComplete: () => {
      if (echoTailTimer) clearTimeout(echoTailTimer);
      echoTailTimer = setTimeout(() => {
        echoTailTimer = null;
        vadController.setPlaybackSpeaking(false);
        audioManager.setEchoSuppressed(false);
        if (audioManager.isRecording && !audioManager.isPaused) {
          convState.transition(ConversationState.LISTENING, { label: 'Listening again...' });
        }
      }, 250);
    },
    onAutoplayBlocked: () => {
      audioManager.setEchoSuppressed(false);
      results.showManualPlayPrompt();
    },
    onPlaybackError: ({ segmentId }) => {
      audioManager.setEchoSuppressed(false);
      results.showError(`Audio playback failed for segment #${segmentId}. Use Download WAV or Play Audio to retry.`);
      if (audioManager.isRecording && !audioManager.isPaused) {
        convState.transition(ConversationState.LISTENING, { label: 'Listening again...' });
      }
    }
  });

  if (toggleAutoPlay) {
    toggleAutoPlay.addEventListener('change', (e) => {
      playbackQueue.setAutoPlay(e.target.checked);
    });
  }

  // Canvas & Visualizer
  const canvasEl = document.getElementById('liveVisualizerCanvas');
  const visualizer = new WaveformVisualizer(canvasEl);

  // Audio Capture with Resampling & Device Disconnection Listener
  let recordedBlob = null;
  let zeroRmsStreak = 0;
  let silentMicWarned = false;
  const audioManager = new AudioCaptureManager(
    (pcmBuffer, rms, floatResampled) => {
      if (rms < 0.0001) {
        zeroRmsStreak += 1;
        if (zeroRmsStreak >= 15 && !silentMicWarned) {
          silentMicWarned = true;
          results.showError('Microphone input is silent (0.0 RMS). Check macOS/browser microphone permissions or unmute your input device.');
        }
      } else {
        zeroRmsStreak = 0;
        silentMicWarned = false;
      }

      // Feed client-side VAD & dispatch streaming 16kHz PCM chunk to active WebSocket
      if (wsClient.isConnected) {
        wsClient.sendAudioChunk(pcmBuffer);
        setPipelineStage('recording');
        if (floatResampled) {
          vadController.processFrame(floatResampled, 16000);
        } else if (rms >= 0.012 && convState.state === ConversationState.LISTENING) {
          convState.transition(ConversationState.SPEECH_DETECTED, { label: 'Speech detected...' });
        }
      }
    },
    () => {
      // Graceful device disconnection handler
      const btnStopLive = document.getElementById('btnStopLiveSpeech');
      if (btnStopLive) btnStopLive.click();
      results.showError('Microphone hardware disconnected. Please reconnect your input device.');
    },
    (formattedDuration, totalSeconds) => {
      if (audioManager.isRecording && !audioManager.isPaused) {
        const sub = document.getElementById('voiceStatusSubtitle');
        if (sub) {
          sub.textContent = `${formattedDuration} · Speak now in Hindi`;
        }
      }
    }
  );

  // --- Translation History Storage (Session) ---
  const historyListEl = document.getElementById('historyList');
  let translationHistory = [];

  function addHistoryItem(sourceText, translatedText, emotion = 'neutral', timestamp = new Date()) {
    if (!sourceText && !translatedText) return;
    const item = {
      id: Date.now(),
      source: sourceText,
      translated: translatedText,
      emotion: emotion || 'neutral',
      time: timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };
    translationHistory.unshift(item);
    renderHistory();
  }

  function renderHistory() {
    if (!historyListEl) return;
    if (translationHistory.length === 0) {
      historyListEl.innerHTML = `
        <div style="color: var(--color-text-tertiary); font-size: 13px; text-align: center; margin-top: 30px;">
          No translations in this session yet.
        </div>`;
      return;
    }

    historyListEl.innerHTML = translationHistory.map(h => `
      <div class="history-item-card" data-id="${h.id}">
        <div class="history-meta-row">
          <span>${h.time}</span>
          <span class="tag-badge">${h.emotion}</span>
        </div>
        <div class="history-text-source">${escapeHtml(h.source)}</div>
        <div class="history-text-translated">${escapeHtml(h.translated)}</div>
      </div>
    `).join('');
  }

  function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/[&<>'"]/g, tag => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
    }[tag] || tag));
  }

  // --- Navigation & Sections ---
  const navLinks = document.querySelectorAll('.nav-link');
  const sections = {
    landing: document.getElementById('sectionLanding'),
    workspace: document.getElementById('sectionWorkspace'),
    research: document.getElementById('sectionResearch')
  };

  function showSection(sectionKey) {
    Object.keys(sections).forEach((key) => {
      if (sections[key]) {
        sections[key].classList.toggle('active', key === sectionKey);
      }
    });
    navLinks.forEach((link) => {
      link.classList.toggle('active', link.dataset.section === sectionKey);
    });
    const sidebarItems = document.querySelectorAll('.sidebar-nav-item');
    sidebarItems.forEach(item => {
      if (item.dataset.section) {
        item.classList.toggle('active', item.dataset.section === sectionKey);
      }
    });
    if (sectionKey === 'research') {
      research.refreshAll();
    }
    if (typeof closeAllOverlays === 'function') {
      closeAllOverlays();
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  navLinks.forEach((link) => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const sec = link.dataset.section;
      if (sec) showSection(sec);
    });
  });

  const brandLink = document.getElementById('brandLink');
  if (brandLink) {
    brandLink.addEventListener('click', (e) => {
      e.preventDefault();
      showSection('workspace');
    });
  }

  // Landing Page CTAs (compatibility)
  const btnHeroStartLive = document.getElementById('btnHeroStartLive');
  if (btnHeroStartLive) {
    btnHeroStartLive.addEventListener('click', () => {
      showSection('workspace');
      switchWorkspaceTab('live');
    });
  }

  const btnHeroUpload = document.getElementById('btnHeroUpload');
  if (btnHeroUpload) {
    btnHeroUpload.addEventListener('click', () => {
      showSection('workspace');
      switchWorkspaceTab('upload');
    });
  }

  const btnHeroResearch = document.getElementById('btnHeroResearch');
  if (btnHeroResearch) {
    btnHeroResearch.addEventListener('click', () => {
      showSection('research');
    });
  }

  // --- Backend Health Check ---
  const backendPill = document.getElementById('backendStatusPill');
  const backendText = document.getElementById('backendStatusText');
  const deviceText = document.getElementById('deviceStatusText');

  async function checkHealth() {
    try {
      const health = await api.checkHealth();
      if (health.status === 'healthy') {
        backendPill.className = 'status-pill-green';
        backendText.textContent = 'Backend connected';
        if (health.device) {
          deviceText.textContent = health.device.toUpperCase() === 'MPS' ? 'Apple Silicon (MPS)' : health.device.toUpperCase();
        }
        research.updateModelStatus(health);
      } else {
        backendPill.className = 'status-indicator-pill';
        backendText.textContent = 'Backend Offline';
        deviceText.textContent = 'Unavailable';
      }
    } catch {
      backendPill.className = 'status-indicator-pill';
      backendText.textContent = 'Connecting...';
    }
  }
  checkHealth();
  setInterval(checkHealth, 20000);

  // --- Workspace Mode Tabs ---
  const tabLive = document.getElementById('tabWorkspaceLive');
  const tabUpload = document.getElementById('tabWorkspaceUpload');
  const viewLive = document.getElementById('viewWorkspaceLive');
  const viewUpload = document.getElementById('viewWorkspaceUpload');

  function switchWorkspaceTab(mode) {
    tabLive.classList.toggle('active', mode === 'live');
    tabUpload.classList.toggle('active', mode === 'upload');
    tabLive.setAttribute('aria-selected', mode === 'live');
    tabUpload.setAttribute('aria-selected', mode === 'upload');

    viewLive.style.display = mode === 'live' ? 'inline-flex' : 'none';
    viewUpload.style.display = mode === 'upload' ? 'block' : 'none';
  }

  tabLive.addEventListener('click', () => switchWorkspaceTab('live'));
  tabUpload.addEventListener('click', () => switchWorkspaceTab('upload'));

  // --- Language Direction & Swap ---
  const languageSelect = document.getElementById('selectLanguageDirection');
  const btnSwapLang = document.getElementById('btnSwapLanguage');
  const pillLangSource = document.getElementById('pillLangSource');
  const pillLangTarget = document.getElementById('pillLangTarget');

  function updateLanguagePills() {
    if (!languageSelect) return;
    const val = languageSelect.value;
    if (val === 'en_to_hi') {
      if (pillLangSource) pillLangSource.textContent = 'English';
      if (pillLangTarget) pillLangTarget.textContent = 'Hindi';
    } else {
      if (pillLangSource) pillLangSource.textContent = 'Hindi';
      if (pillLangTarget) pillLangTarget.textContent = 'English';
    }
  }

  if (btnSwapLang) {
    btnSwapLang.addEventListener('click', () => {
      if (!languageSelect) return;
      const current = languageSelect.value;
      if (current === 'hi_to_en' || current === 'auto') {
        languageSelect.value = 'en_to_hi';
      } else {
        languageSelect.value = 'hi_to_en';
      }
      updateLanguagePills();
    });
  }

  // --- Pipeline Stage Tracker ---
  const stageSteps = {
    idle: document.getElementById('stageIdle'),
    recording: document.getElementById('stageRecording'),
    asr: document.getElementById('stageAsr'),
    ser: document.getElementById('stageSer'),
    nmt: document.getElementById('stageNmt'),
    tts: document.getElementById('stageTts'),
    done: document.getElementById('stageDone')
  };

  function setPipelineStage(activeStage) {
    Object.keys(stageSteps).forEach((k) => {
      const el = stageSteps[k];
      if (!el) return;
      el.classList.remove('active', 'completed');
    });

    const order = ['idle', 'recording', 'asr', 'ser', 'nmt', 'tts', 'done'];
    const activeIdx = order.indexOf(activeStage);

    order.forEach((k, idx) => {
      const el = stageSteps[k];
      if (!el) return;
      if (idx < activeIdx) el.classList.add('completed');
      else if (idx === activeIdx) el.classList.add('active');
    });
  }

  // --- Dynamic Voice Workspace Status ---
  const voiceStatusTitle = document.getElementById('voiceStatusTitle');
  const voiceStatusSubtitle = document.getElementById('voiceStatusSubtitle');
  const mainMicButton = document.getElementById('mainMicButton');
  const visualizerOverlay = document.getElementById('visualizerStatusOverlay');

  // --- Live Microphone & WebSocket Integration ---
  const btnStartLive = document.getElementById('btnStartLiveSpeech');
  const btnPauseLive = document.getElementById('btnPauseLiveSpeech');
  const btnStopLive = document.getElementById('btnStopLiveSpeech');
  const btnFlushLive = document.getElementById('btnFlushLiveSpeech');
  const recIndicator = document.getElementById('recPulseIndicator');

  // Wire Central Big Mic Button
  if (mainMicButton) {
    mainMicButton.addEventListener('click', () => {
      if (!audioManager.isRecording) {
        btnStartLive.click();
      } else {
        btnStopLive.click();
      }
    });
  }

  // Wire WebSocket Event Callbacks
  wsClient.onStatusChangeCallback = (status) => {
    results.renderWsStatus(status);
    if (status === 'connected') {
      btnFlushLive.disabled = false;
    } else if (status === 'disconnected' || status === 'error') {
      btnFlushLive.disabled = true;
    }
  };

  wsClient.onMessageCallback = (msg) => {
    if (msg.type === 'recording_started' || msg.type === 'session_acknowledged') {
      console.log(`[LiveTranslate] Recording/Session initialized: ${msg.session_id} (gen ${msg.generation_id})`);
      playbackQueue.setSession(msg.session_id, msg.generation_id, true);
      if (voiceStatusSubtitle) voiceStatusSubtitle.textContent = 'Streaming speech... Speak naturally';
    } else if (msg.type === 'audio_chunk_received') {
      if (msg.in_speech && convState.state === ConversationState.LISTENING) {
        convState.transition(ConversationState.SPEECH_DETECTED, { label: 'Speech detected...' });
      }
      console.debug(`[LiveTranslate] Chunk #${msg.chunk_index} received (RMS: ${msg.rms})`);
    } else if (msg.type === 'partial_transcript') {
      results.renderPartialTranscript(msg.source_transcript);
      setPipelineStage('asr');
    } else if (msg.type === 'final_transcript') {
      results.hidePartialTranscript();
      setPipelineStage('ser');
      convState.transition(ConversationState.PROCESSING, { label: 'Translating...' });
    } else if (msg.type === 'emotion_updated' || msg.type === 'emotion_update') {
      setPipelineStage('nmt');
      console.log(`[LiveTranslate] Emotion smoothed: ${msg.detected_emotion} (Valence: ${msg.valence}, Arousal: ${msg.arousal})`);
    } else if (msg.type === 'translation_completed') {
      setPipelineStage('tts');
      console.log(`[LiveTranslate] Translation complete: "${msg.translated_text}" via ${msg.provider} (${msg.latency_ms}ms)`);
    } else if (msg.type === 'audio_ready') {
      convState.transition(ConversationState.TRANSLATION_READY, { label: 'Speaking...' });
      if (msg.audio_base64) {
        playbackQueue.enqueueSegment(msg.segment_id, msg.audio_base64, true, {
          sessionId: msg.session_id,
          generationId: msg.generation_id
        });
      } else if (msg.audio_url) {
        playbackQueue.enqueueSegment(msg.segment_id, msg.audio_url, false, {
          sessionId: msg.session_id,
          generationId: msg.generation_id
        });
      }
    } else if (msg.type === 'translation_error') {
      results.showError(msg.message || 'Translation failed. Check Sarvam API billing/credits.');
      if (mainMicButton) {
        mainMicButton.classList.remove('processing');
        mainMicButton.classList.toggle('recording', audioManager.isRecording);
      }
      if (audioManager.isRecording && !audioManager.isPaused) {
        convState.transition(ConversationState.LISTENING, { label: 'Listening again...' });
      }
    } else if (msg.type === 'tts_error') {
      results.showError(msg.message || 'Translation completed, but speech generation failed.');
      if (audioManager.isRecording && !audioManager.isPaused) {
        convState.transition(ConversationState.LISTENING, { label: 'Listening again...' });
      }
    } else if (msg.type === 'translation_chunk') {
      results.hidePartialTranscript();
      setPipelineStage('done');
      results.renderSuccess(msg, recordedBlob, false);
      if (msg.translation_status === 'failed' || (msg.source_transcript && !msg.translated_text)) {
        results.showError(msg.translation_error || 'Translation failed for this speech segment.');
      }

      if (mainMicButton) {
        mainMicButton.classList.remove('processing');
        mainMicButton.classList.toggle('recording', audioManager.isRecording);
      }

      // Add to session history
      addHistoryItem(msg.source_transcript, msg.translated_text, msg.detected_emotion);

      if (msg.audio_base64) {
        playbackQueue.enqueueSegment(msg.segment_id, msg.audio_base64, true, {
          sessionId: msg.session_id,
          generationId: msg.generation_id
        });
      } else if (msg.audio_url) {
        playbackQueue.enqueueSegment(msg.segment_id, msg.audio_url, false, {
          sessionId: msg.session_id,
          generationId: msg.generation_id
        });
      } else if (audioManager.isRecording && !audioManager.isPaused) {
        convState.transition(ConversationState.LISTENING, { label: 'Listening again...' });
      }
    } else if (msg.type === 'cancelled') {
      results.hidePartialTranscript();
      playbackQueue.bumpGeneration(msg.generation_id);
      playbackQueue.stopAndClear();
      audioManager.setEchoSuppressed(false);
      setPipelineStage('idle');
      if (audioManager.isRecording && !audioManager.isPaused) {
        convState.transition(ConversationState.LISTENING, { label: 'Listening...' });
      }
    } else if (msg.type === 'processing_error' || msg.type === 'error') {
      if (msg.segment_id) {
        playbackQueue.skipSegment(msg.segment_id);
      }
      audioManager.setEchoSuppressed(false);
      convState.transition(ConversationState.ERROR, { label: 'Error — check status' });
      results.showError(`Live Streaming Error (${msg.error_code || 'WS'}): ${msg.message}`);
      if (mainMicButton) mainMicButton.classList.remove('recording', 'processing');
    }
  };

  // Start Live Speech
  btnStartLive.addEventListener('click', async () => {
    try {
      const langDir = languageSelect ? languageSelect.value : 'hi_to_en';
      let srcLang = 'hi';
      let tgtLang = 'en';
      if (langDir === 'en_to_hi') {
        srcLang = 'en';
        tgtLang = 'hi';
      }

      results.resetSessionDisplay('Listening...', srcLang === 'hi' ? 'Speak naturally in Hindi' : 'Speak naturally in English');
      await wsClient.connect(null, srcLang, tgtLang, false, voiceStudio.getActiveVoiceConfig());
      voiceStudio._renderSummary();

      const analyser = await audioManager.start();
      visualizer.attachAnalyser(analyser);
      visualizer.start();

      btnStartLive.disabled = true;
      btnPauseLive.disabled = false;
      btnStopLive.disabled = false;
      btnFlushLive.disabled = false;

      if (mainMicButton) {
        mainMicButton.classList.add('recording');
        mainMicButton.classList.remove('processing');
        mainMicButton.setAttribute('aria-pressed', 'true');
        mainMicButton.setAttribute('aria-label', 'Stop speaking');
      }
      if (voiceStatusTitle) voiceStatusTitle.textContent = 'Listening...';
      if (voiceStatusSubtitle) {
        voiceStatusSubtitle.textContent = srcLang === 'hi' ? 'Speak naturally in Hindi' : 'Speak naturally in English';
      }

      recIndicator.style.display = 'inline-flex';
      if (visualizerOverlay) visualizerOverlay.style.display = 'none';
      setPipelineStage('recording');
      convState.transition(ConversationState.LISTENING, { label: 'Listening...' });

    } catch (err) {
      wsClient.disconnect();
      if (audioManager.isRecording) audioManager.stop();
      alert(`Could not start live translation: ${err.message}`);
      btnStartLive.disabled = false;
      results.showError(`Live Translation Startup Failed: ${err.message}`);
    }
  });

  // Mute / Unmute Microphone
  btnPauseLive.addEventListener('click', () => {
    if (!audioManager.isPaused) {
      audioManager.pause();
      btnPauseLive.textContent = 'Unmute';
      recIndicator.style.opacity = '0.5';
      if (voiceStatusSubtitle) voiceStatusSubtitle.textContent = 'Microphone muted';
    } else {
      audioManager.resume();
      if (playbackQueue.currentAudio && playbackQueue.currentAudio.paused) {
        playbackQueue.currentAudio.play().catch(() => {});
      }
      btnPauseLive.textContent = 'Mute';
      recIndicator.style.opacity = '1.0';
      if (voiceStatusSubtitle) voiceStatusSubtitle.textContent = 'Listening... Speak naturally';
    }
  });

  // End Conversation
  btnStopLive.addEventListener('click', () => {
    if (echoTailTimer) {
      clearTimeout(echoTailTimer);
      echoTailTimer = null;
    }
    recordedBlob = audioManager.stop();
    visualizer.stop();
    wsClient.stopSession();
    playbackQueue.stopAndClear({ preserveSequence: true });
    results.hidePartialTranscript();

    btnStartLive.disabled = false;
    btnPauseLive.disabled = true;
    btnPauseLive.textContent = 'Mute';
    btnStopLive.disabled = true;
    btnFlushLive.disabled = true;

    if (mainMicButton) {
      mainMicButton.classList.remove('recording', 'listening');
      mainMicButton.classList.add('processing');
      mainMicButton.setAttribute('aria-pressed', 'false');
      mainMicButton.setAttribute('aria-label', 'Start speaking');
    }
    convState.transition(ConversationState.STOPPED, { label: 'Conversation ended' });
    if (voiceStatusSubtitle) voiceStatusSubtitle.textContent = 'Processing any final speech...';

    recIndicator.style.display = 'none';
    if (visualizerOverlay) visualizerOverlay.style.display = 'block';
    setPipelineStage('asr');
  });

  // Flush / Force-Process Current Utterance
  btnFlushLive.addEventListener('click', () => {
    wsClient.flush();
    setPipelineStage('asr');
  });

  // --- New Translation Action Button ---
  const btnNewTranslation = document.getElementById('btnNewTranslation');
  if (btnNewTranslation) {
    btnNewTranslation.addEventListener('click', () => {
      if (audioManager.isRecording) {
        btnStopLive.click();
      }
      showSection('workspace');
      switchWorkspaceTab('live');

      // Reset displayed texts & stage
      results.resetSessionDisplay();
      results.renderEditorialStage('Speak. Be heard in every language, in your own tone.', undefined, 'calm', 'en', true);
      if (voiceStatusTitle) voiceStatusTitle.textContent = 'Start a conversation';
      if (voiceStatusSubtitle) voiceStatusSubtitle.textContent = 'Your microphone is ready';
      if (mainMicButton) mainMicButton.classList.remove('recording', 'processing');

      const origPlayer = document.getElementById('originalAudioPlayer');
      const genPlayer = document.getElementById('generatedAudioPlayer');
      if (origPlayer) { origPlayer.pause(); origPlayer.style.display = 'none'; }
      if (genPlayer) { genPlayer.pause(); genPlayer.style.display = 'none'; }

      setPipelineStage('idle');
    });
  }

  // --- Copy Text Buttons ---
  function setupCopyButton(btnId, targetElId) {
    const btn = document.getElementById(btnId);
    if (!btn) return;
    btn.addEventListener('click', async () => {
      const target = document.getElementById(targetElId);
      if (!target) return;
      const text = target.textContent.trim();
      if (!text || text.includes('will appear here')) return;

      try {
        await navigator.clipboard.writeText(text);
        btn.classList.add('copied');
        btn.innerHTML = `
          <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.5">
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          Copied!`;
        setTimeout(() => {
          btn.classList.remove('copied');
          btn.innerHTML = `
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
            </svg>
            Copy`;
        }, 1500);
      } catch (err) {
        console.error('Clipboard copy failed:', err);
      }
    });
  }

  setupCopyButton('btnCopySource', 'sourceTranscriptText');
  setupCopyButton('btnCopyTranslated', 'translatedTranscriptText');

  // --- Drawer & Modal Controls ---
  const backdrop = document.getElementById('drawerBackdrop');
  const historyDrawer = document.getElementById('historyDrawer');
  const settingsModal = document.getElementById('settingsModal');
  const appSidebar = document.getElementById('appSidebar');

  function closeAllOverlays() {
    if (historyDrawer) historyDrawer.classList.remove('open');
    if (settingsModal) settingsModal.classList.remove('open');
    if (appSidebar) appSidebar.classList.remove('open');
    if (backdrop) backdrop.classList.remove('open');
  }

  if (backdrop) backdrop.addEventListener('click', closeAllOverlays);

  // History Drawer
  const navItemHistory = document.getElementById('navItemHistory');
  const btnCloseHistory = document.getElementById('btnCloseHistory');
  const btnClearHistory = document.getElementById('btnClearHistory');

  if (navItemHistory) {
    navItemHistory.addEventListener('click', () => {
      renderHistory();
      if (historyDrawer) historyDrawer.classList.add('open');
      if (backdrop) backdrop.classList.add('open');
    });
  }

  if (btnCloseHistory) btnCloseHistory.addEventListener('click', closeAllOverlays);

  if (btnClearHistory) {
    btnClearHistory.addEventListener('click', () => {
      translationHistory = [];
      renderHistory();
    });
  }

  // Settings Modal
  const navItemSettings = document.getElementById('navItemSettings');
  const btnHeaderSettings = document.getElementById('btnHeaderSettings');
  const btnCloseSettings = document.getElementById('btnCloseSettings');
  const btnSaveSettings = document.getElementById('btnSaveSettings');
  const modalToggleAutoPlay = document.getElementById('modalToggleAutoPlay');

  function openSettings() {
    if (modalToggleAutoPlay && toggleAutoPlay) {
      modalToggleAutoPlay.checked = toggleAutoPlay.checked;
    }
    if (settingsModal) settingsModal.classList.add('open');
    if (backdrop) backdrop.classList.add('open');
  }

  if (navItemSettings) navItemSettings.addEventListener('click', openSettings);
  if (btnHeaderSettings) btnHeaderSettings.addEventListener('click', openSettings);
  if (btnCloseSettings) btnCloseSettings.addEventListener('click', closeAllOverlays);
  if (btnSaveSettings) {
    btnSaveSettings.addEventListener('click', () => {
      if (modalToggleAutoPlay && toggleAutoPlay) {
        toggleAutoPlay.checked = modalToggleAutoPlay.checked;
        playbackQueue.setAutoPlay(modalToggleAutoPlay.checked);
      }
      closeAllOverlays();
    });
  }

  // Studio Drawer Toggle & Close
  const btnToggleSidebar = document.getElementById('btnToggleSidebar');
  const btnCloseSidebarDrawer = document.getElementById('btnCloseSidebarDrawer');
  const btnToggleVoiceStudio = document.getElementById('btnToggleVoiceStudio');

  function toggleStudioDrawer(forceOpen = null) {
    if (!appSidebar) return;
    const nextOpen = forceOpen !== null ? forceOpen : !appSidebar.classList.contains('open');
    appSidebar.classList.toggle('open', nextOpen);
    if (backdrop) backdrop.classList.toggle('open', nextOpen);
    if (btnToggleSidebar) btnToggleSidebar.setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
    if (btnToggleVoiceStudio) btnToggleVoiceStudio.setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
  }

  if (btnToggleSidebar) {
    btnToggleSidebar.addEventListener('click', () => toggleStudioDrawer());
  }
  if (btnCloseSidebarDrawer) {
    btnCloseSidebarDrawer.addEventListener('click', closeAllOverlays);
  }
  if (btnToggleVoiceStudio) {
    btnToggleVoiceStudio.addEventListener('click', () => {
      const panel = document.getElementById('voiceStudioPanel');
      if (panel) panel.style.display = 'block';
      toggleStudioDrawer(true);
    });
  }
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeAllOverlays();
  });

  // --- Upload Recording Mode ---
  const dropzoneEl = document.getElementById('uploadDropzone');
  const fileInputEl = document.getElementById('audioFileInput');
  const fileSelectedBox = document.getElementById('fileSelectedBox');
  const selectedFileName = document.getElementById('selectedFileName');
  const btnClearSelectedFile = document.getElementById('btnClearSelectedFile');
  const btnProcessUploadedAudio = document.getElementById('btnProcessUploadedAudio');
  let currentUploadedFile = null;

  dropzoneEl.addEventListener('click', () => fileInputEl.click());

  dropzoneEl.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzoneEl.classList.add('dragover');
  });

  dropzoneEl.addEventListener('dragleave', () => {
    dropzoneEl.classList.remove('dragover');
  });

  dropzoneEl.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzoneEl.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  });

  fileInputEl.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleFileSelection(e.target.files[0]);
    }
  });

  function handleFileSelection(file) {
    const validExtensions = ['.wav', '.mp3', '.m4a', '.ogg', '.flac', '.webm', '.mp4'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!validExtensions.includes(ext)) {
      results.showError(`Invalid file format '${ext}'. Supported: ${validExtensions.join(', ')}`);
      return;
    }

    if (file.size > 25 * 1024 * 1024) {
      results.showError('File exceeds 25MB maximum upload limit.');
      return;
    }

    currentUploadedFile = file;
    selectedFileName.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)`;
    fileSelectedBox.style.display = 'flex';
    btnProcessUploadedAudio.disabled = false;
  }

  if (btnClearSelectedFile) {
    btnClearSelectedFile.addEventListener('click', () => {
      currentUploadedFile = null;
      fileInputEl.value = '';
      fileSelectedBox.style.display = 'none';
      btnProcessUploadedAudio.disabled = true;
    });
  }

  btnProcessUploadedAudio.addEventListener('click', async () => {
    if (!currentUploadedFile) return;

    btnProcessUploadedAudio.disabled = true;
    btnProcessUploadedAudio.textContent = 'Processing Pipeline...';
    setPipelineStage('asr');

    const dir = languageSelect ? languageSelect.value : 'hi_to_en';
    let sLang = 'hi';
    let tLang = 'en';
    if (dir === 'en_to_hi') {
      sLang = 'en';
      tLang = 'hi';
    }

    try {
      setPipelineStage('ser');
      const response = await api.translateAudioFile(
        currentUploadedFile,
        sLang,
        tLang,
        true,
        voiceStudio.getActiveVoiceConfig()
      );
      setPipelineStage('done');
      results.renderSuccess(response, currentUploadedFile, toggleAutoPlay ? toggleAutoPlay.checked : true);

      // Add to session history
      addHistoryItem(response.source_transcript, response.translated_text, response.detected_emotion);

    } catch (err) {
      setPipelineStage('idle');
      results.showError(`Translation Error: ${err.message}`, () => {
        btnProcessUploadedAudio.click();
      });
    } finally {
      btnProcessUploadedAudio.disabled = false;
      btnProcessUploadedAudio.textContent = 'Translate Audio File';
    }
  });

  // Tab visibility safeguard: resume suspended AudioContext on return
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && audioManager.audioContext && audioManager.audioContext.state === 'suspended') {
      audioManager.audioContext.resume().catch(() => {});
    }
  });
});
