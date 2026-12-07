/**
 * VoiceAffect Voice & Accent Studio Controller (Phase 24B.2)
 * Manages VoiceConfig state, backend capability discovery, dynamic controls,
 * localStorage persistence, and non-overlapping live voice previews.
 */

const STORAGE_KEY = 'voiceaffect_voice_config_v1';

const DEFAULT_PREVIEW_TEXT = {
  en: 'Hello! This is a preview of your selected voice and accent settings.',
  hi: 'नमस्ते! यह आपकी चुनी हुई आवाज़ और उच्चारण सेटिंग्स का पूर्वावलोकन है।'
};

export function createDefaultVoiceConfig(language = 'en') {
  return {
    mode: 'default',
    provider: 'auto',
    language: language || 'en',
    accent: null,
    voice_id: null,
    pitch_offset: 0.0,
    speed_multiplier: 1.0,
    expressiveness: 1.0,
    pause_scale: 1.0
  };
}

export class VoiceStudioController {
  constructor(apiClient, options = {}) {
    this.api = apiClient;
    this.onConfigChange = options.onConfigChange || (() => {});
    this.isLiveSessionActive = options.isLiveSessionActive || (() => false);

    this.capabilities = null;
    this.isLoadingCapabilities = false;
    this.capabilitiesError = null;

    this.activeConfig = this._loadStoredConfig() || createDefaultVoiceConfig('en');
    this.hasCustomConfig = this._isNonDefaultConfig(this.activeConfig);
    this.draftConfig = { ...this.activeConfig };

    this._previewAudio = null;
    this._previewRequestId = 0;

    this._cacheElements();
    this._bindEvents();
  }

  _cacheElements() {
    this.els = {
      panel: document.getElementById('voiceStudioPanel'),
      toggleBtn: document.getElementById('btnToggleVoiceStudio'),
      closeBtn: document.getElementById('btnCloseVoiceStudio'),
      statusBanner: document.getElementById('voiceStudioCapStatus'),
      retryCapsBtn: document.getElementById('btnRetryVoiceCaps'),
      modeDefaultBtn: document.getElementById('btnVoiceModeDefault'),
      modeCustomBtn: document.getElementById('btnVoiceModeCustom'),
      langSelect: document.getElementById('voiceStudioLang'),
      providerSelect: document.getElementById('voiceStudioProvider'),
      accentSelect: document.getElementById('voiceStudioAccent'),
      voiceSelect: document.getElementById('voiceStudioVoice'),
      pitchSlider: document.getElementById('voiceStudioPitch'),
      pitchValue: document.getElementById('voiceStudioPitchVal'),
      pitchHint: document.getElementById('voiceStudioPitchHint'),
      speedSlider: document.getElementById('voiceStudioSpeed'),
      speedValue: document.getElementById('voiceStudioSpeedVal'),
      speedHint: document.getElementById('voiceStudioSpeedHint'),
      exprSlider: document.getElementById('voiceStudioExpressiveness'),
      exprValue: document.getElementById('voiceStudioExpressivenessVal'),
      exprHint: document.getElementById('voiceStudioExpressivenessHint'),
      pauseSlider: document.getElementById('voiceStudioPause'),
      pauseValue: document.getElementById('voiceStudioPauseVal'),
      pauseHint: document.getElementById('voiceStudioPauseHint'),
      providerNotes: document.getElementById('voiceStudioProviderNotes'),
      previewText: document.getElementById('voiceStudioPreviewText'),
      previewBtn: document.getElementById('btnPreviewVoice'),
      stopPreviewBtn: document.getElementById('btnStopPreviewVoice'),
      previewStatus: document.getElementById('voiceStudioPreviewStatus'),
      applyBtn: document.getElementById('btnApplyVoiceConfig'),
      resetBtn: document.getElementById('btnResetVoiceConfig'),
      summaryBadge: document.getElementById('voiceStudioSummaryBadge'),
      workspaceSummary: document.getElementById('voiceStudioWorkspaceSummary'),
      sessionHint: document.getElementById('voiceStudioSessionHint')
    };
  }

  _bindEvents() {
    const {
      toggleBtn,
      closeBtn,
      retryCapsBtn,
      modeDefaultBtn,
      langSelect,
      providerSelect,
      accentSelect,
      voiceSelect,
      pitchSlider,
      speedSlider,
      exprSlider,
      pauseSlider,
      previewBtn,
      stopPreviewBtn,
      applyBtn,
      resetBtn
    } = this.els;

    if (toggleBtn && !this.els.panel?.closest('#appSidebar')) {
      toggleBtn.addEventListener('click', () => this.togglePanel());
    }
    if (closeBtn) {
      closeBtn.addEventListener('click', () => this.togglePanel(false));
    }
    if (retryCapsBtn) {
      retryCapsBtn.addEventListener('click', () => this.loadCapabilities());
    }
    if (modeDefaultBtn) {
      modeDefaultBtn.addEventListener('click', () => {
        this.draftConfig.mode = 'default';
        this._renderAll();
      });
    }
    if (langSelect) {
      langSelect.addEventListener('change', (e) => {
        this.draftConfig.language = e.target.value;
        this.draftConfig.accent = null;
        this.draftConfig.voice_id = null;
        if (this.els.previewText) {
          this.els.previewText.value = DEFAULT_PREVIEW_TEXT[this.draftConfig.language] || DEFAULT_PREVIEW_TEXT.en;
        }
        this._renderDynamicOptions();
        this._renderSummary();
      });
    }
    if (providerSelect) {
      providerSelect.addEventListener('change', (e) => {
        this.draftConfig.provider = e.target.value;
        this.draftConfig.accent = null;
        this.draftConfig.voice_id = null;
        this._renderDynamicOptions();
        this._renderCapabilityControls();
        this._renderSummary();
      });
    }
    if (accentSelect) {
      accentSelect.addEventListener('change', (e) => {
        this.draftConfig.accent = e.target.value || null;
        this._renderSummary();
      });
    }
    if (voiceSelect) {
      voiceSelect.addEventListener('change', (e) => {
        this.draftConfig.voice_id = e.target.value || null;
        this._renderSummary();
      });
    }
    if (pitchSlider) {
      pitchSlider.addEventListener('input', (e) => {
        this.draftConfig.pitch_offset = parseFloat(e.target.value);
        this._renderSliderValues();
      });
    }
    if (speedSlider) {
      speedSlider.addEventListener('input', (e) => {
        this.draftConfig.speed_multiplier = parseFloat(e.target.value);
        this._renderSliderValues();
      });
    }
    if (exprSlider) {
      exprSlider.addEventListener('input', (e) => {
        this.draftConfig.expressiveness = parseFloat(e.target.value);
        this._renderSliderValues();
      });
    }
    if (pauseSlider) {
      pauseSlider.addEventListener('input', (e) => {
        this.draftConfig.pause_scale = parseFloat(e.target.value);
        this._renderSliderValues();
      });
    }
    if (previewBtn) {
      previewBtn.addEventListener('click', () => this.previewCurrentDraft());
    }
    if (stopPreviewBtn) {
      stopPreviewBtn.addEventListener('click', () => this.stopPreviewAudio());
    }
    if (applyBtn) {
      applyBtn.addEventListener('click', () => this.applyDraft());
    }
    if (resetBtn) {
      resetBtn.addEventListener('click', () => this.resetDefaults());
    }
  }

  async init() {
    this._renderAll();
    await this.loadCapabilities();
  }

  togglePanel(forceOpen = null) {
    if (!this.els.panel) return;
    if (this.els.panel.closest('#appSidebar')) {
      this.els.panel.style.display = 'block';
      if (!this.capabilities && !this.isLoadingCapabilities) {
        this.loadCapabilities();
      }
      return;
    }
    const isOpen = this.els.panel.style.display !== 'none';
    const nextOpen = forceOpen !== null ? forceOpen : !isOpen;
    this.els.panel.style.display = nextOpen ? 'block' : 'none';
    if (this.els.toggleBtn) {
      this.els.toggleBtn.setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
    }
    if (nextOpen && !this.capabilities && !this.isLoadingCapabilities) {
      this.loadCapabilities();
    }
  }

  async loadCapabilities() {
    this.isLoadingCapabilities = true;
    this.capabilitiesError = null;
    this._renderCapabilityStatus();

    try {
      this.capabilities = await this.api.getVoiceCapabilities();
      this.capabilitiesError = null;
    } catch (err) {
      this.capabilitiesError = err.message || 'Failed to load voice capabilities';
    } finally {
      this.isLoadingCapabilities = false;
      this._renderAll();
    }
  }

  _getResolvedProviderKey(providerKey = null) {
    const key = providerKey || this.draftConfig.provider || 'auto';
    if (!this.capabilities || !this.capabilities.providers) return null;
    if (key === 'auto') {
      return this.capabilities.default_provider || Object.keys(this.capabilities.providers)[0] || null;
    }
    return this.capabilities.providers[key] ? key : null;
  }

  _getProviderCapability(providerKey = null) {
    const resolved = this._getResolvedProviderKey(providerKey);
    if (!resolved || !this.capabilities || !this.capabilities.providers) return null;
    return this.capabilities.providers[resolved] || null;
  }

  _renderAll() {
    this._renderCapabilityStatus();
    this._renderProviderSelect();
    if (this.els.langSelect) {
      this.els.langSelect.value = this.draftConfig.language || 'en';
    }
    if (this.els.previewText && !this.els.previewText.value.trim()) {
      this.els.previewText.value = DEFAULT_PREVIEW_TEXT[this.draftConfig.language] || DEFAULT_PREVIEW_TEXT.en;
    }
    this._renderDynamicOptions();
    this._renderCapabilityControls();
    this._renderSliderValues();
    this._renderSummary();
  }

  _renderCapabilityStatus() {
    const { statusBanner, retryCapsBtn } = this.els;
    if (!statusBanner) return;

    if (this.isLoadingCapabilities) {
      statusBanner.className = 'voice-studio-status loading';
      statusBanner.textContent = 'Loading voice providers & capabilities...';
      if (retryCapsBtn) retryCapsBtn.style.display = 'none';
    } else if (this.capabilitiesError) {
      statusBanner.className = 'voice-studio-status error';
      statusBanner.textContent = `Capabilities unavailable (${this.capabilitiesError}). Using safe defaults.`;
      if (retryCapsBtn) retryCapsBtn.style.display = 'inline-flex';
    } else if (this.capabilities) {
      const def = this.capabilities.default_provider || 'sarvam';
      statusBanner.className = 'voice-studio-status ready';
      statusBanner.textContent = `Connected · Default provider: ${def}`;
      if (retryCapsBtn) retryCapsBtn.style.display = 'none';
    }
  }

  _renderProviderSelect() {
    const sel = this.els.providerSelect;
    if (!sel) return;

    const current = this.draftConfig.provider || 'auto';
    const providers = this.capabilities?.providers || {};
    const options = [
      `<option value="auto">Auto (Default: ${this.capabilities?.default_provider || 'sarvam'})</option>`
    ];

    Object.entries(providers).forEach(([key, cap]) => {
      const statusTag = cap.available ? '' : ' (Unavailable)';
      const defTag = cap.is_default ? ' ★' : '';
      options.push(
        `<option value="${key}" ${!cap.available ? 'disabled' : ''}>${cap.display_name}${defTag}${statusTag}</option>`
      );
    });

    sel.innerHTML = options.join('');
    sel.value = current;
  }

  _renderDynamicOptions() {
    const cap = this._getProviderCapability();
    const lang = this.draftConfig.language || 'en';

    if (this.els.accentSelect) {
      const accents = (cap && cap.accents && cap.accents[lang]) ? cap.accents[lang] : [];
      const opts = ['<option value="">Provider Default</option>'];
      accents.forEach((acc) => {
        opts.push(`<option value="${acc}">${acc}</option>`);
      });
      this.els.accentSelect.innerHTML = opts.join('');
      this.els.accentSelect.value = accents.includes(this.draftConfig.accent) ? this.draftConfig.accent : '';
      this.els.accentSelect.disabled = accents.length === 0;
    }

    if (this.els.voiceSelect) {
      const voices = (cap && cap.voices && cap.voices[lang]) ? cap.voices[lang] : [];
      const opts = ['<option value="">Provider Default</option>'];
      voices.forEach((v) => {
        opts.push(`<option value="${v}">${v}</option>`);
      });
      this.els.voiceSelect.innerHTML = opts.join('');
      this.els.voiceSelect.value = voices.includes(this.draftConfig.voice_id) ? this.draftConfig.voice_id : '';
      this.els.voiceSelect.disabled = voices.length === 0;
    }
  }

  _renderCapabilityControls() {
    const cap = this._getProviderCapability();
    const limits = cap?.parameter_limits || {};
    const providerName = cap?.display_name || 'Selected provider';

    this._configureSlider(
      this.els.pitchSlider,
      this.els.pitchHint,
      cap ? cap.supports_pitch : true,
      limits.pitch_range || [-0.5, 0.5],
      this.draftConfig.pitch_offset,
      `${providerName} does not support pitch control`
    );

    this._configureSlider(
      this.els.speedSlider,
      this.els.speedHint,
      cap ? cap.supports_speed : true,
      limits.speed_range || [0.5, 2.0],
      this.draftConfig.speed_multiplier,
      `${providerName} does not support speaking-rate control`
    );

    this._configureSlider(
      this.els.exprSlider,
      this.els.exprHint,
      cap ? cap.supports_expressiveness : true,
      limits.expressiveness_range || [0.0, 1.0],
      this.draftConfig.expressiveness,
      `${providerName} does not support expressiveness tuning`
    );

    this._configureSlider(
      this.els.pauseSlider,
      this.els.pauseHint,
      cap ? cap.supports_pause_control : true,
      limits.pause_range || [0.5, 2.0],
      this.draftConfig.pause_scale,
      `${providerName} does not support pause duration scaling`
    );

    if (this.els.providerNotes) {
      const notes = cap?.notes || [];
      this.els.providerNotes.textContent = notes.length > 0 ? notes.join(' · ') : '';
      this.els.providerNotes.style.display = notes.length > 0 ? 'block' : 'none';
    }
  }

  _configureSlider(slider, hintEl, supported, range, value, unsupportedMsg) {
    if (!slider) return;
    const min = Array.isArray(range) && range.length >= 2 ? range[0] : 0;
    const max = Array.isArray(range) && range.length >= 2 ? range[1] : 1;
    slider.min = String(min);
    slider.max = String(max);
    const clamped = Math.min(max, Math.max(min, Number(value)));
    slider.value = String(clamped);
    slider.disabled = !supported;
    if (hintEl) {
      hintEl.textContent = supported ? '' : unsupportedMsg;
      hintEl.style.display = supported ? 'none' : 'block';
    }
  }

  _renderSliderValues() {
    if (this.els.pitchValue) {
      const p = Number(this.draftConfig.pitch_offset);
      this.els.pitchValue.textContent = `${p > 0 ? '+' : ''}${p.toFixed(2)}`;
    }
    if (this.els.speedValue) {
      this.els.speedValue.textContent = `${Number(this.draftConfig.speed_multiplier).toFixed(2)}x`;
    }
    if (this.els.exprValue) {
      this.els.exprValue.textContent = `${Math.round(Number(this.draftConfig.expressiveness) * 100)}%`;
    }
    if (this.els.pauseValue) {
      this.els.pauseValue.textContent = `${Number(this.draftConfig.pause_scale).toFixed(2)}x`;
    }
  }

  _renderSummary() {
    const summaryText = this.getSummaryLabel();
    if (this.els.summaryBadge) {
      this.els.summaryBadge.textContent = summaryText;
    }
    if (this.els.workspaceSummary) {
      this.els.workspaceSummary.textContent = summaryText;
    }
    if (this.els.sessionHint) {
      this.els.sessionHint.style.display = this.isLiveSessionActive() ? 'block' : 'none';
    }
  }

  getSummaryLabel() {
    if (!this.hasCustomConfig) {
      return 'Voice: Auto (Default)';
    }
    const cfg = this.activeConfig;
    const parts = [
      cfg.provider === 'auto' ? 'Auto' : cfg.provider,
      cfg.voice_id || cfg.accent || (cfg.language ? cfg.language.toUpperCase() : 'Default'),
      `${Number(cfg.speed_multiplier).toFixed(2)}x`
    ];
    return `Voice: ${parts.join(' · ')}`;
  }

  applyDraft() {
    this.activeConfig = { ...this.draftConfig, mode: 'default' };
    this.hasCustomConfig = this._isNonDefaultConfig(this.activeConfig);
    this._saveStoredConfig(this.activeConfig);
    this._renderSummary();
    this.onConfigChange(this.getActiveVoiceConfig());
    this._setPreviewStatus('Voice settings saved for upcoming translations.', 'ready');
  }

  resetDefaults() {
    this.stopPreviewAudio();
    const lang = this.draftConfig.language || 'en';
    this.draftConfig = createDefaultVoiceConfig(lang);
    this.activeConfig = createDefaultVoiceConfig(lang);
    this.hasCustomConfig = false;
    this._clearStoredConfig();
    this._renderAll();
    this.onConfigChange(null);
    this._setPreviewStatus('Reset to default voice settings.', 'ready');
  }

  /**
   * Returns a VoiceConfig object matching backend/app/schemas/voice.py,
   * or null when the user has not customized settings (preserving legacy defaults).
   */
  getActiveVoiceConfig() {
    if (!this.hasCustomConfig) {
      return null;
    }
    return this._sanitizeConfigForApi(this.activeConfig);
  }

  _sanitizeConfigForApi(cfg) {
    return {
      mode: 'default',
      provider: cfg.provider || 'auto',
      language: cfg.language || null,
      accent: cfg.accent || null,
      voice_id: cfg.voice_id || null,
      pitch_offset: Number(cfg.pitch_offset ?? 0.0),
      speed_multiplier: Number(cfg.speed_multiplier ?? 1.0),
      expressiveness: Number(cfg.expressiveness ?? 1.0),
      pause_scale: Number(cfg.pause_scale ?? 1.0)
    };
  }

  stopPreviewAudio() {
    if (this._previewAudio) {
      try {
        this._previewAudio.pause();
        this._previewAudio.currentTime = 0;
      } catch (e) {
        // ignore audio cleanup errors
      }
      this._previewAudio = null;
    }
    if (this.els.stopPreviewBtn) {
      this.els.stopPreviewBtn.disabled = true;
    }
  }

  async previewCurrentDraft() {
    this.stopPreviewAudio();
    const requestId = ++this._previewRequestId;
    const lang = this.draftConfig.language || 'en';
    const text = (this.els.previewText?.value || '').trim() || DEFAULT_PREVIEW_TEXT[lang] || DEFAULT_PREVIEW_TEXT.en;
    const previewConfig = this._sanitizeConfigForApi(this.draftConfig);

    if (this.els.previewBtn) this.els.previewBtn.disabled = true;
    this._setPreviewStatus('Generating voice preview...', 'loading');

    try {
      const resp = await this.api.previewVoice(text, lang, previewConfig);
      if (requestId !== this._previewRequestId) return;

      const audioSrc = resp.audio_base64
        ? `data:audio/wav;base64,${resp.audio_base64}`
        : resp.audio_url;

      if (!audioSrc) {
        throw new Error('No audio returned by TTS provider.');
      }

      const audio = new Audio(audioSrc);
      this._previewAudio = audio;
      if (this.els.stopPreviewBtn) this.els.stopPreviewBtn.disabled = false;

      audio.onended = () => {
        if (this._previewAudio === audio) {
          this._previewAudio = null;
          if (this.els.stopPreviewBtn) this.els.stopPreviewBtn.disabled = true;
          this._setPreviewStatus('Preview finished.', 'ready');
        }
      };
      audio.onerror = () => {
        if (this._previewAudio === audio) {
          this._previewAudio = null;
          if (this.els.stopPreviewBtn) this.els.stopPreviewBtn.disabled = true;
          this._setPreviewStatus('Failed to play preview audio.', 'error');
        }
      };

      await audio.play();
      this._setPreviewStatus('Playing voice preview...', 'ready');
    } catch (err) {
      if (requestId !== this._previewRequestId) return;
      this._setPreviewStatus(`Preview failed: ${err.message}`, 'error');
    } finally {
      if (requestId === this._previewRequestId && this.els.previewBtn) {
        this.els.previewBtn.disabled = false;
      }
    }
  }

  _setPreviewStatus(msg, state = 'ready') {
    const el = this.els.previewStatus;
    if (!el) return;
    el.textContent = msg;
    el.className = `voice-studio-preview-status ${state}`;
  }

  _isNonDefaultConfig(cfg) {
    if (!cfg) return false;
    return (
      (cfg.provider && cfg.provider !== 'auto') ||
      Boolean(cfg.accent) ||
      Boolean(cfg.voice_id) ||
      Math.abs(Number(cfg.pitch_offset ?? 0) - 0.0) > 0.01 ||
      Math.abs(Number(cfg.speed_multiplier ?? 1) - 1.0) > 0.01 ||
      Math.abs(Number(cfg.expressiveness ?? 1.0) - 1.0) > 0.01 ||
      Math.abs(Number(cfg.pause_scale ?? 1) - 1.0) > 0.01
    );
  }

  _loadStoredConfig() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return {
        ...createDefaultVoiceConfig(parsed.language || 'en'),
        ...parsed,
        mode: 'default'
      };
    } catch (e) {
      return null;
    }
  }

  _saveStoredConfig(cfg) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(this._sanitizeConfigForApi(cfg)));
    } catch (e) {
      // ignore storage quota/privacy errors
    }
  }

  _clearStoredConfig() {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch (e) {
      // ignore
    }
  }
}
