# Phase 24A: Adaptive Voice & Accent Control Architecture Audit

**Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness (Hindi $\leftrightarrow$ English)  
**Date:** December 7, 2026  
**Scope:** Architecture audit only. No production code, packages, models, API keys, or SER checkpoints were modified. Japanese integration is explicitly out of scope.

---

## 1. Existing TTS Architecture Assessment

### Current Pipeline & Provider Chain
- **Orchestrator (`backend/app/models/tts.py` — `EmotionPreservingTTS`)**:
  - Supports `hi` and `en` (`SUPPORTED_LANGUAGES = {"hi", "en"}`).
  - Chains three providers implementing `BaseTTSProvider` (`backend/app/models/tts_base.py`):
    1. `SarvamTTSProvider` (`backend/app/models/tts_sarvam.py`, primary when `TTS_ENGINE=sarvam`)
    2. `EdgeTTSProvider` (`backend/app/models/tts_edge.py`, secondary — currently `edge_tts` is not installed in `venv`, as confirmed by `/api/v1/health`: `"edge_available": false`)
    3. `MacOSTTSProvider` (`backend/app/models/tts_macos.py`, offline fallback via `/usr/bin/say`)
- **Emotion-Conditioned Prosody (`backend/app/models/emotion_preservation.py` — `LatentDepthEmotionPreserver`)**:
  - Computes `EmotionPreservationPlan` (`pitch_multiplier`, `rate_multiplier`, `volume_multiplier`, `gating_weight_z`, `detected_gender`, `user_consent_granted`) using confidence gating:
    - 4-class IEMOCAP (`en`): neutral below `0.35`, soft blend `0.35–0.50`, full `>= 0.50`.
    - 8-class Vishal B. (`hi`): neutral below `0.22`, soft blend `0.22–0.40`, full `>= 0.40`.
- **Configuration (`backend/app/config.py`)**:
  - Static env vars only (`TTS_ENGINE`, `SARVAM_TTS_MODEL`, `TTS_VOICE_HI_FEMALE`, `TTS_VOICE_HI_MALE`, `TTS_VOICE_EN_FEMALE`, `TTS_VOICE_EN_MALE`, `EDGE_TTS_VOICE_*`, `VOICE_PITCH_MODULATION`, `VOICE_RATE_MODULATION`).
  - No per-request or user-level voice customization schema exists in `AudioUpload` / WebSocket `session_start` / `capabilities.py`.
- **Frontend (`frontend/index.html`)**:
  - The Settings Modal (`#settingsModal`) currently exposes only two toggles: `#modalToggleAutoPlay` and `#modalConsentVoiceCloning` (consent flag is wired, but no voice-cloning or accent/pitch/rate UI exists).

### Architectural Gaps Identified
1. **`BaseTTSProvider.synthesize()` contract is too narrow**: Accepts only `(text, target_lang, preservation_plan, speaker_gender)` — no structured `VoiceConfig` (mode, accent/locale, base speaker override, user pitch/rate/expressiveness offsets, pause/duration hints, or `voice_profile_id`).
2. **Sarvam Speaker Selection overrides user choice**: `SarvamTTSProvider._select_speaker()` hard-maps `(lang, gender, emotion)` to `SPEAKER_PERSONAS`, ignoring any user-selected voice or accent preference.
3. **No capability advertisement**: `/api/v1/capabilities` does not expose available TTS providers, accents, voices, or supported slider ranges, so the vanilla JS UI cannot dynamically hide unsupported controls.

---

## 2. Hindi and English TTS Provider Comparison

| Dimension | Sarvam AI (`bulbul:v4-flash` / `bulbul:v3`) | Microsoft Edge-TTS (`edge-tts`) | macOS Native (`say` / `AVSpeechSynthesizer`) | **OmniVoice (`k2-fsa/OmniVoice` v0.2.1)** |
| :--- | :--- | :--- | :--- | :--- |
| **Execution** | Cloud REST API (`api.sarvam.ai/text-to-speech`) | Cloud WebSocket (unofficial Edge endpoint) | Local macOS binary (`/usr/bin/say`) | Local PyTorch Diffusion LM (`mps` / `cpu` / `cuda`) |
| **Hindi (`hi`) Support** | Native `hi-IN`, 8+ expressive personas | `hi-IN-SwaraNeural`, `hi-IN-MadhurNeural` | `Lekha` (F), `Rishi` (M, `en-IN`/system) | Trained on `117.17 hrs` Hindi (`hi` / `hin`) |
| **English (`en`) Support** | Native `en-IN` (Indian English) | Multi-accent (`en-US`, `en-GB`, `en-AU`, `en-IN`, `en-CA`, etc.) | `Samantha` (`en-US`), `Daniel` (`en-GB`), `Rishi` (`en-IN`) | Trained on `206,061.1 hrs` English (`en` / `eng`) |
| **Pitch Control** | Verified: `pitch` offset `[-0.5, 0.5]` | Verified: SSML `pitch` (`+XHz` / `-XHz`) | Verified: `scipy.signal.resample` post-process | Verified: `instruct` qualitative (`very low` to `very high pitch`) |
| **Speed / Duration Control** | Verified: `pace` `[0.50, 2.00]` | Verified: SSML `rate` (`+X%` / `-X%`) | Verified: `-r <WPM>` (`100–300` WPM) | Verified: `speed` float + exact `duration` (s) |
| **Pause / Expressiveness** | `loudness` `[0.5, 2.0]` + emotion personas | `volume` (`+X%`), punctuation pauses; `edge-tts` Python lib lacks native `<mstts:express-as>` styles | Fixed acoustic units; no expressive style | Inline tags (`[laughter]`, `[sigh]`, `[surprise-*]`), `guidance_scale`, `num_step` |
| **Zero-Shot Voice Cloning** | **No** (fixed preset speakers) | **No** | **No** | **Yes** (`ref_audio` 3–10 s + `VoiceClonePrompt` `.pt`) |
| **Latency (16GB M-Mac)** | Verified: **~590–1,037 ms** | ~500–1,200 ms (network dependent) | ~200–500 ms (local) | **Unbenchmarked on M-series MPS** (RTF 0.025 claimed on GPU) |
| **License / Terms** | Commercial API (per-key quota) | Unofficial MS endpoint; non-commercial / gray area for prod SLA | Apple macOS OS built-in | **Apache-2.0** (permissive commercial use) |

---

## 3. Accent-Tuning Feasibility (Default Mode)

Users can customize voices **without uploading any audio** by layering user preferences (`VoiceTuningConfig`) on top of `LatentDepthEmotionPreserver`:

- **Hindi & English Accent / Dialect Selection**:
  - **English accents**:
    - `en-IN` (Indian English): Supported natively by **Sarvam** (`en-IN`), **Edge-TTS** (`en-IN-NeerjaNeural`, `en-IN-PrabhatNeural`), and **macOS** (`Rishi`).
    - `en-US` / `en-GB` / `en-AU`: Supported by **Edge-TTS** (`en-US-JennyNeural`/`GuyNeural`, `en-GB-SoniaNeural`/`RyanNeural`, `en-AU-NatashaNeural`) and **macOS** (`Samantha`, `Daniel`, `Karen`). *(Sarvam only accepts `en-IN`.)*
    - **OmniVoice** Voice Design (`instruct`): supports `american accent`, `british accent`, `australian accent`, `canadian accent`, `indian accent` for English text (trained on ZH/EN).
  - **Hindi dialects/accents**:
    - Standard `hi-IN` is supported by **Sarvam** (multiple regional/stylistic personas: conversational, narration, reels, documentary, stories), **Edge-TTS** (`hi-IN-SwaraNeural`, `hi-IN-MadhurNeural`), and **macOS** (`Lekha`).
    - *Important distinction*: Neither Sarvam, Edge-TTS, nor OmniVoice exposes explicit named Hindi regional dialects (e.g., Bhojpuri, Awadhi, Haryanvi) as verified selectable parameters. In Default Mode, Hindi "style/accent" maps honestly to **speaker persona + prosody tuning** (conversational vs. formal narration vs. expressive).
- **Pitch, Speaking-Rate, Pause & Expressiveness Control**:
  - **Composed Prosody Formula**: Combine `EmotionPreservationPlan` (driven by SER + confidence gating $z_l$) with user `VoiceTuningConfig` offsets, clamped to safe provider bounds:
    - `final_rate = clamp(emotion_rate * user_speed_multiplier, 0.50, 2.00)`
    - `final_pitch = clamp(emotion_pitch + user_pitch_semitone_offset, 0.70, 1.40)`
    - `final_expressiveness = clamp(emotion_gating_z * user_expressiveness_scale, 0.0, 1.0)` (controls how strongly SER modulates pitch/rate/persona vs. neutral baseline).
  - **Pause & Duration Control**: Pre-synthesis text punctuation normalization (comma/ellipsis insertion for natural phrasing) for Sarvam/Edge-TTS/macOS, plus `speed`/`duration` for OmniVoice if enabled.

---

## 4. Custom Voice Cloning Feasibility (Optional Mode)

### Workflow Isolation
Custom Voice Cloning must operate in a **separate mode (`voice_mode = "cloned"`)** completely independent of accent tuning:
- When `voice_mode == "cloned"` and `voice_profile_id` is selected, accent/voice-persona selectors are hidden/bypassed, and the user does **not** need to touch pitch/speed sliders.
- `LatentDepthEmotionPreserver` can still optionally apply gentle `speed`/`volume` emotion conditioning (or be toggled via Expressiveness) while preserving the cloned speaker's timbre.

### Profile Lifecycle
1. **Upload & Validation**: Accept 3–10 s `.wav`/`.mp3`/`.m4a` sample (normalized to mono 16/24 kHz via existing `ffmpeg_utils.py`, SNR/duration validated).
2. **Consent Gate**: Require explicit affirmative consent (`consent_confirmed == true`) + ownership attestation before creating a profile.
3. **Pre-Encoded Profile Storage**: Store locally under `data/voice_profiles/<profile_id>/` (excluded from Git via `.gitignore`):
   - `metadata.json` (`profile_id`, `name`, `language`, `duration_sec`, `created_at`, `provider="omnivoice"`, `consent_timestamp`)
   - `prompt.pt` (precomputed `VoiceClonePrompt` via `model.create_voice_clone_prompt(...)`, eliminating reference audio re-encoding and Whisper auto-transcription on every live utterance).
   - `preview.wav` (cached short synthesis sample for instant UI preview).
4. **Management**: `GET /api/v1/voices/profiles`, `POST /api/v1/voices/profiles`, `POST /api/v1/voices/profiles/{id}/preview`, `DELETE /api/v1/voices/profiles/{id}`.

### Alternatives Evaluated for Hindi & English Cloning
- **OmniVoice (`k2-fsa/OmniVoice`)**: Apache-2.0, zero-shot cloning from 3–10 s clip, supports `hi` and `en`, runs locally on Apple Silicon `mps`.
- **Coqui XTTS-v2**: Supports `en` and `hi` (`~1.8 GB`), *but* **Coqui Public Model License (CPML) is non-commercial** unless licensed separately, and Coqui as a company shut down.
- **Fish Speech / OpenAudio-S1**: Strong English/CJK, limited Hindi support, and heavier multi-component pipeline.
- **Sarvam AI / Edge-TTS / macOS**: Do **not** support user-uploaded zero-shot voice cloning.
- **Conclusion**: **OmniVoice** is the strongest open-source, commercially permissive (Apache-2.0) candidate for local Hindi & English voice cloning.

---

## 5. OmniVoice Evaluation (Verified vs. Unverified)

| Criterion | Verified Facts (from `k2-fsa/OmniVoice` repo) | Caveats / Unverified Assumptions |
| :--- | :--- | :--- |
| **Language Coverage** | Supports 600+ languages (`docs/languages.md`): `en` = **206,061.1 hrs**, `hi` = **117.17 hrs**. | Hindi has ~1,750× less training data than English; Hindi pronunciation & prosody quality must be empirically tested before making it primary for Hindi. |
| **Voice Cloning** | Zero-shot from 3–10 s `ref_audio`; supports saving `VoiceClonePrompt.pt` for session reuse. Cross-lingual cloning carries the reference audio's accent. | Cross-lingual Hindi-ref $\to$ English-speech accent transfer may sound heavily accented; needs listening evaluation. |
| **Emotion & Prosody** | Supports `speed`, `duration`, `guidance_scale`, `num_step` (`16`–`32`), `instruct` (`pitch`, `whisper`), and inline tags (`[laughter]`, `[sigh]`, `[surprise-*]`). | Does **not** accept categorical emotion labels (`angry`, `sad`, `happy`) in `instruct`. Emotion conditioning must map SER output to `speed` + `instruct` pitch/tags or rely on reference clip emotion. |
| **Apple Silicon Compatibility** | Explicitly documents `device_map="mps"`, `dtype=torch.float16` (`README.md`). | `WeTextProcessing` (`pynini`) has no macOS ARM wheel (`conda` required); leave `normalize_text=False` or use `num2words`/regex normalization. |
| **Streaming & Latency** | Utterance-level `model.generate(...)` (non-streaming); claims `RTF 0.025` on GPU. | **Unbenchmarked on 16 GB Apple Silicon MPS**; cold load time, peak RSS, and real-time latency on M-series Mac must be measured in Phase 24B before live WebSocket use. |
| **License** | **Apache-2.0** (`LICENSE`, `pyproject.toml`). | Model weights on HuggingFace (`k2-fsa/OmniVoice`) should also be checked for any separate model-card terms at download time. |

---

## 6. Proposed Modular Backend Architecture

Preserve FastAPI (`backend/app/`) and existing SER/ASR/NMT modules; introduce clean separation of concerns:

1. **Voice Configuration Schema (`backend/app/schemas/voice.py`)**:
   - `VoiceMode = Literal["default", "cloned"]`
   - `VoiceTuningConfig`: `accent` (e.g. `en-IN`, `en-US`, `en-GB`, `hi-IN`), `voice_id` (optional preset speaker), `pitch_offset` (`-0.5` to `+0.5`), `speed_multiplier` (`0.7` to `1.4`), `expressiveness` (`0.0` to `1.0`), `pause_scale` (`0.8` to `1.5`).
   - `VoiceSelectionRequest`: `mode`, `provider` (`auto`, `sarvam`, `edge_tts`, `macos_native`, `omnivoice`), `tuning: Optional[VoiceTuningConfig]`, `cloned_profile_id: Optional[str]`.
2. **Accent & Parameter Tuning + Emotion Composition (`backend/app/models/emotion_preservation.py`)**:
   - Keep `LatentDepthEmotionPreserver.compute_preservation_plan(...)` producing the base SER-conditioned plan, then apply a pure helper `apply_voice_tuning(plan, tuning)` that scales emotion deltas by `tuning.expressiveness` and composes user `pitch_offset` / `speed_multiplier` cleanly.
3. **Custom Voice Profile Store (`backend/app/services/voice_profiles.py`)**:
   - File-backed local manager under `data/voice_profiles/` with strict path-traversal protection, consent verification, CRUD operations, and lazy `VoiceClonePrompt` loading.
4. **TTS Provider Adapters (`backend/app/models/tts_*.py`)**:
   - Extend `BaseTTSProvider` with optional `voice_config: Optional[VoiceSelectionRequest] = None` and `get_capabilities() -> Dict[str, Any]` (defaulting to `None` so all existing callers & tests remain 100% backward compatible).
   - Add `OmniVoiceTTSProvider` (`backend/app/models/tts_omnivoice.py`) behind an optional lazy feature flag (`ENABLE_OMNIVOICE=false` by default) serialized by `_model_thread_lock` on MPS.
5. **REST & WebSocket Wiring**:
   - New endpoints (`backend/app/api/endpoints/voices.py` mounted under `/api/v1/voices`): `GET /capabilities` (provider-aware accents/voices/sliders), `GET/POST/DELETE /profiles`, `POST /profiles/{id}/preview`.
   - WebSocket `session_start` (`websocket.py`): accept optional `voice_config` dict in JSON payload, store per-session, and pass to `pipeline.process_audio(...)`.

---

## 7. Proposed Frontend Design (Vanilla HTML/CSS/JS)

Preserve the existing Vanilla JS architecture (`frontend/index.html`, `main.js`, `api.js`, `websocket.js`). Add a **Voice & Accent Studio** section (accessible inside `#settingsModal` or a dedicated collapsible card above the action toolbar):

1. **Voice Mode Segmented Control**: `[ Default Voice & Accent ]` | `[ Custom Cloned Voice ]`
2. **Default Mode Controls** (rendered dynamically from `/api/v1/voices/capabilities` for the active provider & target language):
   - **Target Language**: `Hindi (hi)` / `English (en)`
   - **Provider**: `Sarvam AI (Default)` / `Edge-TTS` / `macOS Native` / `OmniVoice (Local, if enabled)`
   - **Accent / Dialect**: Shown only when provider supports multiple accents (e.g., `en-IN`, `en-US`, `en-GB`, `en-AU` for Edge-TTS/macOS; locked to `hi-IN` / `en-IN` with persona style for Sarvam).
   - **Voice / Persona**: Dropdown populated from provider's verified voices for that language & accent.
   - **Pitch Slider** (`-0.5` to `+0.5`), **Speed Slider** (`0.75×` to `1.35×`), **Expressiveness Slider** (`0%` to `100%`) — hidden/disabled automatically if a provider does not support a control.
3. **Custom Cloned Voice Mode Controls** (hides accent/persona sliders):
   - **Consent Checkbox**: *"I confirm I have explicit legal authorization from the speaker to clone this voice for local translation use."* (Upload button disabled until checked).
   - **Upload Sample**: 3–10 s `.wav`/`.mp3`/`.m4a` + **Profile Name** + **Create Profile**.
   - **Saved Profiles List**: Select active profile, **Preview** button, **Delete** button.

---

## 8. Privacy, Consent, and Licensing Considerations

- **Explicit Consent & Anti-Abuse Safeguards**:
  - Reuse and enforce `modalConsentVoiceCloning` / `user_consent_for_voice_cloning`: cloning endpoints reject requests unless `consent_confirmed=True` is explicitly passed and timestamped in `metadata.json`.
  - Voice samples and `.pt` prompts stay **strictly local** (`data/voice_profiles/`, gitignored), never transmitted to third-party cloud APIs (Sarvam/Edge), and never logged.
  - Provide one-click **Delete Profile** that permanently unlinks the WAV, `.pt` prompt, and metadata directory.
- **Licensing Summary**:
  - **Sarvam AI**: Governed by Sarvam API subscription terms; `SARVAM_API_KEY` stays in `.env` only.
  - **OmniVoice**: **Apache-2.0** (compatible with commercial and academic use; retain copyright/license notice if integrated).
  - **Edge-TTS**: Uses Microsoft Edge's online read-aloud endpoint without an official SLA/key; retain strictly as a secondary fallback, not a guaranteed commercial primary.
  - **macOS `say`**: Local OS utility for offline fallback.

---

## 9. Hardware & Latency Analysis (16 GB Apple Silicon Mac)

Current steady-state memory footprint (verified in Phase 19B/19C):
- Whisper Tiny + English IEMOCAP SER + Hindi Vishal B. SER (both Wav2Vec2-XLSR-53) + FastAPI process = **~627–666 MB RSS** (with ~2.55 GB MPS allocated/cached tensors, cleared via `torch.mps.empty_cache()`).

Projected impact on **16 GB Unified Memory**:
- **Default Mode (Sarvam / Edge-TTS / macOS)**: **+0 MB GPU/MPS memory**, **~590–1,037 ms** TTS latency (already verified). Best choice for real-time live conversation (< 2.5 s end-to-end).
- **Custom Cloning Mode (OmniVoice on MPS, `float16`)**:
  - *Assumption / Estimate (not yet benchmarked)*: Loading an additional Diffusion LM + HiggsAudioV2 tokenizer alongside Whisper Tiny and two Wav2Vec2-XLSR-53 models will likely add **~1.5–3.0 GB** unified memory and **5–15 s** cold-start load time.
  - **Risk**: Simultaneous MPS execution of OmniVoice with Whisper/SER could cause Metal queue contention or memory pressure.
  - **Mitigations**:
    1. Keep OmniVoice **lazy-loaded** only when `mode == "cloned"` or explicitly selected, with an idle-unload timeout (e.g., unload after 5 min unused) + `torch.mps.empty_cache()`.
    2. Serialize OmniVoice inference behind `_model_thread_lock`.
    3. Use `num_step=16` (fast mode) and precomputed `VoiceClonePrompt` `.pt` files to minimize per-utterance latency.
    4. Benchmark actual MPS cold-start, warm RTF, and peak RSS in Phase 24B before enabling OmniVoice for live streaming.

---

## 10. Recommended Implementation Roadmap (Phase 24B Sequence)

1. **Phase 24B.1 — Backend Voice Config & Default Mode Accent/Prosody Tuning (No new dependencies)**:
   - Add `backend/app/schemas/voice.py`, `apply_voice_tuning()` in `emotion_preservation.py`, optional `voice_config` parameter on `BaseTTSProvider` / `SarvamTTSProvider` / `EdgeTTSProvider` / `MacOSTTSProvider`, `/api/v1/voices/capabilities`, and WebSocket `session_start` `voice_config` wiring.
   - Verify with unit & WebSocket tests that existing Hindi $\leftrightarrow$ English emotion preservation is 100% preserved.
2. **Phase 24B.2 — Frontend Voice & Accent Studio UI (Vanilla JS)**:
   - Add Mode toggle, dynamic provider/accent/voice/pitch/speed/expressiveness controls driven by `/api/v1/voices/capabilities`, and localStorage persistence.
3. **Phase 24B.3 — Custom Voice Profile Store & Consent Safeguards**:
   - Implement `backend/app/services/voice_profiles.py` and `/api/v1/voices/profiles` CRUD + consent validation + `ffmpeg` normalization.
4. **Phase 24B.4 — OmniVoice Local Adapter & 16 GB MPS Benchmark Gate**:
   - Install `omnivoice` in `venv`, implement `OmniVoiceTTSProvider` behind `ENABLE_OMNIVOICE`, benchmark cold-start, warm RTF (`num_step=16` vs `32`), Hindi/English audio quality, and peak RSS on the 16 GB MacBook Air before enabling it in live mode.

---

*Audit complete. Stopping here for your review and approval before starting Phase 24B.1.*
