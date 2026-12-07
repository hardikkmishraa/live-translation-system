# Phase 19A: Cicada Architecture Analysis and Integration Feasibility Audit

**Audited Repository:** `https://github.com/wquguru/cicada` (Apache-2.0)  
**Target Project:** VoiceAffect — Bilingual Voice Translation System with Emotion Awareness (`/Users/hardikmishra/Data science projects/live translation system`)  
**Audit Scope:** Read-only architecture, source-code, licensing, and feasibility audit. No production code or dependencies were modified.

---

## 1. Cicada Architecture Overview

Cicada (知了, formerly Live Subs) is a multi-platform, local-first live meeting transcription, translation, and simultaneous interpreting application. Its primary reference implementation is a **native macOS Swift/AppKit/SwiftUI menu-bar app** (`Sources/Cicada/`, macOS 14.4+, zero third-party Swift dependencies), accompanied by native/Python ports for **Linux** (`linux/`, Python + GTK + PipeWire/PulseAudio), **Windows** (`windows/`, C#), and **Android** (`android/`).

### Core Architectural Principles in Cicada
1. **Strict Separation of Real-Time Audio, Segmentation, Inference, and Playback**:
   - Real-time audio callbacks (`SystemAudioTap`, `VoiceMic`, `LoopbackRecorder`) never block or allocate; they push PCM buffers onto a dedicated serial `DispatchQueue` (`AudioRouter` in Swift) or `queue.Queue` (`ListenEngine` / `SpeakEngine` in Python).
2. **Dual-Stream Meeting Model (`ListenEngine` + `SpeakEngine`)**:
   - **Listening (`ListenEngine`)**: Captures system audio via Core Audio Process Tap (`AudioHardwareCreateProcessTap` in `SystemAudioTap.swift`, excluding Cicada's own PID so its spoken translations never loop back into subtitles). Optionally captures a room mic lane (`.room`) deduplicated against system audio.
   - **Speaking / Simultaneous Interpreting (`SpeakEngine`)**: Captures user microphone audio via Push-to-Talk (right `⌥`) or **Hands-Free** (`HandsFreeDetector`), routes through Apple's `VoiceProcessingIO` acoustic echo canceller (`VoiceMic.swift`), transcribes/translates, and outputs synthesized speech to a **BlackHole 2ch** virtual microphone (`VirtualMic.swift`) so remote call participants hear the translated voice.
3. **Never Speak Untranslated Audio & Fail-Safe Fallback Chains**:
   - Translation (`TranslationService` in `Translator.swift`): `Ling (LLM/Ming) → Google Translate → Apple Translation (on-device, macOS 26)`. Partial drafts use Google Translate only (never LLM) to avoid rate-limit exhaustion.
   - TTS (`SpeakEngine.swift`): Streaming 24 kHz PCM (`Ming` / OpenRouter Gemini) with automatic fallback to built-in `AVSpeechSynthesizer` if streaming fails before first audio.
4. **No Native Emotion Preservation**:
   - Verified via full-repo search across `Sources/Cicada/` and `linux/cicada/`: Cicada contains **zero Speech Emotion Recognition (SER)**, **zero emotion classification**, and **zero prosody/pitch/pace emotion modulation**. Its "voice cloning" (`VoiceReference` / `Ming-3.0-tts-0.5B`) clones speaker timbre from an 8–30 s reference clip, which **does not** preserve dynamic utterance-level emotion.

---

## 2. Relevant Source Files and Their Functions

### A. Native macOS Reference (`Sources/Cicada/`)
| Source File | Primary Function | Key Mechanisms & Dependencies |
| :--- | :--- | :--- |
| `SystemAudioTap.swift` | Captures macOS system audio output without Screen Recording permission | Uses Core Audio `CATapDescription` + `AudioHardwareCreateProcessTap` + private Aggregate Device + `HALOutput` AudioUnit. Excludes own PID via `ownProcessObject()`. Handles sample-rate changes (e.g., Bluetooth HFP switching to 16/24 kHz). |
| `AudioRouter.swift` | Off-loads real-time callbacks, converts PCM, maintains ring buffer | Serial `DispatchQueue` (`com.wquguru.cicada.audio`). Maintains a `ring` buffer (10 s default, 180 s while language is `unknown`) for language-switch replay. Feeds `VoiceActivity` and `RecognitionStream`. |
| `VoiceActivity.swift` | Speech/silence/pause tracking over time | 10 ms sub-frame stepping, `onset` (30 ms) to ignore clicks/coughs, `hold` (0.5× threshold) to avoid chopping quiet word endings, `shortestPause` (0.12 s), and adaptive `VoiceGate`. |
| `HandsFree.swift` | Hands-free utterance segmentation (`HandsFreeDetector`) | Adaptive noise-floor estimator (`quietest` 20th percentile over rolling 10 s window), `margin = 4×` floor (min `0.004`), `onset = 0.1 s`, `bridge = 0.15 s`, `hangover = 1.0 s`, `longest = 20.0 s` forced cut. |
| `VoiceMic.swift` | Hardware acoustic echo cancellation (AEC) on macOS | Wraps raw Core Audio `kAudioUnitSubType_VoiceProcessingIO` (bypassing `AVAudioEngine` format bugs with virtual mics). Disposes unit immediately when idle (`unitIdle()`) to avoid starving other apps' mic gain (issue #24). Supports `advancedDucking` for hands-free mode. |
| `EchoMatch.swift` | Text-level echo deduplication fallback | Word/CJK-bigram containment check (`contained >= 0.6` within `±3.0 s` window) to drop speaker echo if AEC is unavailable. |
| `VirtualMic.swift` | One-click BlackHole 2ch installer & loopback verifier | Downloads Apple-notarized `BlackHole2ch-0.7.1.pkg`, verifies pinned SHA-256, runs `installer -pkg` + `launchctl kickstart -k system/com.apple.audio.coreaudiod` via `NSAppleScript`, and runs `LoopbackRecorder` + `Recognition` self-test. |
| `SpeakEngine.swift` | Push-to-talk & hands-free interpreting, TTS playback, device routing | Manages `Phase` (`idle`, `listening`, `translating`, `speaking`), `PressSpeech` filler/energy gate, `AVAudioEngine` + `AVAudioPlayerNode` streaming 24 kHz PCM playback, `waitPlayed()` timeout + `resetOutput()` stall recovery, and `SpeechWriter` (`AVSpeechSynthesizer` buffer capture). |
| `ListenEngine.swift` | Listening lifecycle, language detection, segment joining | Coordinates `AudioRouter`, `LanguageDetector`, `TranslationService`, `NWPathMonitor` network recovery, and segment retry/ordering. |
| `LanguageDetector.swift` | Multi-model spoken language identification | Compares candidate on-device recognizers in parallel (`TaskGroup`), penalizes CJK models outputting Latin characters (`scriptFactor = 0.75`), requires confirmation streaks before locking language. |
| `Translator.swift` | Translation provider cascade & circuit breaker | `GoogleHealth` circuit breaker (2 failures → 60 s pause; 429 → 10 s pause), `lingWorthTrying()` 15 s probe when unreachable, `FixContext` for homophone repair. |
| `Watchdog.swift` | Main-thread hang diagnostics | Background thread pinging main thread every 0.25 s; triggers `/usr/bin/sample` if main thread stalls ≥ 2.0 s. |

### B. Cicada Python Reference (`linux/cicada/core/`)
*(Directly readable in Python 3, zero external dependencies beyond stdlib + PipeWire/GStreamer on Linux)*
| Source File | Primary Function | Key Mechanisms |
| :--- | :--- | :--- |
| `segmenter.py` | Pure-Python loudness + spectral-sanity VAD segmenter | `FRAME = 480` (30 ms), `STEP = 160` (10 ms), `ONSET = 3`, `PRE_ROLL = 0.15 s`, `TAIL = 0.15 s`, `pause = 0.6 s`, `max_length = 8.0 s` (cuts at quietest frame in last 2 s), 100 Hz high-pass rumble filter, steady-noise percentile rejection (`_steady`), zero-crossing voice check. |
| `speak.py` | Threaded interpret + ordered TTS playback queue | `audio: queue.Queue` → `SpeakFeed` thread (`Segmenter`) → `ThreadPoolExecutor(max_workers=3)` (`_interpret`) → `_work: queue.Queue` → `Speak` playback thread (`_say`). Uses monotonic `_gen` counter for instant cancellation and `_fetch` pre-buffering thread so next sentence's TTS starts downloading while current sentence plays. |
| `listen.py` | Dual-lane (`_main`, `_room`) threaded listener | Bounded queues, ordered segment reassembly (`self.done`, `self.next`), `LoudnessLog` / `EchoGate` for echo suppression. |

---

## 3. Reusable Features (Adapted vs. Architectural Inspiration)

| Feature | Cicada Implementation | Adaptation to VoiceAffect (Python/FastAPI) | Native Swift Needed? | Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **1. Decoupled Producer–Worker–Ordered-Consumer Pipeline** | `linux/cicada/core/speak.py` (`audio` queue → `Segmenter` → `ThreadPoolExecutor` → `_work` queue + `_gen` cancel counter) | **Architectural Inspiration + Direct Pattern Reuse**: Decouple `websocket.receive()` from `pipeline.process_audio()` using an `asyncio.Queue` + background worker task + `generation_id` for `cancel`/`stop`. | No | **Medium** |
| **2. Adaptive Noise-Floor VAD & Pre-Roll Segmenter** | `HandsFree.swift` (`HandsFreeDetector`) & `linux/cicada/core/segmenter.py` (`Segmenter`) | **Direct Python Adaptation (Apache-2.0)**: Port `HandsFreeDetector`'s rolling 20th-percentile floor estimation (`floor * 4`) + 10 ms onset/hangover + 150 ms pre-roll + quietest-frame forced cut into `StreamingVADChunker` (`backend/app/services/streaming_session.py`). | No | **Low–Medium** |
| **3. TTS Pre-Fetch Pipelining** | `linux/cicada/core/speak.py` (`_fetch` thread) & `SpeakEngine.swift` (pre-configuring output while NMT runs) | **Architectural Inspiration**: Start TTS synthesis / chunk streaming for segment $N+1$ as soon as its NMT finishes, without blocking segment $N$'s audio playback or WebSocket receive loop. | No | **Low** |
| **4. Provider Circuit Breaker (`GoogleHealth`)** | `Translator.swift` (`GoogleHealth`: 2 failures → 60 s cooldown; 429 → 10 s pause) | **Direct Pattern Reuse**: Add a lightweight circuit breaker to `SarvamNMTModel` and `SarvamTTSProvider` so repeated API outages fail fast to fallback providers instead of burning 8–10 s timeouts on every utterance. | No | **Low** |
| **5. Playback Stall Watchdog & Generation Cancellation** | `SpeakEngine.swift` (`waitPlayed` + `Once`) & `speak.py` (`_gen`) | **Architectural Inspiration**: In `frontend/js/playback_queue.js`, add an `onended` timeout guard (duration + 2 s) so a stalled `<audio>` element never freezes the queue, plus a `generationId` to drop stale in-flight segments after `cancel`. | No | **Low** |
| **6. Virtual Microphone Routing (BlackHole 2ch)** | `VirtualMic.swift` + `SpeakEngine.swift` (`AVAudioEngine` → `BlackHole 2ch`) | **Hybrid**: In our web/Python architecture, either (a) route browser `<audio>` output via `HTMLMediaElement.setSinkId()` (Chrome/Edge) to BlackHole 2ch, or (b) add an optional Python `sounddevice` / CoreAudio output sink on the FastAPI backend to play TTS directly into `BlackHole 2ch` without needing a Swift rewrite. | Optional (only for one-click pkg installer / CoreAudio tap) | **Medium** |
| **7. macOS System Audio Capture (Call Participant Audio)** | `SystemAudioTap.swift` (`AudioHardwareCreateProcessTap`) | **Requires Native macOS Swift/Obj-C Helper**: Browsers cannot capture system-wide call audio (Zoom/Meet/Teams) without either a virtual audio loopback device (BlackHole 2ch as system multi-output / input) OR a small standalone Swift CLI/menu-bar helper that streams 16 kHz PCM over a local WebSocket to FastAPI. | **Yes** (or BlackHole Multi-Output Device setup without code) | **High** (if custom Swift helper) / **Low** (if BlackHole Multi-Output) |
| **8. Text-Level Echo Suppression (`EchoMatch` + `LoudnessLog`)** | `EchoMatch.swift` & `speak.py` (`LoudnessLog` + `echo_dropped`) | **Direct Python Adaptation**: Track timestamps when TTS is playing; if mic audio arrives while speaker TTS is active (and user is not on headphones), suppress or run word-bigram containment (`EchoMatch`) before translating. | No | **Low** |

---

## 4. Features Unsuitable for VoiceAffect

1. **Swift / AppKit / SwiftUI Monolith & Core Audio `VoiceProcessingIO` (`Sources/Cicada/*.swift`)**:
   - Replacing FastAPI + Vanilla JS with Swift violates project constraints and would break our Python ML ecosystem (`torch`, `transformers`, Whisper Tiny, Wav2Vec2-XLSR-53 Hindi & English SER, MPS execution).
2. **Apple `SpeechAnalyzer` / `SFSpeechRecognizer` & `Translation` Framework**:
   - macOS-only, Apple-silicon-only for `SpeechAnalyzer`, and lacks integration with our custom acoustic language-ID logits and Python SER feature pipeline.
3. **Ant Group `LingClient` / `Ming-3.0-audio-flash` / `Ming-3.0-tts-0.5B`**:
   - Proprietary Chinese cloud service requiring Ling API keys, optimized for ZH/EN, and **lacks emotion-conditioned prosody control** (it only clones timbre, not emotion).
4. **WeSpeaker Core ML Speaker Diarization (`SpeakerID.swift`), Meeting Notes, Fishbone Diagrams, Obsidian Export, Share Server (`server/`)**:
   - Out of scope for real-time emotional speech-to-speech interpreting; adds unnecessary memory and UI complexity.
5. **180-Second Audio Ring Buffer (`ListenEngine.holdUnknown`)**:
   - Holding 3 minutes of PCM audio in memory per session is designed for long passive meeting recording, not low-latency live interpreting; it would bloat memory on concurrent WebSocket sessions.

---

## 5. Comparison: Cicada vs. VoiceAffect Existing Architecture

| Dimension | VoiceAffect (Current) | Cicada (`Sources/Cicada` & `linux/`) | Assessment |
| :--- | :--- | :--- | :--- |
| **WebSocket / Audio Loop Concurrency** | `websocket.py` `await`s `asyncio.to_thread(pipeline.process_audio, ...)` and partial `asr_model.transcribe(...)` **inline inside the `while True: websocket.receive()` loop**. | Audio callback pushes to lock-free/serial queue (`AudioRouter` / `audio.Queue`); worker pool processes segments asynchronously; main loop never blocks. | **Critical Weakness in VoiceAffect**: Blocking the receive loop for 2–5 s per utterance causes TCP/WS buffer buildup, delayed `pong` heartbeats, and dropped connections. |
| **VAD & Buffering** | `StreamingVADChunker`: fixed `silence_threshold_rms = 0.007`, `np.concatenate` on every chunk ($O(N^2)$ allocations), no pre-roll enforcement while `in_speech`, no steady-noise rejection. | `VoiceActivity` + `HandsFreeDetector` / `Segmenter`: 10 ms onset gating, adaptive noise floor (`4 × 20th percentile`), `deque` buffering, 150 ms pre-roll, steady-noise/rumble filter. | **Cicada Stronger**: Adaptive floor + 10 ms onset prevents false triggers from mic clicks/fans and stops mid-word clipping. |
| **Partial vs. Final ASR** | Runs full `asr_model.transcribe` on `audio_buffer.copy()` every 0.75 s *inside* the receive loop, competing with final ASR on MPS. | Drafts either run on lightweight streaming recognizer or are skipped/throttled without blocking the audio ingest queue. | **Weakness in VoiceAffect**: Partial ASR inside the receive loop doubles Whisper/MPS contention. |
| **NMT & TTS Resilience** | `SarvamNMTModel` + `SarvamTTSProvider` → `EdgeTTS` → `MacOSTTS`. Has retry logic, but no circuit breaker across consecutive requests. | `GoogleHealth` circuit breaker pauses failing provider for 60 s; `waitPlayed` recovers stalled audio output. | **Cicada Pattern Useful**: Adding a circuit breaker avoids repeated 8 s timeout stalls during API outages. |
| **Emotion Recognition & Preservation** | **BilingualSERRouter** (8-class Hindi Vishal B. + 4-class English IEMOCAP) + `LatentDepthEmotionPreserver` (calibrated gating $z_l$, pitch/pace/loudness, Sarvam personas). | **None**. Voice cloning only (timbre, not emotion). | **VoiceAffect Unique Core Asset**: Must be preserved and extended. |
| **Bidirectional Call Audio Routing** | Browser mic (`AudioContext`) → WebSocket → Browser speaker playback (`<audio>`). No virtual mic integration yet. | System Audio Tap / Virtual Mic (BlackHole 2ch) + Echo Cancellation (`VoiceMic` / `EchoMatch`). | **Cicada Stronger for Live Calls**: Needed for Hindi $\leftrightarrow$ Japanese call routing. |

---

## 6. Root-Cause Investigation Checklist for Backend Crashes & Inconsistent Translation

Based on direct inspection of `backend/app/api/endpoints/websocket.py`, `backend/app/services/streaming_session.py`, `backend/app/services/pipeline.py`, and comparison with Cicada:

1. **[HIGH] Receive-Loop Blocking in `websocket.py` (Lines 180–217)**:
   - *Symptom*: Backend appears "offline" or WebSocket disconnects (`1006`) during speech.
   - *Cause*: `await asyncio.to_thread(...)` for both partial ASR (line 180) and full `_process_and_emit_segment` (line 204) pauses `await websocket.receive()` for 2–5+ seconds. Incoming PCM frames pile up, `heartbeat`/`ping` messages go unanswered until inference finishes, and client/proxy idle timers fire.
   - *Check*: Verify by logging timestamps between `websocket.receive()` calls during an utterance. Fix by moving segment processing to a background `asyncio.Task` reading from an `asyncio.Queue(maxsize=4)` while `receive()` runs continuously.
2. **[HIGH] Raw `await websocket.send_json(...)` Calls in `websocket.py` (Lines 106, 129, 149, 161, 191, 242, 260, 286, 298, 322, 331, 344, 354)**:
   - *Symptom*: Unhandled `WebSocketDisconnect` / `RuntimeError: Cannot call "send" once a close message has been sent` in edge-case disconnects during chunk receipts or partial transcripts.
   - *Check*: `_safe_send_json` was added for `_process_and_emit_segment`, but 13 other `websocket.send_json` calls in `live_translate_ws` still bypass it. Replace all with `_safe_send_json`.
3. **[MEDIUM] Partial ASR vs. Final ASR MPS Contention & `audio_buffer` Race**:
   - *Symptom*: Inconsistent transcripts or MPS memory spikes when speaking continuously.
   - *Cause*: Partial ASR runs every 0.75 s on a growing buffer (`np.concatenate` reallocating on every chunk), followed immediately by final ASR + SER on MPS.
   - *Check*: Measure RSS and MPS latency with partial ASR disabled vs. throttled in a separate non-blocking task with a `threading.Lock` / `asyncio.Semaphore(1)` around MPS model inference.
4. **[MEDIUM] Fixed RMS VAD Threshold (`0.007`) & No Spectral/Noise-Floor Adaptation**:
   - *Symptom*: Background fan/typing triggers `in_speech = True` indefinitely until `MAX_BUFFER_SAMPLES` (15 s) forces a cut, feeding 15 s of noise to Whisper (causing hallucinations and inconsistent translations).
   - *Check*: Log `frame_rms` and `boundary_reason` during noisy mic input. Adopt Cicada's adaptive noise-floor (`floor * 4`) + steady-noise variance check.
5. **[MEDIUM] No Circuit Breaker on Sarvam API & `PlaybackQueue` Stall Guard**:
   - *Symptom*: If one TTS `<audio>` element fails to fire `onended` in `frontend/js/playback_queue.js` or Sarvam NMT hangs, subsequent segments stall or pile up.
   - *Check*: Inspect `playback_queue.js` for `onended` timeout fallback (Cicada's `waitPlayed` pattern).

---

## 7. Proposed Bidirectional Architecture: Hindi $\leftrightarrow$ Japanese with Emotion Preservation

### Critical Gap Identified in Current Stack for Japanese
Auditing `backend/app/models/nmt.py` and `backend/app/models/tts_sarvam.py` confirms:
- `SarvamNMTModel.SUPPORTED_LANGUAGES = {"hi", "en"}` — Sarvam NMT does **not** support Japanese (`ja`).
- `SarvamTTSProvider` only supports `hi-IN` and `en-IN` — Sarvam Bulbul TTS does **not** support Japanese (`ja`).
- **However**, `openai/whisper-tiny` (`WhisperASRModel`) natively supports Japanese ASR (`ja`), and `EdgeTTSProvider` (`backend/app/models/tts_edge.py`) / `MacOSTTSProvider` (`Kyoko` / `Otoya`) support Japanese TTS (`ja-JP-NanamiNeural`, `ja-JP-KeitaNeural`) with SSML pitch/rate/style modulation.

### Proposed Dual-Lane Bidirectional Pipeline (FastAPI + Vanilla JS + BlackHole)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ DIRECTION 1: Hindi Speaker (Local Mic) ──► Japanese Listener (Call App)      │
└──────────────────────────────────────────────────────────────────────────────┘
Local Mic (Browser WebAudio / Echo-Gated)
  │  16 kHz PCM via WebSocket (non-blocking ingest queue)
  ▼
Adaptive VAD + Pre-Roll Chunker (Cicada-inspired: floor*4, 10ms onset, 680ms pause)
  │
  ├─► Whisper Tiny ASR (language="hi", acoustic lang-ID guard) ──► Hindi Text
  ├─► BilingualSERRouter -> Hindi Vishal B. 8-Class SER (MPS) ──► Emotion + VAD
  │
  ▼
Translation Router (Hindi ──► Japanese)
  │  (Option A: Direct Ja-capable NMT/LLM e.g. Gemini/OpenRouter/Google
  │   Option B: Sarvam hi->en pivot + en->ja NMT)
  ▼
LatentDepthEmotionPreserver (8-class calibrated gating z_l, pitch/rate/volume)
  │
  ▼
Japanese Emotion-Aware TTS (Edge-TTS ja-JP-NanamiNeural/KeitaNeural SSML
  │                         with pitch/rate/style + macOS Kyoko fallback)
  ▼
Virtual Microphone Output (BlackHole 2ch via WebAudio setSinkId() or backend
                           sounddevice stream) ──► Zoom / Meet / Teams (Ja Listener)

┌──────────────────────────────────────────────────────────────────────────────┐
│ DIRECTION 2: Japanese Speaker (Call App) ──► Hindi Listener (Local Speaker)  │
└──────────────────────────────────────────────────────────────────────────────┘
Call App Output (Zoom/Meet) ──► BlackHole 2ch / macOS Aggregate Input
  │  (or optional Cicada-style Swift SystemAudioTap helper -> local WS)
  │  16 kHz PCM via WebSocket (Lane 2: remote_speaker)
  ▼
Adaptive VAD + Echo Suppression (Cicada EchoGate / LoudnessLog)
  │
  ├─► Whisper Tiny ASR (language="ja") ──► Japanese Text
  ├─► BilingualSERRouter -> Japanese SER Fallback:
  │     • Explicit fallback to IEMOCAP 4-class acoustic prosody baseline
  │       (valence/arousal/dominance + F0/energy) WITH documented
  │       cross-lingual limitation warning (ser_model_id="iemocap-fallback-ja")
  │     • Future slot: dedicated Japanese SER (e.g. JTES/EmoDB-ja)
  ▼
Translation Router (Japanese ──► Hindi)
  │  (Direct ja->hi NMT/LLM, or ja->en + Sarvam en->hi)
  ▼
LatentDepthEmotionPreserver (4-class gating z_l, gender F0 matching)
  │
  ▼
Hindi Emotion-Aware TTS (Sarvam Bulbul v3/v4 hi-IN with emotional personas:
  │                      simran/kavya/roopa/ritu/shubh/aditya/amit/ratan)
  ▼
Local Speakers / Headphones ──► Hindi Listener
```

### Ownership Split: What Cicada Helps With vs. What Remains VoiceAffect
- **Keep from VoiceAffect (Core IP & Stack)**:
  - FastAPI + WebSocket backend (`backend/app/main.py`, `websocket.py`)
  - Vanilla HTML/CSS/JS frontend (`frontend/`)
  - `WhisperASRModel` with acoustic language ID (`backend/app/models/asr.py`)
  - `BilingualSERRouter` (`ser_router.py`), `HindiSpeechEmotionRecognizer` (8-class Vishal B.), `IEMOCAPSpeechEmotionRecognizer` (4-class)
  - `LatentDepthEmotionPreserver` (`emotion_preservation.py`)
  - `SarvamNMTModel` (for `hi <-> en` and pivot) & `SarvamTTSProvider` (for emotion-aware Hindi TTS)
  - `EdgeTTSProvider` & `MacOSTTSProvider` (extend for Japanese `ja-JP` SSML prosody)
- **Adopt / Adapt from Cicada**:
  - **Queue-decoupled WebSocket worker pattern** (`speak.py` / `listen.py`)
  - **Adaptive noise-floor VAD & pre-roll segmenter** (`HandsFree.swift` / `segmenter.py`)
  - **Provider circuit breaker** (`Translator.swift` `GoogleHealth`)
  - **Playback stall watchdog & generation ID cancellation** (`SpeakEngine.swift` / `speak.py`)
  - **BlackHole 2ch virtual microphone routing & loopback test concept** (`VirtualMic.swift`)
  - **Echo gating (`LoudnessLog` + `EchoMatch`)** to prevent feedback loops between Direction 1 and Direction 2.

---

## 8. Integration Risks and Licensing Considerations

### Licensing Audit
| Component | License | Commercial / Redistribution Impact |
| :--- | :--- | :--- |
| **Cicada (`wquguru/cicada`)** | **Apache License 2.0** | Permissive. Allows adaptation and derivative works in Python/JS/Swift provided we retain copyright notices, include a copy of Apache-2.0, and mark modified files with change notices (Section 4). |
| **BlackHole 2ch** | **GPL-3.0** | **Do NOT bundle** BlackHole inside our repo or installer. Follow Cicada's strict rule: guide the user to install BlackHole from its official distribution (`existential.audio`) or download+verify checksum externally so our Apache/MIT codebase is not infected by GPL. |
| **WeSpeaker ResNet34-LM** | CC BY 4.0 | Not needed for VoiceAffect; exclude. |

### Technical & Research Risks
1. **Cross-Lingual SER Accuracy for Japanese**: Using the English IEMOCAP 4-class model as a fallback for Japanese speech will exhibit lower categorical accuracy than in-language models due to prosodic/cultural differences (Japanese pitch-accent vs. English stress-timed prosody). *Mitigation*: Document `language_limitation_warning` explicitly in telemetry and rely conservatively on dimensional arousal/valence + $F_0$/energy gating until a Japanese SER dataset (e.g., JTES / STUDIES) is trained.
2. **Sarvam Japanese Gap**: Attempting to route `ja` through `SarvamNMTModel` or `SarvamTTSProvider` will fail validation (`SUPPORTED_LANGUAGES = {"hi", "en"}`). *Mitigation*: Add a dedicated Japanese NMT adapter (or `ja <-> en` + Sarvam `en <-> hi` cascade) and route `ja` TTS to `EdgeTTSProvider` (`ja-JP-NanamiNeural` / `KeitaNeural` with SSML `<prosody>`).
3. **Echo Feedback Loops in Bidirectional Calls**: If both directions run simultaneously on speakers (without headphones), Hindi TTS or Japanese call audio can re-enter the mic. *Mitigation*: Require headphones for full-duplex mode or implement Cicada's `LoudnessLog` echo-suppression gate.
4. **MPS Memory Contention**: Running Whisper + two Wav2Vec2 SER models simultaneously on 16 GB Apple Silicon requires strict serialization (`asyncio.Semaphore(1)` around MPS inference) and `torch.mps.empty_cache()`.

---

## 9. Prioritized Implementation Roadmap

| Priority | Phase | Task | Target Files | Risk / Effort |
| :--- | :--- | :--- | :--- | :--- |
| **P0 (Immediate)** | **Stability** | Decouple `websocket.py` `receive()` from `pipeline.process_audio()` using an `asyncio.Queue` + background worker task + `generation_id` cancellation; replace remaining raw `send_json` calls with `_safe_send_json`. | `backend/app/api/endpoints/websocket.py` | Low risk, High impact (eliminates offline drops) |
| **P0 (Immediate)** | **Stability** | Add `onended` playback stall timeout + `generationId` gating in `ProgressivePlaybackQueue`. | `frontend/js/playback_queue.js` | Low risk, High impact |
| **P1 (Short-term)** | **Audio Quality** | Port Cicada's adaptive noise-floor VAD (`floor * 4`, 10 ms onset, 150 ms pre-roll, steady-noise rejection, `deque` buffer) into `StreamingVADChunker`. | `backend/app/services/streaming_session.py` | Low risk, High impact (stops noise hallucinations) |
| **P1 (Short-term)** | **Resilience** | Add `ProviderHealth` circuit breaker (2 failures → 60 s cooldown) for Sarvam NMT/TTS APIs. | `backend/app/models/nmt.py`, `tts_sarvam.py` | Low risk |
| **P2 (Medium-term)** | **Japanese Support** | Extend `BilingualSERRouter` → `MultilingualSERRouter` with explicit `ja` fallback to IEMOCAP + `language_limitation_warning`; add `ja` NMT adapter (direct or `en` pivot) and `ja-JP` SSML prosody mapping in `EdgeTTSProvider` / `MacOSTTSProvider`. | `ser_router.py`, `nmt.py`, `tts_edge.py`, `tts_macos.py` | Medium risk (translation latency if pivoted) |
| **P2 (Medium-term)** | **Call Routing** | Add BlackHole 2ch output device selection (`setSinkId` in browser or backend `sounddevice` sink) + dual-lane WebSocket stream (`local_mic` + `remote_call`) with `LoudnessLog` echo suppression. | `frontend/js/audio.js`, `playback_queue.js`, `websocket.py` | Medium risk (OS audio setup UX) |
| **P3 (Future)** | **Research** | Acquire/train dedicated Japanese SER model (e.g., JTES) to replace the IEMOCAP cross-lingual fallback for Direction 2. | `models/ser_japanese/`, `ser_router.py` | High effort (research phase) |

---

*Audit completed cleanly. Awaiting user review and approval before implementing any P0–P3 changes.*
