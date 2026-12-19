# Bilingual Mandarin + English Speech & Articulatory Lip-Sync

Presenter3D never drives the mouth from loudness alone or periodic random shapes. It uses a two-layer local CPU articulatory architecture.

## Layer 1 — Pure-CPU Interpretable Acoustic Articulatory Analyzer (`acoustic_formant_v1`)

Runs offline and in real-time 10 ms streaming windows with only NumPy and SciPy (zero external weights, zero network, zero GPU):

1. **Adaptive Noise-Floor VAD**: hysteresis speech detection with short intra-word stop bridging (`<= 60 ms`), strictly preserving leading and trailing silence (`mouthClose = 0.68`, all openers `0.0`).
2. **8 kHz Anti-Aliased Order-10 LPC Formant Tracker (`F1, F2, F3`)**:
   - Decimating 16 kHz frames to 8 kHz concentrates all 5 complex LPC pole pairs inside `[180, 3800] Hz` with gentle `0.82` pre-emphasis, accurately separating:
     - **Open `/a/`**: high `F1` (`>= 600 Hz`) -> `jawOpen`
     - **Spread `/i, e/`**: low-mid `F1`, high `F2` (`>= 1650 Hz`, wide `F2 - F1`) -> `mouthStretch`
     - **Pucker `/u, ü/`**: low `F1` (`<= 460 Hz`), low `F2` (`<= 1120 Hz`) -> `mouthPucker` + `mouthFunnel`
     - **Round `/o, ao, ou/`**: mid `F1`, low `F2` -> `mouthFunnel` + `mouthPucker`
     - **Mid-open `/ə, ɛ/`**: vowel-triangle center -> moderate `jawOpen` + `mouthStretch`
3. **Consonant Articulation Detectors**:
   - **Bilabial `/b, p, m/`**: detects brief plosive occlusion troughs before low-centroid bursts AND low-frequency voiced nasal murmurs (`< 400 Hz`, antiformant mid-band suppression) -> `mouthClose = 0.96`.
   - **Labiodental `/f, v/`**: detects weaker, broadband flat-spectrum frication in `1.5–7 kHz` -> `mouthLowerIn` + `mouthUpperUp`.
   - **Alveolar Sibilants `/s, z, c, x/` vs Postalveolars `/sh, zh, ch/`**: separates high-centroid `> 3.9 kHz` spread sibilants from concentrated `2.1–3.9 kHz` rounded postalveolars.
4. **Prosody Beats & Review Spans**: extracts syllabic energy+F0 prominence peaks and phrase onsets for subtle stress nods/eyebrow lifts, and emits `review_spans` whenever sustained speech confidence drops below `0.55`.

## Layer 2 — Optional Local CPU Hybrid ASR + G2P + Acoustic Refinement (`hybrid_sherpa_acoustic_v1`)

Enabled when `presenter3d[asr]` (`sherpa-onnx` Apache-2.0 + `pypinyin` MIT) and a local Apache-2.0 bilingual model directory (`csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20`) are provided via `--asr-model-dir` or `PRESENTER3D_ASR_MODEL_DIR`:

- **FP32 Decoder/Joiner + INT8 Encoder**: follows k2-fsa `sherpa-onnx` guidance to prevent INT8 RNN-T blank-logit token repetition loops while keeping CPU inference fast.
- **Sub-Syllabic Mandarin & English G2P**:
  - Chinese characters split via Pinyin initials (`b/p/m -> bilabial`, `f -> labiodental`, `zh/ch/sh/r -> round`, `j/q/x/z/c/s -> spread`, `w -> pucker`) and finals including diphthongs/triphthongs (`ao -> open+round`, `iao -> spread+open+round`, `uo -> pucker+round`, etc.).
  - English terms & ALL-CAPS acronyms (`AI`, `API`, `SDK`, `CLI`, `GPU`, `PCM`, `GLB`, etc.) expand into multi-slot phoneme sequences — word-level timing never masquerades as a single phoneme.
- **2-Pass Acoustic Boundary Refinement**:
  - Compensates streaming transducer emission lag (~80 ms) and snaps every bilabial initial (`/b, p, m/`) to its local acoustic RMS occlusion trough *before* closing the previous syllable's boundary, bounding physical bilabial closures to `42–75 ms`.
- **Conservative Optional Transcript Alignment**:
  - Uses `difflib.SequenceMatcher` to adopt spellings only on matched tokens; unspoken/omitted transcript words are **never** forced into the audio timeline and are reported in `review_spans`.

## Lip-Seal Physics (`enforce_mouth_closure`)

Whenever `mouthClose > 0.22`, `jawOpen`, `mouthFunnel`, `mouthPucker`, and `mouthUpperUp` smoothly retract (reaching `<= 0.02` at full closure `>= 0.70`), and manual `mouthSmile` cues attenuate cleanly so expressions never pry closed bilabial lips open.

## Optional Azure TTS Test-Fixture Helper (Isolated & Off by Default)

`presenter3d.fixtures.azure_tts` is never imported by core modules, defaults to `enabled=False`, reads no private configs or intranet endpoints, never retries failed calls, and accepts only explicit caller-injected providers. Optional Azure Speech viseme offsets are converted to sample-position comparison JSON only and never fed into core lip-sync.
