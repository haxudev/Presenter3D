# Presenter3D — Audio-Driven 3D Upper-Body Presenter SDK & CLI

`presenter3d` is a self-contained, local-first Python SDK, unified CLI, standalone headless Blender render adapter, real-time PCM streaming runtime, and isolated Windows WPF/WebView2 Three.js transparent overlay sample for driving a 3D upper-body digital presenter from Mandarin/English speech audio and programmable cues.

## Key Properties

- **Core runs standalone**: zero dependency on Office/PPT, GUI windows, web servers, cloud keys, cameras, CUDA, or Blender (`bpy`).
- **Sample-position clock**: `performance.json` is sample-clocked (frame-rate independent), preserving leading and trailing silence.
- **Separated stages**: audio decoding -> pronunciation/prosody analysis -> deterministic cue/motion synthesis -> optional offline rendering or real-time playback.
- **Edit gestures without re-recognizing speech**: `edit_cues()` / `presenter3d edit-cues` keeps speech lip tracks bit-for-bit identical while changing gestures, gaze, head turns, nods, and expressions.
- **Lip-seal physics**: `mouthClose` strictly retracts `jawOpen`, `mouthFunnel`, and `mouthPucker`, and attenuates manual smiles so bilabial `/b, p, m/` closures seal cleanly.
- **Safe arm transitions**: arm gestures route through `rig.json`'s `pose_graph` (`fold <-> release <-> talk <-> unfurl <-> openPalm.R`, `talk <-> beat`) so forearms never clip across the torso.
- **Bilingual Mandarin + English speech analysis**:
  - Built-in pure-CPU interpretable acoustic articulatory analyzer (LPC F1/F2/F3 formants, adaptive VAD, bilabial occlusion/murmur detector, labiodental fricative detector, sibilant/vowel classifier, prosody beats).
  - Optional local CPU `sherpa-onnx` (Apache-2.0) bilingual Zipformer transducer + `pypinyin` (MIT) + English acronym/phoneme G2P + acoustic boundary refinement.

## Installation

```powershell
# Core SDK + CLI (pure CPU, no model downloads, no Blender/GUI/cloud required)
pip install .

# Optional local CPU bilingual ASR extra
pip install ".[asr]"

# Optional render/verification helpers (Pillow)
pip install ".[render]"
```

## Quick Start (Python SDK)

```python
from presenter3d import drive, edit_cues, load_rig

rig = load_rig("path/to/avatar-pack")
perf = drive("speech.wav", rig=rig, seed=42)
perf.save("performance.json")

# Evaluate any sample position (or time in seconds)
frame = perf.evaluate(12000, rig=rig)
print(frame.morphs["jawOpen"], frame.bone_gltf_xyzw["forearm.R"])

# Change gestures without re-running speech analysis (lip channels remain identical)
edited = edit_cues(
    perf,
    cues=[
        {"kind": "pose", "target": "openPalm.R", "start_sample": 24000, "end_sample": 60000},
        {"kind": "turn", "direction": "right", "start_sample": 24000, "end_sample": 60000, "intensity": 0.7},
    ],
    rig=rig,
)
edited.save("performance_edited.json")
```

## Quick Start (CLI)

```powershell
# 1. Pack avatar.glb + optional Blender master metadata into a portable avatar pack
presenter3d pack --glb avatar.glb --blend avatar_master.blend --out avatar-pack

# 2. Drive performance.json from WAV / MP3 / M4A (transcript optional)
presenter3d drive speech.wav --rig avatar-pack --out performance.json --seed 42

# 3. Edit gestures without re-recognizing speech
presenter3d edit-cues performance.json --rig avatar-pack --cues examples/cues_compare.json --out performance_alt.json

# 4. Validate avatar pack + performance contract
presenter3d validate --rig avatar-pack --performance performance.json

# 5. Headless Blender render -> transparent PNG frames + ProRes 4444 alpha MOV + MP4 preview
presenter3d render --rig avatar-pack --performance performance.json --audio speech.wav --out-dir out --prores

# 6. Simulate real-time PCM streaming without any GUI window
presenter3d stream-sim speech.wav --rig avatar-pack --chunk-ms 20 --out frames.ndjson
```

## Documentation

- [Data Contract (`rig.json` & `performance.json` v1.0)](docs/data-contract.md)
- [Speech & Articulatory Lip-Sync Design](docs/speech-lip-sync.md)
- [Real-Time Streaming & Windows Overlay Guide](docs/realtime-and-window.md)
- [Third-Party Dependencies & Licenses](THIRD_PARTY_LICENSES.md)

## License

Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party dependencies and optional model notices.
