# Presenter3D Data Contract (`rig.json` & `performance.json` v1.0.0)

Presenter3D separates character assets, speech analysis, programmable choreography, and rendering through two versioned JSON contracts.

## 1. Runtime Avatar Pack (`avatar-pack/`)

An avatar pack directory contains exactly two portable files (no absolute paths, no `.blend` dependency required for playback):

- `avatar.glb`: Self-contained glTF 2.0 binary exported from the Blender character master (`avatar_master.blend`).
- `rig.json`: Versioned (`schema_version = "1.0.0"`) rig descriptor.

### Coordinate System & Quaternion Convention

Verified empirically to `<= 0.00001°` across all 10 armature bones against Blender 4.5.17 Khronos glTF I/O:

- World axes (glTF): `+Y` up, `+Z` forward (toward viewer), `+X` character's left (viewer's right), right-handed, meters.
- Canonical quaternion order in JSON: **`xyzw`** (`[x, y, z, w]`), unit length.
- Bone track values represent **bone-local rotation deltas** over the glTF joint's rest orientation:
  - **glTF / Three.js playback**:
    ```js
    q_gltf_local = q_gltf_rest.clone().multiply(q_bone_local_delta_xyzw)
    ```
    Never assign `q_bone_local_delta_xyzw` directly to `node.quaternion` without multiplying onto `q_gltf_rest`!
  - **Blender `bpy` playback**:
    ```python
    pose_bone.rotation_mode = "QUATERNION"
    pose_bone.rotation_quaternion = Quaternion((dw, dx, dy, dz))
    ```
    (Both the Blender master and `bpy.ops.import_scene.gltf(..., bone_heuristic="BLENDER")` share the exact same bone rest basis to `0.0000°`.)

### Morph Channels & Synchronized Eye Meshes

`rig.json` maps every logical channel name to one or more `{ "mesh": ..., "target": ... }` bindings:

- **Face (`Face` mesh, 13 channels)**:
  - Speech lips (`SPEECH_LIP_CHANNELS`): `jawOpen`, `mouthClose`, `mouthFunnel`, `mouthPucker`, `mouthStretch`, `mouthLowerIn`, `mouthUpperUp`
  - Expressions & blinks: `mouthSmile`, `browInnerUp`, `browDown`, `eyeBlinkLeft`, `eyeBlinkRight`, `cheekRaise`
- **Gaze (`lookLeft`, `lookRight`, `lookUp`, `lookDown`, synchronized across all 10 eye meshes)**:
  - `Bright reflex.L`, `Bright reflex.R`, `Iris border.L`, `Iris border.R`, `Iris.L`, `Iris.R`, `Pupil.L`, `Pupil.R`, `Soft reflex.L`, `Soft reflex.R`

### Named Poses & Safe Transition Graph (`pose_graph`)

All 6 studio-verified arm poses (`fold`, `release`, `talk`, `unfurl`, `openPalm.R`, `beat`) are stored with both `delta_rotation_xyzw` and precomputed `gltf_rotation_xyzw`.
`pose_graph` enforces safe intermediate transitions:

```
fold <-> release <-> talk <-> unfurl <-> openPalm.R
                      |
                     beat
```

Moving between `fold` and `openPalm.R` always routes via BFS through `release -> talk -> unfurl`, preventing forearms from clipping across the torso.

### Cameras & Lights

`rig.json` records exact studio camera presets (`half`, `close`, `turn`) including `projection` (`"ORTHO"`), `ortho_scale` (`0.8636` for `half`, `0.5780` for `close`), glTF position & quaternion, `suppress_large_gestures` (`true` on `close`), plus studio area lights and world ambient defaults.

---

## 2. Performance Track (`performance.json` v1.0.0)

- **Sample-position clock**: `clock.unit = "samples"`, `clock.sample_rate`, `clock.total_samples`, `clock.leading_silence_samples`, `clock.trailing_silence_samples`. Frame-rate independent; preserves leading and trailing pauses verbatim.
- **Avatar compatibility**: `avatar_id` and `avatar_version` must match `rig.json`; major `schema_version` mismatch raises `VersionCompatibilityError` (CLI exit code `4`).
- **Deterministic replay**: `seed` fixes blink, micro-saccade, and sway phases.
- **Editable speech analysis payload (`analysis`)**: stores `backend`, `model_info`, `recognized_text`, `words`, sub-syllabic `segments`, `prosody_beats`, and `review_spans` (explicitly flagging low-confidence or unaligned transcript intervals for human inspection).
- **Cues (`cues`)**: declarative JSON or Python directives (`pose`/`gesture`, `expression`, `gaze`, `nod`, `turn`, `emphasis`, `camera`) anchored by `start_sample`/`end_sample` or `at_word` (including multi-character Mandarin phrases like `"白板"`).
- **Tracks (`tracks`)**:
  - `tracks.morphs.<channel>`: `ScalarTrack` (`interpolation: "linear"`, `unit: "weight"`, sorted `[sample, value]` pairs in `[0, 1]`).
  - `tracks.bones.<bone>`: `QuaternionTrack` (`interpolation: "slerp"`, `unit: "quaternion_xyzw_bone_local_delta"`, sorted `[sample, [x, y, z, w]]` pairs).

### `edit_cues()` / `presenter3d edit-cues` Guarantee

Re-synthesizing cues reads `performance.json` directly without re-decoding audio or re-running ASR, and preserves all 7 `SPEECH_LIP_CHANNELS` tracks bit-for-bit identically while re-generating arm/head/gaze/expression tracks and preserving bilabial lip-seal safety.

## 3. CLI Error Codes

| Exit Code | Exception | Condition |
|---:|---|---|
| `2` | `AudioDecodeError` | Missing, empty, corrupt, unsupported audio, or container without an audio stream |
| `3` | `RigValidationError` | Missing/malformed `rig.json`, SHA-256 mismatch, missing GLB bone/morph |
| `4` | `VersionCompatibilityError` | Unsupported `schema_version` major or `avatar_version` mismatch |
| `5` | `CueValidationError` | Unknown cue kind/pose/expression, out-of-range sample/intensity, unmatched `at_word` |
| `6` | `StreamOverloadError` | Invalid PCM format/NaN, pushing after `flush()`, or strict backpressure overflow |
| `7` | `RenderAdapterError` | Missing Blender/FFmpeg or headless render/encode failure |
| `8` | `FixtureConfigError` | Isolated optional Azure TTS fixture called while disabled or uninjected |
