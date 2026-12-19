# Third-Party Dependencies & Model Licenses

Presenter3D source code in this repository is licensed under the **MIT License**.
No private 3D character binaries, recordings, photographs, or cloud credentials are bundled in the source repository or Python wheel.

## Core Python Runtime Dependencies

| Package | License | Purpose |
|---|---|---|
| `numpy` | BSD-3-Clause | Signal processing, LPC formants, array math |
| `scipy` | BSD-3-Clause | Polyphase resampling (`resample_poly`) |
| `soundfile` | BSD-3-Clause (wrapping `libsndfile` LGPL-2.1/3.0 binary wheel) | Native WAV/FLAC/OGG/MP3 decoding |
| `pygltflib` | MIT | glTF 2.0 / GLB joint, skin, and morph target inspection |

## Optional Python Extras & External CLI Tools

| Component | License | Scope / Notes |
|---|---|---|
| `sherpa-onnx` (`[asr]` extra) | Apache-2.0 | Optional local CPU ONNX speech recognition runtime (no CUDA) |
| `pypinyin` (`[asr]` extra) | MIT | Optional offline Mandarin character -> Pinyin initial/final conversion |
| `csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` (optional local model weights, NOT bundled in wheel) | Apache-2.0 (upstream `pfluo/k2fsa-zipformer-chinese-english-mixed`, Icefall) | Optional bilingual Mandarin+English INT8 CPU transducer weights for coarse token timestamps |
| `pillow` (`[render]` / `[dev]` extra) | MIT-CMU | PNG RGBA alpha verification and contact sheet inspection |
| `pytest` (`[dev]` extra) | MIT | Unit & integration test suite |
| `hatchling` / `build` (`[dev]` extra) | MIT | PEP 517 wheel/sdist build |
| Blender 4.5.17 LTS (external CLI) | GPL-3.0-or-later | External headless subprocess renderer only; Presenter3D core never imports or links `bpy` |
| FFmpeg / ffprobe (external CLI) | LGPL / GPL (depends on local system build) | External subprocess for MP3/M4A decoding and ProRes 4444 / H.264 video muxing |

## Standalone Windows Overlay Sample (`desktop/PresenterOverlay`, independent of core)

| Component | License | Purpose |
|---|---|---|
| `three` (r187, `three.module.js` + `GLTFLoader.js`) | MIT | Offline browser WebGL2 GLB + morph + skeleton playback |
| `Microsoft.Web.WebView2` (1.0.3179.45) | BSD-style Microsoft WebView2 SDK License | WPF WebView2 transparent host control |
| `NAudio` / `NAudio.Wasapi` (2.3.0) | MIT | Opt-in local WASAPI microphone PCM capture (disabled by default; never auto-opened) |
| .NET 9 Desktop Runtime (WPF) | MIT | Windows desktop sample shell |
