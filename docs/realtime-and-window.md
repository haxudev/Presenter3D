# Real-Time PCM Streaming & Standalone Windows Overlay

## 1. Python Streaming API (`StreamSession`)

`StreamSession` accepts ordered PCM chunks (`float32`, `int16`, or raw little-endian `int16` bytes) without waiting for sentence completion and emits the exact same `PoseFrame` contract as offline `Performance.evaluate()`.

```python
from presenter3d import StreamSession

session = StreamSession(rig="path/to/avatar-pack", sample_rate=16000, seed=42, max_pending_ms=250.0)
session.push_cue({"kind": "pose", "target": "openPalm.R"})

for chunk in pcm_chunks:
    for frame in session.push_pcm(chunk):
        # frame.sample, frame.morphs, frame.bone_deltas_xyzw, frame.bone_gltf_xyzw
        ...

for frame in session.flush():
    ...
session.reset()  # Deterministic reset for next session
```

### Real-Time Guarantees

- **No microphone opened by core**: callers supply PCM chunks (recording replay, virtual audio, or an external opt-in capture client).
- **Overload / backpressure recovery**: if unanalyzed buffered audio exceeds `max_pending_ms` (default 250 ms), default mode drops only the stale oldest excess, reports `overload_dropped_samples` and `session.stats.overload_events`, and advances the sample clock truthfully with zero cumulative lag drift. Set `strict_overload=True` to raise `StreamOverloadError` instead.
- **Stateless stdio NDJSON bridge (`presenter3d stream-pipe`)**: enables non-Python consumers (such as the WPF desktop sample) to drive real-time poses without running any background HTTP/WebSocket daemon.

### Windowless Python Consumer Example

```powershell
python examples/realtime_headless.py path/to/speech.wav --rig path/to/avatar-pack --chunk-ms 20
```

---

## 2. Standalone Windows Transparent Overlay (`desktop/PresenterOverlay`)

`desktop/PresenterOverlay` is an independent .NET 9 WPF + `WebView2CompositionControl` + vendored offline MIT Three.js r187 sample application. Deleting `desktop/` has zero effect on the `presenter3d` Python package or CLI.

### Capabilities

- **Transparent, Topmost, Non-Focus-Stealing, Click-Through**:
  - `AllowsTransparency="True"`, `WindowStyle="None"`, `Topmost="True"`, `ShowActivated="False"`, `WebView2CompositionControl.DefaultBackgroundColor = Transparent`.
  - Win32 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`, toggleable `WS_EX_TRANSPARENT` click-through, and `WM_MOUSEACTIVATE -> MA_NOACTIVATE`.
- **Multi-Monitor, Corner, Scale, and Camera Controls**:
  - Enumerates displays via Win32 `EnumDisplayMonitors`, places the overlay at `BottomRight` / `BottomLeft` / `TopRight` / `TopLeft` with DPI-aware scaling (`240` / `360` / `480` / `640` DIP), toggles visibility, and switches `half` / `close` / `turn` studio orthographic cameras.
- **Offline Replay + Simulated Live WAV Stream + Opt-In Microphone**:
  - Loads any local `avatar-pack` (`rig.json` + `avatar.glb`) via WebView2 virtual host mapping (`https://avatar.local/`), zero CDN and zero local HTTP server.
  - Replays saved `performance.json` tracks OR streams a WAV file in real-time 20 ms chunks through `presenter3d stream-pipe`.
  - **Opt-In Microphone (`MicCaptureService`)**: OFF by default, never auto-opened, never records to disk, never plays back audio. On Windows privacy denial or device disconnect, immediately seals the avatar's mouth (`close_mouth`), resets the stream bridge, and displays recovery instructions.

### Build & Test (Offline, No Foreground Window Disturbance)

```powershell
dotnet build desktop/PresenterOverlay/PresenterOverlay.csproj
dotnet test desktop/PresenterOverlay.Tests/PresenterOverlay.Tests.csproj
```

### Verification Scope Note

- Automated build, xUnit verification (Win32 style flags, multi-monitor DPI math, NAudio PCM conversion, fault classification, NDJSON bridge serialization), and headless Python PCM replay tests cover non-interactive logic.
- Interactive live desktop compositor FPS, on-screen GPU WebView2 render latency, and live physical microphone capture require an interactive user foreground session and are explicitly marked as **pending live user interactive check** (not simulated or claimed as measured).
