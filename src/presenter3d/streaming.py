"""Real-time ordered PCM streaming session emitting sample-clocked ``PoseFrame`` instances.

Uses the exact same channels, units, pose names, safe intermediate pose transitions,
and lip-closure invariants as offline ``drive()``, without opening any microphone or window.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.signal import resample_poly

from .errors import CueValidationError, StreamOverloadError
from .math3d import (
    IDENTITY_XYZW,
    QuatXYZW,
    blender_delta_to_gltf_local,
    clamp,
    quat_from_euler_xyz,
    quat_slerp,
    smoothstep,
)
from .motion import (
    ARM_BONES,
    EXPRESSION_PRESETS,
    SPINE_HEAD_BONES,
    VALID_CUE_KINDS,
    VALID_GAZE_TARGETS,
    VALID_TURN_TARGETS,
)
from .rig import load_rig
from .schema import (
    Cue,
    EXPRESSION_CHANNEL_NAMES,
    GAZE_CHANNEL_NAMES,
    PoseFrame,
    RigSpec,
    SPEECH_LIP_CHANNELS,
)
from .speech.acoustic import INTERNAL_SR, StreamingAcousticState
from .speech.visemes import VISEME_TARGETS, enforce_mouth_closure, viseme_morph_weights


@dataclass
class StreamStats:
    chunks_received: int = 0
    total_input_samples: int = 0
    frames_emitted: int = 0
    overload_events: int = 0
    dropped_samples: int = 0


class StreamSession:
    """Stateful real-time PCM audio -> ``PoseFrame`` streaming session.

    - Consumes ordered mono/stereo PCM chunks (float32, int16, or raw int16le bytes)
    - Emits sample-clocked ``PoseFrame`` outputs at ~10 ms hop (100 Hz control rate)
    - Short-window causal acoustic articulatory analysis (does not wait for sentence end)
    - Supports live code/JSON cue overrides, pauses/silence idle, ``flush()``, ``reset()``
    - Bounded buffer overload recovery: drops stale excess rather than accumulating drift
    """

    def __init__(
        self,
        *,
        rig: str | Path | RigSpec | None = None,
        sample_rate: int = 16000,
        seed: int = 0,
        camera: str = "half",
        max_pending_ms: float = 250.0,
        strict_overload: bool = False,
    ) -> None:
        if int(sample_rate) <= 0:
            raise StreamOverloadError(f"Invalid stream sample_rate: {sample_rate}")
        if max_pending_ms < 40.0:
            raise StreamOverloadError(f"max_pending_ms must be >= 40 ms, got {max_pending_ms}")
        self.rig = load_rig(rig)
        self.sample_rate = int(sample_rate)
        self.seed = int(seed)
        self.camera = camera
        self.max_pending_ms = float(max_pending_ms)
        self.strict_overload = bool(strict_overload)
        cam_preset = self.rig.cameras.get(camera)
        self._suppress_large = bool(cam_preset.suppress_large_gestures) if cam_preset else False
        self._acoustic = StreamingAcousticState(sample_rate=INTERNAL_SR)
        self.reset()

    def reset(self) -> None:
        """Reset sample clock, acoustic trackers, pose transitions, cues, and RNG deterministically."""
        self.stats = StreamStats()
        self._rng = random.Random(self.seed)
        self._acoustic.reset()
        self._buffer_16k = np.zeros(0, dtype=np.float32)
        self._clock_samples_16k = 0  # sample index at start of _buffer_16k
        self._sample_clock = 0       # monotonic session sample clock in self.sample_rate
        self._finished = False

        # Smoothed morph state
        self._morph_state: dict[str, float] = {ch: 0.0 for ch in self.rig.morph_channels}
        self._morph_state["mouthClose"] = VISEME_TARGETS["silence"]["mouthClose"]
        if "mouthSmile" in self._morph_state:
            self._morph_state["mouthSmile"] = 0.14

        # Arm pose transition state machine (safe intermediate hops via pose_graph)
        self._current_pose = self.rig.default_pose
        self._pose_queue: list[str] = []
        self._trans_from_pose = self.rig.default_pose
        self._trans_to_pose = self.rig.default_pose
        self._trans_progress = 1.0
        self._trans_duration_s = 0.15
        self._speech_active_s = 0.0
        self._silence_s = 0.0

        # Blink / nod / cue state
        self._phase_breath = self._rng.uniform(0.0, 2.0 * math.pi)
        self._phase_sway = self._rng.uniform(0.0, 2.0 * math.pi)
        self._next_blink_s = self._rng.uniform(1.0, 2.4)
        self._blink_timer_s = -1.0
        self._nod_energy = 0.0
        self._prev_rms = 0.0
        self._last_stress_s = -1.0
        self._live_cues: list[Cue] = []

    def push_cue(self, cue: Cue | dict) -> Cue:
        """Schedule a live control override (pose, expression, gaze, nod, turn, emphasis)."""
        c = Cue.from_dict(cue)
        kind = c.kind.lower().strip()
        if kind not in VALID_CUE_KINDS:
            raise CueValidationError(f"Unknown streaming cue kind: {c.kind!r}")
        if not (0.0 <= c.intensity <= 1.5):
            raise CueValidationError(f"Cue intensity {c.intensity} out of range [0.0, 1.5].")

        target = c.target
        direction = c.direction
        if kind in ("pose", "gesture"):
            if not target or target not in self.rig.poses:
                raise CueValidationError(f"Unknown pose {target!r}; available: {sorted(self.rig.poses)}")
            if self._suppress_large and target in ("openPalm.R", "unfurl") and "talk" in self.rig.poses:
                target = "talk"
        elif kind == "expression":
            valid = set(EXPRESSION_PRESETS) | set(EXPRESSION_CHANNEL_NAMES)
            if not target or target not in valid:
                raise CueValidationError(f"Unknown expression {target!r}; available: {sorted(valid)}")
        elif kind == "gaze":
            direction = (direction or target or "center").lower()
            if direction not in VALID_GAZE_TARGETS:
                raise CueValidationError(f"Unknown gaze direction {direction!r}")
        elif kind == "turn":
            direction = (direction or target or "center").lower()
            if direction not in VALID_TURN_TARGETS:
                raise CueValidationError(f"Unknown turn direction {direction!r}")

        r_start = self._sample_clock if c.start_sample is None else max(self._sample_clock, c.start_sample)
        dur = c.duration_samples if c.duration_samples is not None else int(round(0.75 * self.sample_rate))
        if dur <= 0:
            raise CueValidationError("Cue duration_samples must be > 0.")
        r_end = c.end_sample if c.end_sample is not None else (r_start + dur)
        if r_end < r_start:
            raise CueValidationError(f"Cue end_sample ({r_end}) < start_sample ({r_start}).")

        resolved = Cue(
            kind=kind,
            target=target,
            start_sample=r_start,
            end_sample=r_end,
            duration_samples=r_end - r_start,
            intensity=c.intensity,
            direction=direction,
            resolved_start_sample=r_start,
            resolved_end_sample=r_end,
        )
        self._live_cues.append(resolved)
        return resolved

    def _request_pose(self, target_pose: str) -> None:
        if target_pose not in self.rig.poses:
            return
        final_scheduled = self._pose_queue[-1] if self._pose_queue else self._trans_to_pose
        if target_pose == final_scheduled:
            return
        path = self.rig.shortest_pose_path(final_scheduled, target_pose)
        for hop in path[1:]:
            self._pose_queue.append(hop)

    def _decode_pcm_chunk(self, pcm: np.ndarray | bytes | bytearray | Sequence[float], sample_rate: int | None) -> tuple[np.ndarray, int]:
        sr = self.sample_rate if sample_rate is None else int(sample_rate)
        if sr <= 0:
            raise StreamOverloadError(f"Invalid chunk sample_rate: {sr}")
        if isinstance(pcm, (bytes, bytearray, memoryview)):
            if len(pcm) % 2 != 0:
                raise StreamOverloadError(f"Raw int16 PCM byte buffer length must be even, got {len(pcm)}.")
            arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        else:
            arr_raw = np.asarray(pcm)
            if arr_raw.size == 0:
                return (np.zeros(0, dtype=np.float32), 0)
            if arr_raw.dtype == np.int16:
                arr = arr_raw.astype(np.float32) / 32768.0
            elif np.issubdtype(arr_raw.dtype, np.floating):
                arr = arr_raw.astype(np.float32, copy=False)
            else:
                raise StreamOverloadError(f"Unsupported PCM dtype {arr_raw.dtype}; use float32 or int16.")
            if arr.ndim == 2:
                arr = arr.mean(axis=1, dtype=np.float32)
            elif arr.ndim != 1:
                raise StreamOverloadError(f"PCM chunk must be 1D or 2D, got shape {arr.shape}")

        if not np.all(np.isfinite(arr)):
            raise StreamOverloadError("PCM chunk contains NaN or Inf values.")
        arr = np.clip(arr, -1.0, 1.0)
        in_samples_session_rate = int(round(arr.size * (self.sample_rate / float(sr))))

        if sr == INTERNAL_SR:
            pcm_16k = arr.astype(np.float32, copy=False)
        else:
            g = math.gcd(INTERNAL_SR, sr)
            pcm_16k = np.clip(
                resample_poly(arr.astype(np.float64), INTERNAL_SR // g, sr // g),
                -1.0,
                1.0,
            ).astype(np.float32)
        return (pcm_16k, in_samples_session_rate)

    def push_pcm(
        self,
        pcm: np.ndarray | bytes | bytearray | Sequence[float],
        *,
        sample_rate: int | None = None,
    ) -> list[PoseFrame]:
        """Push an ordered chunk of PCM audio and return newly produced sample-clocked PoseFrames."""
        if self._finished:
            raise StreamOverloadError("StreamSession was flushed/finished; call reset() before pushing new PCM.")
        pcm_16k, n_session = self._decode_pcm_chunk(pcm, sample_rate)
        self.stats.chunks_received += 1
        self.stats.total_input_samples += n_session
        if pcm_16k.size == 0:
            return []

        self._buffer_16k = np.concatenate([self._buffer_16k, pcm_16k])
        self._sample_clock += n_session

        # Overload / backpressure protection: prevent unbounded queue latency & clock drift
        max_pending_16k = int(round(INTERNAL_SR * self.max_pending_ms / 1000.0))
        dropped_this_call = 0
        if self._buffer_16k.size > max_pending_16k:
            if self.strict_overload:
                raise StreamOverloadError(
                    f"Streaming buffer overload ({self._buffer_16k.size} samples > max {max_pending_16k})."
                )
            keep = max(self._acoustic.win_len + self._acoustic.hop_len, int(0.08 * INTERNAL_SR))
            drop_16k = self._buffer_16k.size - keep
            self._buffer_16k = self._buffer_16k[drop_16k:]
            self._clock_samples_16k += drop_16k
            dropped_this_call = int(round(drop_16k * (self.sample_rate / float(INTERNAL_SR))))
            self.stats.overload_events += 1
            self.stats.dropped_samples += dropped_this_call

        frames_out: list[PoseFrame] = []
        win_len = self._acoustic.win_len
        hop_len = self._acoustic.hop_len
        scale_to_session = self.sample_rate / float(INTERNAL_SR)

        first = True
        while self._buffer_16k.size >= win_len:
            seg = self._buffer_16k[:win_len]
            ac = self._acoustic.analyze_window(seg, self._clock_samples_16k)
            frame_sample = int(round((self._clock_samples_16k + hop_len) * scale_to_session))
            pf = self._step_pose(
                ac,
                sample=frame_sample,
                dropped=dropped_this_call if first else 0,
            )
            first = False
            frames_out.append(pf)
            self._buffer_16k = self._buffer_16k[hop_len:]
            self._clock_samples_16k += hop_len
            self.stats.frames_emitted += 1

        return frames_out

    def flush(self) -> list[PoseFrame]:
        """Finish the stream, drain remaining buffered audio, and settle to closed-mouth silence."""
        if self._finished:
            return []
        out: list[PoseFrame] = []
        scale_to_session = self.sample_rate / float(INTERNAL_SR)
        if self._buffer_16k.size > 0:
            ac = self._acoustic.analyze_window(self._buffer_16k, self._clock_samples_16k)
            frame_sample = int(round((self._clock_samples_16k + self._buffer_16k.size) * scale_to_session))
            out.append(self._step_pose(ac, sample=frame_sample, dropped=0))
            self._clock_samples_16k += self._buffer_16k.size
            self._buffer_16k = np.zeros(0, dtype=np.float32)
            self.stats.frames_emitted += 1

        # Emit 4 settling frames (~40ms) of clean silence so lips return to gentle rest seal
        zero_win = np.zeros(self._acoustic.win_len, dtype=np.float32)
        for _ in range(4):
            ac = self._acoustic.analyze_window(zero_win, self._clock_samples_16k)
            frame_sample = int(round((self._clock_samples_16k + self._acoustic.hop_len) * scale_to_session))
            out.append(self._step_pose(ac, sample=frame_sample, dropped=0))
            self._clock_samples_16k += self._acoustic.hop_len
            self.stats.frames_emitted += 1

        self._finished = True
        return out

    def _step_pose(self, ac, *, sample: int, dropped: int) -> PoseFrame:
        dt = 0.010  # 10 ms hop
        t = sample / float(self.sample_rate)

        # 1. Target lip weights from causal acoustic frame
        amp = 0.55 + 0.55 * clamp(ac.rms / 0.18, 0.0, 1.0)
        lip_target = viseme_morph_weights(ac.viseme, amplitude=amp)
        for ch in SPEECH_LIP_CHANNELS:
            if ch not in self._morph_state:
                continue
            tau = (0.015 if ch == "mouthClose" else 0.024) if lip_target[ch] >= self._morph_state[ch] else (0.020 if ch == "mouthClose" else 0.045)
            alpha = 1.0 - math.exp(-dt / tau)
            self._morph_state[ch] += alpha * (lip_target[ch] - self._morph_state[ch])

        # 2. Speech / silence state for automatic posture & prosody
        if ac.is_speech:
            self._speech_active_s += dt
            self._silence_s = 0.0
            if (ac.rms - self._prev_rms) > 0.035 and (t - self._last_stress_s) > 0.35:
                self._nod_energy = min(1.0, self._nod_energy + 0.55)
                self._last_stress_s = t
        else:
            self._silence_s += dt
            if self._silence_s > 0.45:
                self._speech_active_s = 0.0
        self._prev_rms = ac.rms
        self._nod_energy *= math.exp(-dt / 0.16)

        # Prune expired live cues (keep small margin for smooth release)
        release_margin = int(0.25 * self.sample_rate)
        self._live_cues = [
            c for c in self._live_cues if (c.resolved_end_sample or 0) + release_margin >= sample
        ]

        active_pose_cue = next(
            (
                c
                for c in reversed(self._live_cues)
                if c.kind in ("pose", "gesture")
                and (c.resolved_start_sample or 0) <= sample <= (c.resolved_end_sample or 0)
            ),
            None,
        )
        if active_pose_cue is not None and active_pose_cue.target:
            self._request_pose(active_pose_cue.target)
        elif not self._suppress_large and "talk" in self.rig.poses:
            if self._speech_active_s >= 0.18 and self._silence_s < 0.05:
                self._request_pose("talk")
            elif self._silence_s >= 0.85:
                self._request_pose(self.rig.default_pose)

        # Advance arm transition state machine
        if self._trans_progress >= 1.0 and self._pose_queue:
            self._trans_from_pose = self._trans_to_pose
            self._trans_to_pose = self._pose_queue.pop(0)
            self._trans_progress = 0.0
        if self._trans_progress < 1.0:
            self._trans_progress = min(1.0, self._trans_progress + dt / self._trans_duration_s)
        self._current_pose = self._trans_to_pose if self._trans_progress >= 0.5 else self._trans_from_pose

        # 3. Blink, expression, and gaze targets
        expr_targets: dict[str, float] = {
            "mouthSmile": 0.14 + 0.03 * math.sin(2.0 * math.pi * 0.18 * t),
            "cheekRaise": 0.07 + (0.04 if ac.is_speech else 0.0),
            "browInnerUp": 0.18 * self._nod_energy,
            "browDown": 0.0,
            "eyeBlinkLeft": 0.0,
            "eyeBlinkRight": 0.0,
            "lookLeft": 0.0,
            "lookRight": 0.0,
            "lookUp": 0.0,
            "lookDown": 0.0,
        }

        if t >= self._next_blink_s and self._blink_timer_s < 0.0:
            self._blink_timer_s = 0.0
            self._next_blink_s = t + self._rng.uniform(2.6, 4.5)
        if self._blink_timer_s >= 0.0:
            self._blink_timer_s += dt
            if self._blink_timer_s <= 0.065:
                bv = smoothstep(0.0, 0.065, self._blink_timer_s)
            elif self._blink_timer_s <= 0.17:
                bv = 1.0 - smoothstep(0.065, 0.17, self._blink_timer_s)
            else:
                bv = 0.0
                self._blink_timer_s = -1.0
            expr_targets["eyeBlinkLeft"] = bv
            expr_targets["eyeBlinkRight"] = bv

        # Apply live expression / gaze / nod / turn / emphasis cues
        cue_nod = 0.0
        cue_yaw = 0.0
        for c in self._live_cues:
            s0 = c.resolved_start_sample or 0
            s1 = c.resolved_end_sample or s0
            b_in = 0.10 * self.sample_rate
            b_out = 0.15 * self.sample_rate
            if sample < s0 - b_in or sample > s1 + b_out:
                continue
            if sample < s0:
                env = smoothstep(s0 - b_in, float(s0), float(sample))
            elif sample <= s1:
                env = 1.0
            else:
                env = 1.0 - smoothstep(float(s1), s1 + b_out, float(sample))

            if c.kind == "expression" and c.target:
                if c.target in EXPRESSION_PRESETS:
                    for ch, base_v in EXPRESSION_PRESETS[c.target].items():
                        tgt = clamp(base_v * c.intensity, 0.0, 1.0)
                        expr_targets[ch] = (1.0 - env) * expr_targets.get(ch, 0.0) + env * tgt
                elif c.target in expr_targets:
                    tgt = clamp(c.intensity, 0.0, 1.0)
                    expr_targets[c.target] = (1.0 - env) * expr_targets[c.target] + env * tgt
            elif c.kind == "gaze":
                g_map = {
                    "left": ("lookLeft", 0.78 * c.intensity),
                    "right": ("lookRight", 0.78 * c.intensity),
                    "up": ("lookUp", 0.65 * c.intensity),
                    "down": ("lookDown", 0.65 * c.intensity),
                }
                for gch in GAZE_CHANNEL_NAMES:
                    expr_targets[gch] *= 1.0 - env
                if c.direction in g_map:
                    gch, gv = g_map[c.direction]
                    expr_targets[gch] = clamp(gv * env, 0.0, 1.0)
            elif c.kind in ("nod", "emphasis"):
                cue_nod += (0.14 if c.kind == "nod" else 0.11) * c.intensity * env
                if c.kind == "emphasis":
                    expr_targets["browInnerUp"] = max(expr_targets["browInnerUp"], 0.42 * c.intensity * env)
            elif c.kind == "turn":
                sign = 1.0 if c.direction == "left" else (-1.0 if c.direction == "right" else 0.0)
                cue_yaw += sign * 0.34 * c.intensity * env

        for ch, tgt in expr_targets.items():
            if ch in self._morph_state:
                tau = 0.030 if ch.startswith("eyeBlink") else 0.065
                alpha = 1.0 - math.exp(-dt / tau)
                self._morph_state[ch] += alpha * (tgt - self._morph_state[ch])

        # Enforce strict bilabial closure invariant on output morphs
        morphs_out = enforce_mouth_closure(self._morph_state)

        # 4. Bone deltas (spine/head + SLERPed arm pose)
        bone_deltas: dict[str, QuatXYZW] = {}
        breath = math.sin(2.0 * math.pi * 0.24 * t + self._phase_breath)
        sway = math.sin(2.0 * math.pi * 0.31 * t + self._phase_sway) if ac.is_speech else 0.0
        nod_total = 0.08 * self._nod_energy + cue_nod

        spine_eulers = {
            "root": (0.0, 0.0, 0.0),
            "chest": (0.014 * breath, 0.012 * sway + 0.25 * cue_yaw, 0.0),
            "neck": (-0.008 * breath + 0.35 * nod_total, 0.30 * cue_yaw, 0.012 * sway),
            "head": (nod_total, 0.020 * sway + 0.45 * cue_yaw, 0.015 * sway),
        }
        for b in SPINE_HEAD_BONES:
            if b in self.rig.bones:
                rx, ry, rz = spine_eulers[b]
                lim = self.rig.bones[b].euler_limits_rad
                rx = clamp(rx, *lim.get("x", (-0.30, 0.30)))
                ry = clamp(ry, *lim.get("y", (-0.45, 0.45)))
                rz = clamp(rz, *lim.get("z", (-0.20, 0.20)))
                bone_deltas[b] = quat_from_euler_xyz(rx, ry, rz)

        ease_t = smoothstep(0.0, 1.0, self._trans_progress)
        p_from = self.rig.poses.get(self._trans_from_pose, {})
        p_to = self.rig.poses.get(self._trans_to_pose, {})
        for b in ARM_BONES:
            if b in self.rig.bones:
                q0 = p_from.get(b, IDENTITY_XYZW)
                q1 = p_to.get(b, IDENTITY_XYZW)
                bone_deltas[b] = quat_slerp(q0, q1, ease_t)

        bone_gltf = {
            b: blender_delta_to_gltf_local(self.rig.bones[b].rest_rotation_gltf_xyzw, bone_deltas.get(b, IDENTITY_XYZW))
            for b in self.rig.bones
        }

        return PoseFrame(
            sample=sample,
            sample_rate=self.sample_rate,
            morphs=morphs_out,
            bone_deltas_xyzw=bone_deltas,
            bone_gltf_xyzw=bone_gltf,
            active_pose=self._current_pose,
            viseme=ac.viseme,
            confidence=ac.confidence,
            is_speech=ac.is_speech,
            overload_dropped_samples=dropped,
        )
