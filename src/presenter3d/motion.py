"""Deterministic upper-body motion synthesis, safe intermediate pose transitions, and manual cue overrides."""

from __future__ import annotations

import math
import random
from typing import Sequence

import numpy as np

from .errors import CueValidationError
from .math3d import (
    IDENTITY_XYZW,
    QuatXYZW,
    clamp,
    quat_from_euler_xyz,
    quat_mul,
    quat_slerp,
    smoothstep,
)
from .schema import (
    Cue,
    EXPRESSION_CHANNEL_NAMES,
    GAZE_CHANNEL_NAMES,
    QuaternionTrack,
    RigSpec,
    SPEECH_LIP_CHANNELS,
    ScalarTrack,
    SpeechAnalysis,
    WordToken,
)
from .speech.visemes import enforce_mouth_closure, segments_to_lip_tracks

VALID_CUE_KINDS = frozenset({
    "pose",
    "gesture",
    "expression",
    "gaze",
    "nod",
    "turn",
    "emphasis",
    "camera",
})

EXPRESSION_PRESETS: dict[str, dict[str, float]] = {
    "smile": {"mouthSmile": 0.62, "cheekRaise": 0.35},
    "warm": {"mouthSmile": 0.42, "cheekRaise": 0.22, "browInnerUp": 0.12},
    "serious": {"mouthSmile": 0.0, "browDown": 0.38, "cheekRaise": 0.0},
    "surprised": {"browInnerUp": 0.68, "cheekRaise": 0.12},
    "focused": {"browDown": 0.28, "mouthSmile": 0.08},
    "neutral": {"mouthSmile": 0.0, "browInnerUp": 0.0, "browDown": 0.0, "cheekRaise": 0.0},
    "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
}

VALID_GAZE_TARGETS = frozenset({"center", "left", "right", "up", "down"})
VALID_TURN_TARGETS = frozenset({"center", "left", "right"})

ARM_BONES = ("upper_arm.L", "forearm.L", "hand.L", "upper_arm.R", "forearm.R", "hand.R")
SPINE_HEAD_BONES = ("root", "chest", "neck", "head")


def _find_word_matches(words: Sequence[WordToken], query: str) -> list[tuple[int, int]]:
    """Find exact single-token or contiguous multi-character Mandarin word spans in aligned words."""
    q = query.strip().lower()
    if not q or not words:
        return []

    matches: list[tuple[int, int]] = []
    # Exact token match first
    for w in words:
        if w.text.strip().lower() == q:
            matches.append((w.start_sample, w.end_sample))
    if matches:
        return matches

    # Contiguous multi-token concatenation (e.g. "白板" across ["白", "板"])
    n = len(words)
    for i in range(n):
        acc = ""
        for j in range(i, min(n, i + 12)):
            acc += words[j].text.strip().lower()
            if acc == q:
                matches.append((words[i].start_sample, words[j].end_sample))
                break
            if not q.startswith(acc):
                break
    return matches


def resolve_and_validate_cues(
    cues: Sequence[Cue | dict] | None,
    *,
    rig: RigSpec,
    analysis: SpeechAnalysis,
    sample_rate: int,
    total_samples: int,
) -> list[Cue]:
    """Validate every cue against the rig and resolve sample/word anchors strictly."""
    if not cues:
        return []

    resolved: list[Cue] = []
    default_dur = max(1, int(round(0.65 * sample_rate)))

    for idx, raw in enumerate(cues):
        cue = Cue.from_dict(raw)
        kind = cue.kind.lower().strip()
        if kind not in VALID_CUE_KINDS:
            raise CueValidationError(
                f"Cue #{idx} has unknown kind {cue.kind!r}; supported: {sorted(VALID_CUE_KINDS)}."
            )
        if not (0.0 <= cue.intensity <= 1.5):
            raise CueValidationError(
                f"Cue #{idx} ({kind}) intensity {cue.intensity} out of allowed range [0.0, 1.5]."
            )

        # Validate action / target against rig contract
        target = cue.target
        direction = cue.direction
        if kind in ("pose", "gesture"):
            if not target or target not in rig.poses:
                raise CueValidationError(
                    f"Cue #{idx} references unknown pose/gesture {target!r}; available: {sorted(rig.poses)}."
                )
        elif kind == "expression":
            valid_expr = set(EXPRESSION_PRESETS) | set(EXPRESSION_CHANNEL_NAMES)
            if not target or target not in valid_expr:
                raise CueValidationError(
                    f"Cue #{idx} references unknown expression {target!r}; available: {sorted(valid_expr)}."
                )
        elif kind == "gaze":
            g_tgt = (direction or target or "center").lower()
            if g_tgt not in VALID_GAZE_TARGETS:
                raise CueValidationError(
                    f"Cue #{idx} has unknown gaze direction {g_tgt!r}; available: {sorted(VALID_GAZE_TARGETS)}."
                )
            direction = g_tgt
        elif kind == "turn":
            t_dir = (direction or target or "center").lower()
            if t_dir not in VALID_TURN_TARGETS:
                raise CueValidationError(
                    f"Cue #{idx} has unknown turn direction {t_dir!r}; available: {sorted(VALID_TURN_TARGETS)}."
                )
            direction = t_dir
        elif kind == "camera":
            if not target or target not in rig.cameras:
                raise CueValidationError(
                    f"Cue #{idx} references unknown camera {target!r}; available: {sorted(rig.cameras)}."
                )
        elif kind == "emphasis":
            if target is not None and target not in rig.poses:
                raise CueValidationError(
                    f"Cue #{idx} emphasis gesture {target!r} not in rig poses: {sorted(rig.poses)}."
                )

        # Resolve sample timing (sample-anchored OR word-anchored)
        if cue.at_word is not None and cue.start_sample is not None:
            raise CueValidationError(
                f"Cue #{idx} specifies both start_sample and at_word; choose exactly one anchor."
            )

        if cue.at_word is not None:
            matches = _find_word_matches(analysis.words, cue.at_word)
            if not matches:
                avail = [w.text for w in analysis.words[:24]]
                raise CueValidationError(
                    f"Cue #{idx} word anchor {cue.at_word!r} did not match any aligned word "
                    f"(backend={analysis.backend}, available words={avail})."
                )
            if cue.word_occurrence < 0 or cue.word_occurrence >= len(matches):
                raise CueValidationError(
                    f"Cue #{idx} word_occurrence={cue.word_occurrence} out of range for "
                    f"{cue.at_word!r} (matched {len(matches)} occurrence(s))."
                )
            w_s0, w_s1 = matches[cue.word_occurrence]
            r_start = w_s0 + cue.word_offset_samples
            if cue.duration_samples is not None:
                if cue.duration_samples <= 0:
                    raise CueValidationError(f"Cue #{idx} duration_samples must be > 0.")
                r_end = r_start + cue.duration_samples
            else:
                # Default to spanning the word plus a natural gesture hold
                r_end = max(w_s1, r_start + int(round(0.45 * sample_rate)))
            r_start = max(0, min(total_samples, r_start))
            r_end = max(r_start, min(total_samples, r_end))
        else:
            if cue.start_sample is None:
                raise CueValidationError(f"Cue #{idx} ({kind}) must specify either start_sample or at_word.")
            r_start = cue.start_sample
            if r_start < 0 or r_start > total_samples:
                raise CueValidationError(
                    f"Cue #{idx} start_sample={r_start} out of audio range [0, {total_samples}]."
                )
            if cue.end_sample is not None:
                r_end = cue.end_sample
                if r_end < r_start or r_end > total_samples:
                    raise CueValidationError(
                        f"Cue #{idx} end_sample={r_end} out of valid range [{r_start}, {total_samples}]."
                    )
            elif cue.duration_samples is not None:
                if cue.duration_samples <= 0:
                    raise CueValidationError(f"Cue #{idx} duration_samples must be > 0.")
                r_end = min(total_samples, r_start + cue.duration_samples)
            else:
                r_end = min(total_samples, r_start + default_dur)

        resolved.append(
            Cue(
                kind=kind,
                target=target,
                start_sample=cue.start_sample,
                end_sample=cue.end_sample,
                at_word=cue.at_word,
                word_occurrence=cue.word_occurrence,
                word_offset_samples=cue.word_offset_samples,
                duration_samples=cue.duration_samples,
                intensity=cue.intensity,
                direction=direction,
                blend_in_samples=cue.blend_in_samples,
                blend_out_samples=cue.blend_out_samples,
                resolved_start_sample=int(r_start),
                resolved_end_sample=int(r_end),
            )
        )
    return resolved


def _envelope(sample: float, s0: int, s1: int, blend_in: float, blend_out: float) -> float:
    if sample <= s0 - blend_in or sample >= s1 + blend_out:
        return 0.0
    if sample < s0:
        return smoothstep(s0 - blend_in, float(s0), sample)
    if sample <= s1:
        return 1.0
    return 1.0 - smoothstep(float(s1), s1 + blend_out, sample)


def _compress_scalar_track(samples: np.ndarray, values: np.ndarray, eps: float = 0.003) -> ScalarTrack:
    n = len(samples)
    if n == 0:
        return ScalarTrack(keyframes=[(0, 0.0)])
    kfs: list[tuple[int, float]] = [(int(samples[0]), float(values[0]))]
    for i in range(1, n - 1):
        s_prev, v_prev = kfs[-1]
        s_cur, v_cur = int(samples[i]), float(values[i])
        s_next, v_next = int(samples[i + 1]), float(values[i + 1])
        interp = v_prev + (v_next - v_prev) * ((s_cur - s_prev) / max(1, s_next - s_prev))
        if abs(v_cur - interp) > eps or abs(v_cur - v_prev) > 0.05:
            kfs.append((s_cur, v_cur))
    last_s = int(samples[-1])
    if kfs[-1][0] != last_s:
        kfs.append((last_s, float(values[-1])))
    else:
        kfs[-1] = (last_s, float(values[-1]))
    return ScalarTrack(keyframes=[(s, round(v, 5)) for s, v in kfs], interpolation="linear", unit="weight")


def _compress_quat_track(samples: np.ndarray, quats: list[QuatXYZW], eps_dot: float = 0.999985) -> QuaternionTrack:
    n = len(samples)
    if n == 0:
        return QuaternionTrack(keyframes=[(0, IDENTITY_XYZW)])
    kfs: list[tuple[int, QuatXYZW]] = [(int(samples[0]), quats[0])]
    for i in range(1, n - 1):
        s_prev, q_prev = kfs[-1]
        s_cur, q_cur = int(samples[i]), quats[i]
        s_next, q_next = int(samples[i + 1]), quats[i + 1]
        alpha = (s_cur - s_prev) / max(1, s_next - s_prev)
        q_est = quat_slerp(q_prev, q_next, alpha)
        dot = abs(sum(a * b for a, b in zip(q_cur, q_est)))
        if dot < eps_dot:
            kfs.append((s_cur, q_cur))
    last_s = int(samples[-1])
    if kfs[-1][0] != last_s:
        kfs.append((last_s, quats[-1]))
    else:
        kfs[-1] = (last_s, quats[-1])
    return QuaternionTrack(
        keyframes=[(s, (round(q[0], 6), round(q[1], 6), round(q[2], 6), round(q[3], 6))) for s, q in kfs],
        interpolation="slerp",
        unit="quaternion_xyzw_bone_local_delta",
    )


def _build_arm_pose_events(
    *,
    rig: RigSpec,
    analysis: SpeechAnalysis,
    cues: Sequence[Cue],
    sample_rate: int,
    total_samples: int,
    suppress_large_gestures: bool,
) -> list[tuple[int, str]]:
    """Build ordered target pose timeline ``[(sample, pose_name), ...]`` before intermediate expansion."""
    default_pose = rig.default_pose
    pose_cues = [
        c
        for c in cues
        if (c.kind in ("pose", "gesture") and c.target)
        or (c.kind == "emphasis" and c.target)
    ]
    pose_cues.sort(key=lambda c: c.resolved_start_sample or 0)

    def _in_manual_pose(s: int) -> bool:
        margin = int(0.25 * sample_rate)
        for c in pose_cues:
            s0 = c.resolved_start_sample or 0
            s1 = c.resolved_end_sample or s0
            if (s0 - margin) <= s <= (s1 + margin):
                return True
        return False

    events: list[tuple[int, str]] = [(0, default_pose)]

    speech_segs = [seg for seg in analysis.segments if seg.viseme != "silence"]
    if speech_segs and not suppress_large_gestures and "talk" in rig.poses:
        sp_start = speech_segs[0].start_sample
        sp_end = speech_segs[-1].end_sample
        speech_dur_s = (sp_end - sp_start) / float(sample_rate)
        if speech_dur_s >= 0.45:
            # Transition smoothly from fold -> talk at speech onset if not manually directed
            onset_s = max(0, sp_start - int(0.08 * sample_rate))
            if not _in_manual_pose(onset_s):
                events.append((onset_s, "talk"))

            # Automatic subtle stress beats on prominent prosodic peaks (spaced >= 1.3s)
            if "beat" in rig.poses:
                last_auto_beat = onset_s + int(0.65 * sample_rate)
                for beat in analysis.prosody_beats:
                    if beat.strength < 0.68:
                        continue
                    if beat.sample < last_auto_beat or beat.sample > sp_end - int(0.45 * sample_rate):
                        continue
                    if _in_manual_pose(beat.sample):
                        continue
                    events.append((beat.sample, "beat"))
                    events.append((min(sp_end, beat.sample + int(0.32 * sample_rate)), "talk"))
                    last_auto_beat = beat.sample + int(1.35 * sample_rate)

            # Return to folded resting posture on trailing silence
            settle_s = min(total_samples, sp_end + int(0.12 * sample_rate))
            if not _in_manual_pose(settle_s) and settle_s < total_samples:
                events.append((settle_s, default_pose))

    # Overlay manual pose cues with strict precedence
    for c in pose_cues:
        s0 = int(c.resolved_start_sample or 0)
        s1 = int(c.resolved_end_sample or s0)
        target_pose = str(c.target)
        if suppress_large_gestures and target_pose in ("openPalm.R", "unfurl") and "talk" in rig.poses:
            target_pose = "talk"
        # Clear any auto events inside [s0, s1]
        events = [e for e in events if not (s0 <= e[0] <= s1 and e[0] > 0)]
        events.append((s0, target_pose))
        if s1 < total_samples - int(0.08 * sample_rate):
            # Return smoothly after cue ends: talk if still speaking, else default_pose
            still_speaking = any(
                seg.viseme != "silence" and seg.start_sample <= s1 + int(0.25 * sample_rate) and seg.end_sample >= s1
                for seg in analysis.segments
            )
            return_pose = "talk" if (still_speaking and "talk" in rig.poses and not suppress_large_gestures) else default_pose
            if target_pose != return_pose:
                events.append((s1, return_pose))

    events.sort(key=lambda e: e[0])
    # Deduplicate consecutive identical poses or same-sample entries (later wins)
    dedup: list[tuple[int, str]] = []
    for s, p in events:
        if dedup and dedup[-1][0] == s:
            dedup[-1] = (s, p)
        elif not dedup or dedup[-1][1] != p:
            dedup.append((s, p))
    return dedup


def _expand_arm_transitions(
    events: list[tuple[int, str]],
    *,
    rig: RigSpec,
    sample_rate: int,
    total_samples: int,
) -> tuple[list[tuple[int, str]], dict[str, list[tuple[int, QuatXYZW]]]]:
    """Expand every pose change through ``rig.shortest_pose_path`` so arms never cut through the torso."""
    step_samples = max(1, int(round(0.15 * sample_rate)))  # ~150 ms per safe intermediate hop

    # Timeline of (sample, pose_name) waypoints including intermediate poses
    waypoints: list[tuple[int, str]] = []
    cur_pose = events[0][1] if events else rig.default_pose
    waypoints.append((0, cur_pose))

    for idx in range(1, len(events)):
        target_s, target_pose = events[idx]
        if target_pose == cur_pose:
            continue
        path = rig.shortest_pose_path(cur_pose, target_pose)
        hops = len(path) - 1
        # Start transition slightly before target_s so we arrive cleanly on beat if room allows
        prev_s = waypoints[-1][0]
        total_trans = hops * step_samples
        start_s = max(prev_s + max(1, int(0.04 * sample_rate)), target_s - max(0, total_trans - step_samples))
        if start_s >= target_s:
            start_s = max(prev_s, target_s - int(0.05 * sample_rate))
        # Ensure end doesn't overshoot next event
        next_ev_s = events[idx + 1][0] if idx + 1 < len(events) else total_samples
        avail = max(hops, min(total_samples, next_ev_s) - start_s)
        per_hop = min(step_samples, max(1, avail // max(1, hops)))

        if start_s > waypoints[-1][0]:
            waypoints.append((start_s, cur_pose))
        for h in range(1, hops + 1):
            ws = min(total_samples, start_s + h * per_hop)
            if ws <= waypoints[-1][0]:
                ws = min(total_samples, waypoints[-1][0] + 1)
            waypoints.append((ws, path[h]))
        cur_pose = target_pose

    if waypoints[-1][0] < total_samples:
        waypoints.append((total_samples, cur_pose))

    # Build per-arm-bone keyframe lists from waypoints
    arm_kfs: dict[str, list[tuple[int, QuatXYZW]]] = {
        b: [] for b in ARM_BONES if b in rig.bones
    }
    for s, pname in waypoints:
        pdict = rig.poses.get(pname, {})
        for b in arm_kfs:
            q = pdict.get(b, IDENTITY_XYZW)
            if arm_kfs[b] and arm_kfs[b][-1][0] == s:
                arm_kfs[b][-1] = (s, q)
            else:
                arm_kfs[b].append((s, q))

    return waypoints, arm_kfs


def synthesize_motion(
    *,
    rig: RigSpec,
    analysis: SpeechAnalysis,
    sample_rate: int,
    total_samples: int,
    cues: Sequence[Cue | dict] | None = None,
    seed: int = 0,
    camera: str = "half",
    existing_lip_tracks: dict[str, ScalarTrack] | None = None,
) -> tuple[dict[str, ScalarTrack], dict[str, QuaternionTrack], list[Cue], list[tuple[int, str]]]:
    """Synthesize all morph and bone tracks deterministically.

    When ``existing_lip_tracks`` is supplied (e.g. from ``edit_cues``), speech lip morph tracks
    (``SPEECH_LIP_CHANNELS``) are preserved verbatim while gestures, expressions, gaze, blinks,
    and head/spine motion are cleanly re-synthesized without re-running speech recognition.
    """
    resolved_cues = resolve_and_validate_cues(
        cues,
        rig=rig,
        analysis=analysis,
        sample_rate=sample_rate,
        total_samples=total_samples,
    )

    # Check if any camera cue overrides camera framing
    effective_camera = camera
    for c in resolved_cues:
        if c.kind == "camera" and c.target:
            effective_camera = c.target
    cam_preset = rig.cameras.get(effective_camera)
    suppress_large = bool(cam_preset.suppress_large_gestures) if cam_preset else False

    # 1. Speech lip tracks (preserved bit-for-bit if editing cues!)
    if existing_lip_tracks is not None:
        lip_tracks = {
            ch: ScalarTrack(
                keyframes=list(existing_lip_tracks[ch].keyframes),
                interpolation=existing_lip_tracks[ch].interpolation,
                unit=existing_lip_tracks[ch].unit,
            )
            for ch in SPEECH_LIP_CHANNELS
            if ch in existing_lip_tracks
        }
    else:
        lip_tracks = segments_to_lip_tracks(
            analysis.segments,
            sample_rate=sample_rate,
            total_samples=total_samples,
        )

    # Sample grid at 20 ms resolution for smooth non-lip expressions, gaze, blinks, and spine/head motion
    hop_samples = max(1, int(round(sample_rate * 0.020)))
    n_grid = max(2, int(math.ceil(total_samples / hop_samples)) + 1)
    grid = np.minimum(np.arange(n_grid, dtype=np.int64) * hop_samples, total_samples)
    if grid[-1] != total_samples:
        grid = np.append(grid, total_samples)
        n_grid = len(grid)
    times = grid / float(sample_rate)

    rng = random.Random(int(seed))

    # 2. Upper-face expressions & blinks & gaze
    non_lip_channels = [
        ch for ch in rig.morph_channels if ch not in SPEECH_LIP_CHANNELS
    ]
    expr_vals = {ch: np.zeros(n_grid, dtype=np.float64) for ch in non_lip_channels}

    # Baseline warm presenter expression (gentle smile + subtle brow life during speech)
    speech_mask = np.zeros(n_grid, dtype=np.float64)
    for seg in analysis.segments:
        if seg.viseme != "silence":
            i0 = int(np.searchsorted(grid, seg.start_sample, side="left"))
            i1 = int(np.searchsorted(grid, seg.end_sample, side="right"))
            speech_mask[i0:i1] = 1.0

    if "mouthSmile" in expr_vals:
        expr_vals["mouthSmile"][:] = 0.14 + 0.04 * np.sin(2.0 * math.pi * 0.18 * times)
    if "cheekRaise" in expr_vals:
        expr_vals["cheekRaise"][:] = 0.07 + 0.04 * speech_mask
    if "browInnerUp" in expr_vals:
        # Gentle eyebrow lift on prosodic emphasis beats
        for beat in analysis.prosody_beats:
            if beat.strength >= 0.55:
                s0 = beat.sample
                b_in = 0.09 * sample_rate
                b_out = 0.22 * sample_rate
                amp = 0.22 * beat.strength
                for i in range(n_grid):
                    e = _envelope(float(grid[i]), s0, s0 + int(0.06 * sample_rate), b_in, b_out)
                    if e > 0.0:
                        expr_vals["browInnerUp"][i] = max(expr_vals["browInnerUp"][i], amp * e)

    # Deterministic natural blinking (~every 2.7 - 4.6 seconds)
    if "eyeBlinkLeft" in expr_vals and "eyeBlinkRight" in expr_vals:
        t_blink = rng.uniform(0.9, 2.3)
        dur_s = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
        while t_blink < dur_s - 0.18:
            b_center = t_blink * sample_rate
            close_s = 0.065 * sample_rate
            open_s = 0.105 * sample_rate
            for i in range(n_grid):
                s = float(grid[i])
                if b_center - close_s <= s <= b_center + open_s:
                    if s <= b_center:
                        v = smoothstep(b_center - close_s, b_center, s)
                    else:
                        v = 1.0 - smoothstep(b_center, b_center + open_s, s)
                    expr_vals["eyeBlinkLeft"][i] = max(expr_vals["eyeBlinkLeft"][i], v)
                    expr_vals["eyeBlinkRight"][i] = max(expr_vals["eyeBlinkRight"][i], v)
            t_blink += rng.uniform(2.6, 4.5)

    # Subtle deterministic idle gaze micro-saccades (mostly audience-centered)
    if all(ch in expr_vals for ch in GAZE_CHANNEL_NAMES):
        t_g = rng.uniform(1.2, 2.6)
        dur_s = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
        while t_g < dur_s - 0.4:
            hold = rng.uniform(0.45, 0.95)
            ch_pick = rng.choice(["lookLeft", "lookRight", "lookUp"])
            amp = rng.uniform(0.08, 0.18)
            s0 = int(t_g * sample_rate)
            s1 = int(min(dur_s, t_g + hold) * sample_rate)
            for i in range(n_grid):
                e = _envelope(float(grid[i]), s0, s1, 0.08 * sample_rate, 0.12 * sample_rate)
                if e > 0.0:
                    expr_vals[ch_pick][i] = max(expr_vals[ch_pick][i], amp * e)
            t_g += hold + rng.uniform(1.8, 3.4)

    # Apply manual expression / gaze / emphasis cues (override auto on affected channels)
    for c in resolved_cues:
        s0 = int(c.resolved_start_sample or 0)
        s1 = int(c.resolved_end_sample or s0)
        b_in = float(c.blend_in_samples if c.blend_in_samples is not None else int(0.12 * sample_rate))
        b_out = float(c.blend_out_samples if c.blend_out_samples is not None else int(0.16 * sample_rate))

        if c.kind == "expression" and c.target:
            if c.target in EXPRESSION_PRESETS:
                preset = EXPRESSION_PRESETS[c.target]
                for ch, base_v in preset.items():
                    if ch not in expr_vals:
                        continue
                    tgt = clamp(base_v * c.intensity, 0.0, 1.0)
                    for i in range(n_grid):
                        e = _envelope(float(grid[i]), s0, s1, b_in, b_out)
                        if e > 0.0:
                            expr_vals[ch][i] = (1.0 - e) * expr_vals[ch][i] + e * tgt
            elif c.target in expr_vals:
                tgt = clamp(c.intensity, 0.0, 1.0)
                for i in range(n_grid):
                    e = _envelope(float(grid[i]), s0, s1, b_in, b_out)
                    if e > 0.0:
                        expr_vals[c.target][i] = (1.0 - e) * expr_vals[c.target][i] + e * tgt

        elif c.kind == "gaze":
            g_map = {
                "center": {},
                "left": {"lookLeft": 0.78 * c.intensity},
                "right": {"lookRight": 0.78 * c.intensity},
                "up": {"lookUp": 0.65 * c.intensity},
                "down": {"lookDown": 0.65 * c.intensity},
            }
            targets = g_map.get(c.direction or "center", {})
            for i in range(n_grid):
                e = _envelope(float(grid[i]), s0, s1, 0.07 * sample_rate, 0.11 * sample_rate)
                if e > 0.0:
                    for gch in GAZE_CHANNEL_NAMES:
                        if gch in expr_vals:
                            tgt = clamp(targets.get(gch, 0.0), 0.0, 1.0)
                            expr_vals[gch][i] = (1.0 - e) * expr_vals[gch][i] + e * tgt

        elif c.kind == "emphasis" and "browInnerUp" in expr_vals:
            tgt = clamp(0.45 * c.intensity, 0.0, 1.0)
            for i in range(n_grid):
                e = _envelope(float(grid[i]), s0, s1, 0.08 * sample_rate, 0.16 * sample_rate)
                if e > 0.0:
                    expr_vals["browInnerUp"][i] = max(expr_vals["browInnerUp"][i], tgt * e)

    # Enforce bilabial closure protection on mouthSmile without altering speech lip channels!
    if "mouthSmile" in expr_vals and "mouthClose" in lip_tracks:
        close_track = lip_tracks["mouthClose"]
        for i in range(n_grid):
            mc = close_track.evaluate(float(grid[i]))
            fixed = enforce_mouth_closure({"mouthClose": mc, "mouthSmile": float(expr_vals["mouthSmile"][i])})
            expr_vals["mouthSmile"][i] = fixed["mouthSmile"]

    morph_tracks: dict[str, ScalarTrack] = {}
    for ch in rig.morph_channels:
        if ch in lip_tracks:
            morph_tracks[ch] = lip_tracks[ch]
        elif ch in expr_vals:
            morph_tracks[ch] = _compress_scalar_track(grid, np.clip(expr_vals[ch], 0.0, 1.0))
        else:
            morph_tracks[ch] = ScalarTrack(keyframes=[(0, 0.0), (total_samples, 0.0)])

    # 3. Spine, chest, neck, head bone motion (breathing + prosody nods + manual nod/turn/emphasis)
    euler_x = {b: np.zeros(n_grid, dtype=np.float64) for b in SPINE_HEAD_BONES if b in rig.bones}
    euler_y = {b: np.zeros(n_grid, dtype=np.float64) for b in SPINE_HEAD_BONES if b in rig.bones}
    euler_z = {b: np.zeros(n_grid, dtype=np.float64) for b in SPINE_HEAD_BONES if b in rig.bones}

    phase_breath = rng.uniform(0.0, 2.0 * math.pi)
    phase_sway = rng.uniform(0.0, 2.0 * math.pi)

    if "chest" in euler_x:
        euler_x["chest"] += 0.014 * np.sin(2.0 * math.pi * 0.24 * times + phase_breath)
        euler_y["chest"] += 0.012 * speech_mask * np.sin(2.0 * math.pi * 0.31 * times + phase_sway)
    if "neck" in euler_x:
        euler_x["neck"] += -0.008 * np.sin(2.0 * math.pi * 0.24 * times + phase_breath)
        euler_z["neck"] += 0.014 * speech_mask * np.sin(2.0 * math.pi * 0.37 * times + phase_sway)
    if "head" in euler_x:
        euler_y["head"] += 0.022 * speech_mask * np.sin(2.0 * math.pi * 0.29 * times + phase_sway)
        euler_z["head"] += 0.018 * speech_mask * np.cos(2.0 * math.pi * 0.43 * times + phase_breath)

    # Automatic gentle stress nods on prosodic peaks
    for beat in analysis.prosody_beats:
        if beat.strength < 0.50:
            continue
        nod_amp = 0.075 * beat.strength
        s0 = beat.sample
        for i in range(n_grid):
            e = _envelope(float(grid[i]), s0, s0 + int(0.05 * sample_rate), 0.09 * sample_rate, 0.19 * sample_rate)
            if e > 0.0:
                if "head" in euler_x:
                    euler_x["head"][i] += nod_amp * e
                if "neck" in euler_x:
                    euler_x["neck"][i] += 0.35 * nod_amp * e

    # Manual nod / turn / emphasis cues
    for c in resolved_cues:
        s0 = int(c.resolved_start_sample or 0)
        s1 = int(c.resolved_end_sample or s0)
        b_in = float(c.blend_in_samples if c.blend_in_samples is not None else int(0.14 * sample_rate))
        b_out = float(c.blend_out_samples if c.blend_out_samples is not None else int(0.18 * sample_rate))

        if c.kind in ("nod", "emphasis"):
            amp = 0.15 * c.intensity if c.kind == "nod" else 0.12 * c.intensity
            mid = 0.5 * (s0 + s1)
            half_w = max(0.08 * sample_rate, 0.5 * (s1 - s0))
            for i in range(n_grid):
                e = _envelope(float(grid[i]), int(mid - 0.15 * half_w), int(mid + 0.15 * half_w), half_w, half_w)
                if e > 0.0:
                    if "head" in euler_x:
                        euler_x["head"][i] += amp * e
                    if "neck" in euler_x:
                        euler_x["neck"][i] += 0.40 * amp * e
        elif c.kind == "turn":
            # +Y turns character's left (viewer right), -Y turns character's right (viewer left)
            sign = 1.0 if c.direction == "left" else (-1.0 if c.direction == "right" else 0.0)
            total_yaw = sign * 0.34 * c.intensity
            for i in range(n_grid):
                e = _envelope(float(grid[i]), s0, s1, b_in, b_out)
                if e > 0.0:
                    if "chest" in euler_y:
                        euler_y["chest"][i] = (1.0 - e) * euler_y["chest"][i] + e * (0.25 * total_yaw)
                    if "neck" in euler_y:
                        euler_y["neck"][i] = (1.0 - e) * euler_y["neck"][i] + e * (0.30 * total_yaw)
                    if "head" in euler_y:
                        euler_y["head"][i] = (1.0 - e) * euler_y["head"][i] + e * (0.45 * total_yaw)

    bone_tracks: dict[str, QuaternionTrack] = {}
    for b in SPINE_HEAD_BONES:
        if b not in rig.bones:
            continue
        limits = rig.bones[b].euler_limits_rad
        lx = limits.get("x", (-0.30, 0.30))
        ly = limits.get("y", (-0.45, 0.45))
        lz = limits.get("z", (-0.20, 0.20))
        quats = [
            quat_from_euler_xyz(
                clamp(float(euler_x[b][i]), lx[0], lx[1]),
                clamp(float(euler_y[b][i]), ly[0], ly[1]),
                clamp(float(euler_z[b][i]), lz[0], lz[1]),
            )
            for i in range(n_grid)
        ]
        bone_tracks[b] = _compress_quat_track(grid, quats)

    # 4. Arm poses via safe pose_graph intermediate transitions
    pose_events = _build_arm_pose_events(
        rig=rig,
        analysis=analysis,
        cues=resolved_cues,
        sample_rate=sample_rate,
        total_samples=total_samples,
        suppress_large_gestures=suppress_large,
    )
    waypoints, arm_kfs = _expand_arm_transitions(
        pose_events,
        rig=rig,
        sample_rate=sample_rate,
        total_samples=total_samples,
    )
    for b, kfs in arm_kfs.items():
        # Sample along smoothstep-eased SLERP on the 20ms grid for buttery easing
        arm_quats: list[QuatXYZW] = []
        kf_idx = 0
        n_kf = len(kfs)
        for i in range(n_grid):
            s = float(grid[i])
            while kf_idx + 1 < n_kf and s >= kfs[kf_idx + 1][0]:
                kf_idx += 1
            if kf_idx + 1 >= n_kf:
                arm_quats.append(kfs[-1][1])
            else:
                s0, q0 = kfs[kf_idx]
                s1, q1 = kfs[kf_idx + 1]
                t = smoothstep(float(s0), float(s1), s)
                arm_quats.append(quat_slerp(q0, q1, t))
        bone_tracks[b] = _compress_quat_track(grid, arm_quats)

    # Ensure every bone in rig has a track
    for b in rig.bones:
        if b not in bone_tracks:
            bone_tracks[b] = QuaternionTrack(keyframes=[(0, IDENTITY_XYZW), (total_samples, IDENTITY_XYZW)])

    return (morph_tracks, bone_tracks, resolved_cues, waypoints)
