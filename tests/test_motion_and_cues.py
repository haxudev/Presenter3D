"""Tests for deterministic seeding, safe arm pose transitions, cue overrides, and mouth invariance on edit_cues."""

from __future__ import annotations

import math

import numpy as np
import pytest

from presenter3d import (
    CueValidationError,
    default_rig,
    drive,
    edit_cues,
)
from presenter3d.math3d import quat_angle_rad
from presenter3d.schema import SPEECH_LIP_CHANNELS, WordToken


def _make_speech_clip(sr: int = 16000, dur_s: float = 2.0) -> np.ndarray:
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    env = np.where((t > 0.25) & (t < dur_s - 0.25), 1.0, 0.0)
    # Include a brief low-frequency murmur segment at 0.90..1.05s to trigger bilabial closure
    sig = np.zeros_like(t)
    speech_mask = env > 0.5
    sig[speech_mask] = (
        0.30 * np.sin(2 * np.pi * 160 * t[speech_mask])
        + 0.35 * np.sin(2 * np.pi * 760 * t[speech_mask])
        + 0.18 * np.sin(2 * np.pi * 1300 * t[speech_mask])
    )
    m_mask = (t >= 0.90) & (t <= 1.08)
    sig[m_mask] = 0.38 * np.sin(2 * np.pi * 150 * t[m_mask]) + 0.15 * np.sin(2 * np.pi * 300 * t[m_mask])
    return sig.astype(np.float32)


def test_deterministic_seed_produces_identical_performance():
    rig = default_rig()
    sig = _make_speech_clip()
    p1 = drive((sig, 16000), rig=rig, seed=123, speech_backend="acoustic")
    p2 = drive((sig, 16000), rig=rig, seed=123, speech_backend="acoustic")
    p3 = drive((sig, 16000), rig=rig, seed=999, speech_backend="acoustic")

    assert p1.to_dict() == p2.to_dict()
    # Different seed changes stochastic blink/gaze/sway phases
    assert p1.to_dict() != p3.to_dict()


def test_edit_cues_changes_gestures_without_altering_speech_lip_channels():
    rig = default_rig()
    sig = _make_speech_clip()
    base = drive((sig, 16000), rig=rig, seed=42, speech_backend="acoustic")

    cues = [
        {"kind": "pose", "target": "openPalm.R", "start_sample": 8000, "end_sample": 20000},
        {"kind": "turn", "direction": "right", "start_sample": 8000, "end_sample": 20000, "intensity": 0.8},
        {"kind": "gaze", "direction": "left", "start_sample": 10000, "end_sample": 18000, "intensity": 0.75},
        {"kind": "expression", "target": "smile", "start_sample": 0, "end_sample": 32000, "intensity": 1.0},
    ]
    edited = edit_cues(base, cues, rig=rig)

    # All 7 speech lip morph channels must stay BIT-FOR-BIT identical
    for ch in SPEECH_LIP_CHANNELS:
        assert edited.morph_tracks[ch].keyframes == base.morph_tracks[ch].keyframes

    # Arm pose must route through intermediate poses (fold -> release -> talk -> unfurl -> openPalm.R)
    pose_seq = [p for _, p in edited.pose_timeline]
    assert "openPalm.R" in pose_seq
    assert "unfurl" in pose_seq
    assert "release" in pose_seq
    # Never jump directly from fold to openPalm.R
    for a, b in zip(pose_seq, pose_seq[1:]):
        if a != b:
            assert b in rig.pose_graph[a], f"Unsafe direct jump {a} -> {b}"

    # Forearm rotation at cue midpoint must actually differ from baseline
    f_base = base.evaluate(14000, rig=rig)
    f_edit = edited.evaluate(14000, rig=rig)
    ang = math.degrees(quat_angle_rad(f_base.bone_deltas_xyzw["forearm.R"], f_edit.bone_deltas_xyzw["forearm.R"]))
    assert ang > 10.0

    # Gaze override took effect
    assert f_edit.morphs["lookLeft"] > 0.45

    # Manual full-intensity smile must NOT break bilabial closure during /m/ murmur around 0.98s
    f_m = edited.evaluate_time(0.99, rig=rig)
    if f_m.morphs["mouthClose"] > 0.70:
        assert f_m.morphs["jawOpen"] <= 0.03
        assert f_m.morphs["mouthSmile"] < 0.45


def test_word_anchored_cues_including_multichar_mandarin_and_error_on_miss():
    rig = default_rig()
    sig = _make_speech_clip()
    perf = drive((sig, 16000), rig=rig, seed=5, speech_backend="acoustic")

    # Inject aligned Chinese character tokens to test multi-char word anchoring ("白板")
    perf.analysis.words = [
        WordToken(0, "把", 4000, 6000, 0.9, "asr"),
        WordToken(1, "白", 6000, 9000, 0.9, "asr"),
        WordToken(2, "板", 9000, 12000, 0.9, "asr"),
        WordToken(3, "AI", 14000, 18000, 0.9, "asr"),
    ]

    edited = edit_cues(
        perf,
        cues=[
            {"kind": "pose", "target": "openPalm.R", "at_word": "白板", "duration_samples": 6000},
            {"kind": "nod", "at_word": "AI", "intensity": 0.9},
        ],
        rig=rig,
    )
    assert edited.cues[0].resolved_start_sample == 6000
    assert edited.cues[0].resolved_end_sample == 12000
    assert edited.cues[1].resolved_start_sample == 14000

    # Unmatched word anchor MUST raise CueValidationError
    with pytest.raises(CueValidationError, match="did not match"):
        edit_cues(perf, cues=[{"kind": "nod", "at_word": "不存在的词"}], rig=rig)


def test_invalid_cues_raise_actionable_errors():
    rig = default_rig()
    sig = _make_speech_clip(dur_s=1.0)
    perf = drive((sig, 16000), rig=rig, seed=0, speech_backend="acoustic")

    # Unknown gesture
    with pytest.raises(CueValidationError, match="unknown pose"):
        edit_cues(perf, cues=[{"kind": "pose", "target": "backflip", "start_sample": 1000}], rig=rig)

    # Out-of-range sample
    with pytest.raises(CueValidationError, match="out of audio range"):
        edit_cues(perf, cues=[{"kind": "nod", "start_sample": 999999}], rig=rig)

    # Unknown kind
    with pytest.raises(CueValidationError, match="unknown kind"):
        edit_cues(perf, cues=[{"kind": "teleport", "start_sample": 100}], rig=rig)

    # Out-of-range intensity
    with pytest.raises(CueValidationError, match="intensity"):
        edit_cues(perf, cues=[{"kind": "nod", "start_sample": 100, "intensity": 5.0}], rig=rig)
