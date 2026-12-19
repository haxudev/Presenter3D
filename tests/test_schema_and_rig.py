"""Tests for versioned rig.json / performance.json contracts, avatar matching, and glTF quaternion math."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from presenter3d import (
    Performance,
    RigSpec,
    RigValidationError,
    VersionCompatibilityError,
    default_rig,
    drive,
)
from presenter3d.math3d import (
    IDENTITY_XYZW,
    blender_delta_to_gltf_local,
    gltf_local_to_blender_delta_wxyz,
    quat_angle_rad,
    quat_from_euler_xyz,
    quat_slerp,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
import numpy as np


def test_blender_to_gltf_quaternion_roundtrip():
    """Verify exact inverse between Blender wxyz local delta and glTF xyzw joint rotation."""
    rest_gltf = (0.49675, 0.674866, -0.507761, 0.199934)  # forearm.R rest rotation
    delta_wxyz = (0.709522, 0.317160, -0.003255, -0.629268)  # openPalm.R forearm.R delta
    delta_xyzw = wxyz_to_xyzw(delta_wxyz)

    gltf_local = blender_delta_to_gltf_local(rest_gltf, delta_xyzw)
    recovered_wxyz = gltf_local_to_blender_delta_wxyz(rest_gltf, gltf_local)
    recovered_xyzw = wxyz_to_xyzw(recovered_wxyz)

    err_deg = math.degrees(quat_angle_rad(delta_xyzw, recovered_xyzw))
    assert err_deg < 1e-4

    # Direct assignment (ignoring rest) must NOT equal the posed glTF rotation
    err_naive_deg = math.degrees(quat_angle_rad(delta_xyzw, gltf_local))
    assert err_naive_deg > 45.0


def test_slerp_handles_antipodal_quaternions():
    q0 = quat_from_euler_xyz(0.1, 0.2, 0.0)
    q1_neg = (-q0[0], -q0[1], -q0[2], -q0[3])
    mid = quat_slerp(q0, q1_neg, 0.5)
    assert math.degrees(quat_angle_rad(q0, mid)) < 1e-4


def test_rig_schema_version_and_relative_glb_validation(tmp_path: Path):
    rig = default_rig()
    rig_path = rig.save(tmp_path / "rig.json")
    loaded = RigSpec.load(rig_path)
    assert loaded.avatar_id == rig.avatar_id
    assert len(loaded.morph_channels["lookLeft"].targets) == 10

    # Major version mismatch must fail cleanly
    raw = json.loads(rig_path.read_text(encoding="utf-8"))
    raw["schema_version"] = "2.0.0"
    bad_ver = tmp_path / "rig_v2.json"
    bad_ver.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(VersionCompatibilityError):
        RigSpec.load(bad_ver)

    # Absolute GLB path must be rejected (no local paths in portable contracts)
    raw = json.loads(rig_path.read_text(encoding="utf-8"))
    raw["avatar_glb"] = str((tmp_path / "avatar.glb").resolve())
    bad_abs = tmp_path / "rig_abs.json"
    bad_abs.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RigValidationError):
        RigSpec.load(bad_abs)


def test_performance_avatar_version_mismatch_and_replay(tmp_path: Path):
    rig = default_rig()
    sr = 16000
    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    sig = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    perf = drive((sig, sr), rig=rig, seed=7, speech_backend="acoustic")
    perf_path = perf.save(tmp_path / "perf.json")

    reloaded = Performance.load(perf_path, rig=rig)
    f1 = perf.evaluate(sr // 2, rig=rig)
    f2 = reloaded.evaluate(sr // 2, rig=rig)
    assert f1.sample == f2.sample
    for ch in rig.morph_channels:
        assert abs(f1.morphs[ch] - f2.morphs[ch]) < 1e-4

    # Avatar version mismatch must fail with VersionCompatibilityError
    other_rig = RigSpec.from_dict({**rig.to_dict(), "avatar_version": "9.9.9"})
    with pytest.raises(VersionCompatibilityError):
        Performance.load(perf_path, rig=other_rig)


def test_pose_graph_enforces_intermediate_arm_transitions():
    rig = default_rig()
    assert rig.shortest_pose_path("fold", "openPalm.R") == [
        "fold",
        "release",
        "talk",
        "unfurl",
        "openPalm.R",
    ]
    assert rig.shortest_pose_path("openPalm.R", "fold") == [
        "openPalm.R",
        "unfurl",
        "talk",
        "release",
        "fold",
    ]
    assert rig.shortest_pose_path("fold", "beat") == ["fold", "release", "talk", "beat"]
