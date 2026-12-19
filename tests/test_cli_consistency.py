"""Tests verifying exact SDK <-> CLI parity and non-zero exit codes on invalid inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from presenter3d import Performance, default_rig, drive, edit_cues
from presenter3d.cli import main as cli_main


def _make_wav(path: Path, sr: int = 24000) -> Path:
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    env = np.where((t > 0.2) & (t < 1.0), 1.0, 0.0)
    sig = (env * (0.28 * np.sin(2 * np.pi * 165 * t) + 0.30 * np.sin(2 * np.pi * 700 * t))).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")
    return path


def test_sdk_and_cli_drive_and_edit_cues_produce_identical_json(tmp_path: Path):
    rig = default_rig()
    rig_path = rig.save(tmp_path / "rig.json")
    wav_path = _make_wav(tmp_path / "clip.wav")

    # SDK drive
    sdk_perf = drive(wav_path, rig=rig_path, seed=17, speech_backend="acoustic")

    # CLI drive
    cli_out = tmp_path / "cli_perf.json"
    rc = cli_main([
        "drive",
        str(wav_path),
        "--rig",
        str(rig_path),
        "--seed",
        "17",
        "--backend",
        "acoustic",
        "--out",
        str(cli_out),
    ])
    assert rc == 0
    cli_perf = Performance.load(cli_out, rig=rig)
    assert cli_perf.to_dict() == sdk_perf.to_dict()

    # SDK vs CLI edit-cues parity
    cues_data = {
        "cues": [
            {"kind": "pose", "target": "openPalm.R", "start_sample": 6000, "end_sample": 18000},
            {"kind": "gaze", "direction": "right", "start_sample": 6000, "end_sample": 16000, "intensity": 0.7},
        ]
    }
    cues_file = tmp_path / "cues.json"
    cues_file.write_text(json.dumps(cues_data), encoding="utf-8")

    sdk_edited = edit_cues(sdk_perf, cues_file, rig=rig_path)
    cli_edited_path = tmp_path / "cli_edited.json"
    rc2 = cli_main([
        "edit-cues",
        str(cli_out),
        "--rig",
        str(rig_path),
        "--cues",
        str(cues_file),
        "--out",
        str(cli_edited_path),
    ])
    assert rc2 == 0
    cli_edited = Performance.load(cli_edited_path, rig=rig)
    assert cli_edited.to_dict() == sdk_edited.to_dict()

    # Validate & inspect commands succeed
    assert cli_main(["validate", "--rig", str(rig_path), "--performance", str(cli_edited_path)]) == 0
    assert cli_main(["inspect", str(cli_edited_path), "--rig", str(rig_path), "--sample", "12000"]) == 0


def test_cli_returns_nonzero_exit_codes_on_errors(tmp_path: Path):
    # Missing audio -> exit code 2 (AudioDecodeError)
    rc_audio = cli_main(["drive", str(tmp_path / "missing.wav"), "--out", str(tmp_path / "o.json")])
    assert rc_audio == 2

    # Bad cues JSON -> exit code 5 (CueValidationError)
    wav_path = _make_wav(tmp_path / "ok.wav")
    bad_cues = tmp_path / "bad_cues.json"
    bad_cues.write_text(json.dumps([{"kind": "pose", "target": "no_such_pose", "start_sample": 0}]), encoding="utf-8")
    rc_cue = cli_main(["drive", str(wav_path), "--cues", str(bad_cues), "--out", str(tmp_path / "o2.json")])
    assert rc_cue == 5

    # Invalid rig.json -> exit code 3 (RigValidationError)
    bad_rig = tmp_path / "bad_rig.json"
    bad_rig.write_text("{not valid json", encoding="utf-8")
    rc_rig = cli_main(["validate", "--rig", str(bad_rig)])
    assert rc_rig == 3
