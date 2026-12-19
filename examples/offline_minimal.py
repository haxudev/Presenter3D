"""Minimal offline SDK usage example: drive -> inspect -> edit_cues (mouth unchanged)."""

from __future__ import annotations

import argparse
from pathlib import Path

from presenter3d import drive, edit_cues, load_rig
from presenter3d.schema import SPEECH_LIP_CHANNELS


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Presenter3D offline SDK example.")
    parser.add_argument("audio", help="Path to input WAV, MP3, or M4A file")
    parser.add_argument("--rig", default=None, help="Path to avatar-pack directory or rig.json")
    parser.add_argument("--out-dir", default="out_demo", help="Directory for output performance JSONs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rig = load_rig(args.rig)

    # 1. Analyze audio and generate baseline performance
    perf = drive(args.audio, rig=rig, seed=args.seed)
    base_path = perf.save(out_dir / "performance_auto.json")
    print(f"Saved baseline performance: {base_path}")
    print(
        f"  backend={perf.analysis.backend}, sample_rate={perf.sample_rate}, "
        f"total_samples={perf.total_samples}, duration={perf.duration_seconds:.3f}s, "
        f"segments={len(perf.analysis.segments)}, review_spans={len(perf.analysis.review_spans)}"
    )

    # 2. Edit gestures/expressions WITHOUT re-running speech recognition
    mid = perf.total_samples // 2
    span = min(int(1.2 * perf.sample_rate), max(1, perf.total_samples - mid - 1))
    edited = edit_cues(
        perf,
        cues=[
            {"kind": "pose", "target": "openPalm.R", "start_sample": max(0, mid - span // 2), "duration_samples": span},
            {"kind": "turn", "direction": "right", "start_sample": max(0, mid - span // 2), "duration_samples": span, "intensity": 0.75},
            {"kind": "gaze", "direction": "right", "start_sample": max(0, mid - span // 2), "duration_samples": span, "intensity": 0.6},
            {"kind": "expression", "target": "smile", "start_sample": 0, "end_sample": perf.total_samples, "intensity": 0.8},
        ],
        rig=rig,
    )
    edited_path = edited.save(out_dir / "performance_edited.json")
    print(f"Saved edited-gesture performance: {edited_path}")

    # 3. Verify speech lip channels stayed bit-for-bit identical
    for ch in SPEECH_LIP_CHANNELS:
        assert perf.morph_tracks[ch].keyframes == edited.morph_tracks[ch].keyframes, f"Lip channel {ch} changed!"
    print("Verified: all 7 speech lip morph channels are bit-for-bit identical after gesture edit.")


if __name__ == "__main__":
    main()
