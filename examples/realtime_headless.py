"""Windowless real-time PCM streaming consumer example (chunked replay, pause, cue, overload, reset)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from presenter3d import StreamSession, load_audio, load_rig


def run_chunked_replay(audio_path: str | Path, *, rig_path: str | None, chunk_ms: float) -> dict:
    rig = load_rig(rig_path)
    decoded = load_audio(audio_path)
    session = StreamSession(rig=rig, sample_rate=decoded.sample_rate, seed=42, max_pending_ms=250.0)

    # Schedule a live gesture + gaze override partway through the stream
    mid_sample = decoded.total_samples // 2
    session.push_cue({
        "kind": "pose",
        "target": "openPalm.R",
        "start_sample": mid_sample,
        "duration_samples": int(0.9 * decoded.sample_rate),
    })
    session.push_cue({
        "kind": "gaze",
        "direction": "left",
        "start_sample": mid_sample,
        "duration_samples": int(0.6 * decoded.sample_rate),
        "intensity": 0.7,
    })

    chunk_samples = max(1, int(round(decoded.sample_rate * chunk_ms / 1000.0)))
    frames = []
    for off in range(0, decoded.total_samples, chunk_samples):
        frames.extend(session.push_pcm(decoded.samples[off : off + chunk_samples]))

    # Inject a 0.4s silence pause, then flush
    frames.extend(session.push_pcm(np.zeros(int(0.4 * decoded.sample_rate), dtype=np.float32)))
    frames.extend(session.flush())

    # Demonstrate overload recovery after reset
    session.reset()
    burst = np.zeros(int(0.8 * decoded.sample_rate), dtype=np.float32)  # exceeds 250ms max_pending_ms
    burst_frames = session.push_pcm(burst)
    overload_stats = {
        "overload_events": session.stats.overload_events,
        "dropped_samples": session.stats.dropped_samples,
        "post_overload_frames": len(burst_frames),
        "last_sample_after_burst": burst_frames[-1].sample if burst_frames else 0,
    }

    visemes = {}
    poses = []
    for pf in frames:
        visemes[pf.viseme] = visemes.get(pf.viseme, 0) + 1
        if not poses or poses[-1] != pf.active_pose:
            poses.append(pf.active_pose)

    return {
        "chunk_ms": chunk_ms,
        "frames_emitted": len(frames),
        "last_sample": frames[-1].sample if frames else 0,
        "expected_min_samples": decoded.total_samples,
        "viseme_counts": visemes,
        "pose_sequence": poses,
        "overload_recovery_demo": overload_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Windowless real-time Presenter3D PCM consumer example.")
    parser.add_argument("audio", help="Input audio recording to stream in chunks")
    parser.add_argument("--rig", default=None, help="Optional avatar-pack dir or rig.json")
    parser.add_argument("--chunk-ms", type=float, default=20.0, help="Simulated PCM chunk size in ms")
    args = parser.parse_args()

    summary = run_chunked_replay(args.audio, rig_path=args.rig, chunk_ms=args.chunk_ms)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
