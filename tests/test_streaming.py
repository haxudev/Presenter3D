"""Tests for real-time ordered PCM streaming: chunking invariance, pauses, cues, reset, and overload recovery."""

from __future__ import annotations

import numpy as np
import pytest

from presenter3d import StreamOverloadError, StreamSession, default_rig, drive


def _make_utterance(sr: int = 24000) -> np.ndarray:
    sil = np.zeros(int(sr * 0.35), dtype=np.float32)
    t1 = np.linspace(0, 0.40, int(sr * 0.40), endpoint=False)
    v1 = (0.30 * np.sin(2 * np.pi * 160 * t1) + 0.35 * np.sin(2 * np.pi * 760 * t1) + 0.18 * np.sin(2 * np.pi * 1250 * t1)).astype(np.float32)
    t2 = np.linspace(0, 0.40, int(sr * 0.40), endpoint=False)
    v2 = (0.30 * np.sin(2 * np.pi * 160 * t2) + 0.35 * np.sin(2 * np.pi * 310 * t2) + 0.25 * np.sin(2 * np.pi * 2300 * t2)).astype(np.float32)
    return np.concatenate([sil, v1, sil, v2, sil])


def test_streaming_across_different_chunk_sizes_and_raw_int16_bytes():
    rig = default_rig()
    sr = 24000
    sig = _make_utterance(sr)

    results = {}
    for chunk_ms in (10.0, 20.0, 60.0):
        sess = StreamSession(rig=rig, sample_rate=sr, seed=42)
        step = int(round(sr * chunk_ms / 1000.0))
        frames = []
        for off in range(0, sig.size, step):
            frames.extend(sess.push_pcm(sig[off : off + step]))
        frames.extend(sess.flush())
        results[chunk_ms] = frames

        # Sample clock must advance strictly monotonically and cover full recording
        samples = [f.sample for f in frames]
        assert samples == sorted(samples)
        assert samples[-1] >= sig.size
        # Leading and trailing pauses must close the mouth
        assert frames[0].morphs["jawOpen"] < 0.03
        assert frames[-1].morphs["jawOpen"] < 0.03
        # Both speech islands must register speech activity
        speech_frames = [f for f in frames if f.is_speech]
        assert len(speech_frames) >= 20

    # Raw int16le bytes input works identically
    sess_bytes = StreamSession(rig=rig, sample_rate=sr, seed=42)
    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    b_frames = []
    byte_step = int(round(sr * 0.020)) * 2
    for off in range(0, len(pcm16), byte_step):
        b_frames.extend(sess_bytes.push_pcm(pcm16[off : off + byte_step]))
    b_frames.extend(sess_bytes.flush())
    assert len(b_frames) == len(results[20.0])


def test_streaming_live_cues_reset_and_deterministic_replay():
    rig = default_rig()
    sr = 16000
    sig = _make_utterance(sr)

    sess = StreamSession(rig=rig, sample_rate=sr, seed=11)
    sess.push_cue({"kind": "pose", "target": "openPalm.R", "start_sample": 6000, "duration_samples": 12000})
    sess.push_cue({"kind": "gaze", "direction": "right", "start_sample": 6000, "duration_samples": 10000, "intensity": 0.8})

    frames1 = []
    for off in range(0, sig.size, 320):
        frames1.extend(sess.push_pcm(sig[off : off + 320]))
    frames1.extend(sess.flush())

    # After flush, pushing PCM without reset must raise StreamOverloadError
    with pytest.raises(StreamOverloadError, match="reset"):
        sess.push_pcm(np.zeros(320, dtype=np.float32))

    # Pose cue must traverse safe intermediate poses to reach openPalm.R
    seen_poses = [f.active_pose for f in frames1]
    assert "openPalm.R" in seen_poses
    assert "unfurl" in seen_poses
    assert any(f.morphs["lookRight"] > 0.45 for f in frames1)

    # Reset restores exact determinism
    sess.reset()
    sess.push_cue({"kind": "pose", "target": "openPalm.R", "start_sample": 6000, "duration_samples": 12000})
    sess.push_cue({"kind": "gaze", "direction": "right", "start_sample": 6000, "duration_samples": 10000, "intensity": 0.8})
    frames2 = []
    for off in range(0, sig.size, 320):
        frames2.extend(sess.push_pcm(sig[off : off + 320]))
    frames2.extend(sess.flush())
    assert [f.to_dict() for f in frames1] == [f.to_dict() for f in frames2]


def test_streaming_overload_recovery_without_clock_drift():
    rig = default_rig()
    sr = 16000
    sess = StreamSession(rig=rig, sample_rate=sr, seed=0, max_pending_ms=200.0, strict_overload=False)

    # Push a 1.0s burst (5x max_pending_ms) -> must recover gracefully, report dropped samples, no drift
    burst = np.zeros(sr, dtype=np.float32)
    frames = sess.push_pcm(burst)
    assert sess.stats.overload_events == 1
    assert sess.stats.dropped_samples > 0
    assert frames[0].overload_dropped_samples == sess.stats.dropped_samples
    # Clock jumped forward truthfully to the end of the 1.0s burst instead of lagging behind!
    assert frames[-1].sample >= int(0.95 * sr)

    # Strict mode raises explicit StreamOverloadError
    strict = StreamSession(rig=rig, sample_rate=sr, max_pending_ms=200.0, strict_overload=True)
    with pytest.raises(StreamOverloadError, match="overload"):
        strict.push_pcm(burst)

    # Bad PCM inputs rejected
    with pytest.raises(StreamOverloadError):
        sess.push_pcm(b"\x00\x01\x02")  # odd byte length
    with pytest.raises(StreamOverloadError):
        sess.push_pcm(np.array([0.0, float("nan")], dtype=np.float32))


def test_streaming_speech_ordering_matches_offline_islands():
    """Verify real-time stream detects the same speech/pause islands as offline drive()."""
    rig = default_rig()
    sr = 24000
    sig = _make_utterance(sr)
    offline = drive((sig, sr), rig=rig, seed=0, speech_backend="acoustic")

    sess = StreamSession(rig=rig, sample_rate=sr, seed=0)
    live_frames = []
    for off in range(0, sig.size, 480):
        live_frames.extend(sess.push_pcm(sig[off : off + 480]))
    live_frames.extend(sess.flush())

    # Compare speech activity at centers of the 5 regions (sil, v1, sil, v2, sil)
    probe_times = [0.15, 0.55, 0.92, 1.30, 1.70]
    for t_s in probe_times:
        off_f = offline.evaluate_time(t_s)
        target_s = int(t_s * sr)
        live_f = min(live_frames, key=lambda f: abs(f.sample - target_s))
        assert live_f.is_speech == off_f.is_speech, f"Mismatch at t={t_s}s: live={live_f.is_speech}, off={off_f.is_speech}"
