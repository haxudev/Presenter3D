"""Tests for WAV/MP3/M4A decoding, corrupt/missing audio tracks, silence, and leading/trailing pause preservation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from presenter3d import AudioDecodeError, drive, load_audio


def _write_test_wav(path: Path, samples: np.ndarray, sr: int = 24000) -> Path:
    sf.write(str(path), samples.astype(np.float32), sr, subtype="PCM_16")
    return path


def test_missing_corrupt_empty_and_unsupported_audio_errors(tmp_path: Path):
    with pytest.raises(AudioDecodeError):
        load_audio(tmp_path / "does_not_exist.wav")

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioDecodeError):
        load_audio(empty)

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"RIFF\x00\x00\x00\x00NOT_A_VALID_WAV_HEADER_1234567890")
    with pytest.raises(AudioDecodeError):
        load_audio(corrupt)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(AudioDecodeError):
        load_audio(bad_ext)

    with pytest.raises(AudioDecodeError):
        load_audio((np.zeros(0, dtype=np.float32), 16000))

    nan_arr = np.array([0.0, float("nan"), 0.1], dtype=np.float32)
    with pytest.raises(AudioDecodeError):
        load_audio((nan_arr, 16000))


def test_video_only_m4a_without_audio_track_fails(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg not installed in PATH")
    no_audio_m4a = tmp_path / "video_only.m4a"
    # Create an MP4/M4A container containing ONLY a video stream (no audio track)
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.3",
            "-an",
            "-f",
            "mp4",
            str(no_audio_m4a),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    with pytest.raises(AudioDecodeError, match="audio"):
        load_audio(no_audio_m4a)


def test_wav_mp3_m4a_roundtrip_decoding(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg not installed in PATH")

    sr = 24000
    t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    sig = (0.35 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    wav_p = _write_test_wav(tmp_path / "sample.wav", sig, sr)
    mp3_p = tmp_path / "sample.mp3"
    m4a_p = tmp_path / "sample.m4a"

    for dst, codec in [(mp3_p, "libmp3lame"), (m4a_p, "aac")]:
        proc = subprocess.run(
            [ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(wav_p), "-c:a", codec, str(dst)],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    for path in (wav_p, mp3_p, m4a_p):
        dec = load_audio(path)
        assert dec.sample_rate == sr
        assert abs(dec.duration_seconds - 0.8) < 0.08
        perf = drive(path, seed=1, speech_backend="acoustic")
        assert perf.total_samples == dec.total_samples
        assert perf.sample_rate == dec.sample_rate


def test_pure_silence_keeps_mouth_closed_and_preserves_duration(tmp_path: Path):
    sr = 24000
    silence = np.zeros(int(sr * 1.5), dtype=np.float32)
    wav_p = _write_test_wav(tmp_path / "silence.wav", silence, sr)

    perf = drive(wav_p, seed=0, speech_backend="acoustic")
    assert perf.total_samples == int(sr * 1.5)
    assert perf.analysis.leading_silence_samples == int(sr * 1.5)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        frame = perf.evaluate(frac * perf.total_samples)
        assert frame.morphs["jawOpen"] < 0.02
        assert frame.morphs["mouthFunnel"] < 0.02
        assert frame.morphs["mouthPucker"] < 0.02
        assert frame.morphs["mouthClose"] >= 0.10
        assert not frame.is_speech


def test_leading_and_trailing_pauses_preserved_in_sample_clock(tmp_path: Path):
    sr = 24000
    lead = np.zeros(int(sr * 0.6), dtype=np.float32)
    t = np.linspace(0.0, 0.7, int(sr * 0.7), endpoint=False, dtype=np.float32)
    # Voiced harmonic vowel-like tone (F0=150Hz + F1=700Hz + F2=1200Hz)
    vowel = (
        0.30 * np.sin(2 * np.pi * 150 * t)
        + 0.35 * np.sin(2 * np.pi * 750 * t)
        + 0.20 * np.sin(2 * np.pi * 1200 * t)
    ).astype(np.float32)
    trail = np.zeros(int(sr * 0.5), dtype=np.float32)
    full = np.concatenate([lead, vowel, trail])
    wav_p = _write_test_wav(tmp_path / "padded.wav", full, sr)

    perf = drive(wav_p, seed=3, speech_backend="acoustic")
    assert perf.total_samples == full.size
    assert abs(perf.analysis.leading_silence_samples - lead.size) < int(0.08 * sr)
    assert abs(perf.analysis.trailing_silence_samples - trail.size) < int(0.08 * sr)

    # Mouth closed during leading & trailing pauses, open during middle vowel
    f_lead = perf.evaluate(int(0.25 * sr))
    f_mid = perf.evaluate(int(0.95 * sr))
    f_trail = perf.evaluate(int(1.60 * sr))
    assert f_lead.morphs["jawOpen"] < 0.03
    assert f_mid.morphs["jawOpen"] > 0.25
    assert f_trail.morphs["jawOpen"] < 0.03
