"""Audio decoding and validation for WAV, MP3, and M4A inputs."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import AudioDecodeError

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


@dataclass(frozen=True)
class DecodedAudio:
    """Decoded mono float32 audio with canonical sample-clock metadata."""

    samples: np.ndarray  # shape (N,), float32 in [-1, 1]
    sample_rate: int
    original_sample_rate: int
    channels: int
    format_name: str
    sha256: str
    source_name: str | None = None

    @property
    def total_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_seconds(self) -> float:
        return self.total_samples / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def resampled(self, target_sr: int) -> np.ndarray:
        """Deterministically resample mono audio to ``target_sr`` (float32)."""
        if target_sr <= 0:
            raise AudioDecodeError(f"Invalid target sample rate: {target_sr}")
        if self.sample_rate == target_sr or self.total_samples == 0:
            return self.samples.astype(np.float32, copy=False)
        g = math.gcd(int(target_sr), int(self.sample_rate))
        up = int(target_sr) // g
        down = int(self.sample_rate) // g
        y = resample_poly(self.samples.astype(np.float64), up, down)
        return np.clip(y, -1.0, 1.0).astype(np.float32)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "format": self.format_name,
            "original_sample_rate": self.original_sample_rate,
            "channels": self.channels,
            "sha256": self.sha256,
            "source_name": self.source_name,
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_with_ffprobe(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise AudioDecodeError(
            f"Cannot decode {path.name}: format requires FFmpeg/ffprobe in PATH, but ffprobe was not found."
        )
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,sample_rate,channels,duration:format=format_name,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AudioDecodeError(f"Corrupt or unreadable media file {path.name}: {proc.stderr.strip()}")
    try:
        info = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AudioDecodeError(f"Failed to parse ffprobe output for {path.name}: {exc}") from exc
    streams = info.get("streams", [])
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise AudioDecodeError(f"Missing audio track in {path.name}: no audio stream present.")
    return audio_streams[0]


def _decode_with_ffmpeg(path: Path) -> DecodedAudio:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioDecodeError(
            f"Cannot decode {path.name}: FFmpeg is required for MP3/M4A decoding and was not found in PATH."
        )
    stream = _probe_with_ffprobe(path)
    sr = int(stream.get("sample_rate") or 0)
    channels = int(stream.get("channels") or 1)
    if sr <= 0:
        raise AudioDecodeError(f"Invalid sample rate reported for {path.name}: {sr}")

    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioDecodeError(f"FFmpeg failed to decode audio {path.name}: {err}")
    raw = proc.stdout
    if len(raw) < 4 or (len(raw) % 4) != 0:
        raise AudioDecodeError(f"Decoded audio from {path.name} is empty or truncated ({len(raw)} bytes).")
    samples = np.frombuffer(raw, dtype="<f4").copy()
    if not np.all(np.isfinite(samples)):
        raise AudioDecodeError(f"Decoded audio from {path.name} contains non-finite values.")
    samples = np.clip(samples, -1.0, 1.0)
    return DecodedAudio(
        samples=samples,
        sample_rate=sr,
        original_sample_rate=sr,
        channels=channels,
        format_name=path.suffix.lstrip(".").lower() or str(stream.get("codec_name", "unknown")),
        sha256=_sha256_file(path),
        source_name=path.name,
    )


def load_audio(audio: str | Path | tuple[np.ndarray, int]) -> DecodedAudio:
    """Load WAV, MP3, or M4A file (or ``(samples, sample_rate)`` tuple) into canonical mono float32."""
    if isinstance(audio, tuple):
        if len(audio) != 2:
            raise AudioDecodeError("In-memory audio must be a (samples, sample_rate) tuple.")
        arr, sr = audio
        sr_int = int(sr)
        if sr_int <= 0:
            raise AudioDecodeError(f"Invalid sample_rate: {sr_int}")
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 2:
            channels = int(x.shape[1])
            x = x.mean(axis=1, dtype=np.float32)
        elif x.ndim == 1:
            channels = 1
        else:
            raise AudioDecodeError(f"Audio array must be 1D or 2D, got shape {x.shape}")
        if x.size == 0:
            raise AudioDecodeError("In-memory audio array is empty (0 samples).")
        if not np.all(np.isfinite(x)):
            raise AudioDecodeError("In-memory audio array contains NaN or Inf values.")
        x = np.clip(x, -1.0, 1.0)
        return DecodedAudio(
            samples=x,
            sample_rate=sr_int,
            original_sample_rate=sr_int,
            channels=channels,
            format_name="pcm_memory",
            sha256=_sha256_bytes(x.tobytes()),
            source_name=None,
        )

    p = Path(audio)
    if not p.exists():
        raise AudioDecodeError(f"Audio file not found: {p}")
    if not p.is_file():
        raise AudioDecodeError(f"Audio path is not a file: {p}")
    if p.stat().st_size == 0:
        raise AudioDecodeError(f"Audio file is empty (0 bytes): {p.name}")

    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise AudioDecodeError(
            f"Unsupported audio extension {ext!r} for {p.name}; supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Try native soundfile first for WAV/FLAC/OGG/MP3 when supported by libsndfile
    sf_error: Exception | None = None
    if ext in {".wav", ".flac", ".ogg", ".mp3"}:
        try:
            info = sf.info(str(p))
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if data.shape[0] == 0:
                raise AudioDecodeError(f"Audio file {p.name} contains 0 frames.")
            if not np.all(np.isfinite(data)):
                raise AudioDecodeError(f"Audio file {p.name} contains NaN or Inf samples.")
            mono = data.mean(axis=1, dtype=np.float32)
            mono = np.clip(mono, -1.0, 1.0)
            return DecodedAudio(
                samples=mono,
                sample_rate=int(sr),
                original_sample_rate=int(sr),
                channels=int(info.channels),
                format_name=ext.lstrip("."),
                sha256=_sha256_file(p),
                source_name=p.name,
            )
        except AudioDecodeError:
            raise
        except Exception as exc:
            sf_error = exc
            if ext == ".wav":
                # Validate whether corrupt WAV or misnamed container
                raise AudioDecodeError(f"Failed to decode WAV file {p.name}: {exc}") from exc

    # Fallback to FFmpeg (handles M4A/AAC and MP3 reliably, also detects missing audio tracks)
    try:
        return _decode_with_ffmpeg(p)
    except AudioDecodeError:
        raise
    except Exception as exc:
        detail = f" (soundfile error: {sf_error})" if sf_error else ""
        raise AudioDecodeError(f"Failed to decode audio file {p.name}: {exc}{detail}") from exc
