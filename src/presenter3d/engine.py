"""Public offline SDK orchestration: ``drive`` and ``edit_cues``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .audio import load_audio
from .errors import CueValidationError
from .motion import synthesize_motion
from .rig import load_rig
from .schema import (
    Cue,
    PERFORMANCE_SCHEMA_VERSION,
    Performance,
    RigSpec,
    SPEECH_LIP_CHANNELS,
)
from .speech.pipeline import analyze_speech


def load_cues(source: str | Path | Sequence[Cue | dict] | None) -> list[Cue]:
    """Load cue directives from a JSON file path, dict list, or Cue sequence."""
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise CueValidationError(f"Cues JSON file not found: {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CueValidationError(f"Invalid JSON in cues file {p}: {exc}") from exc
        items = raw.get("cues", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise CueValidationError(f"Cues file {p} must contain a JSON array or {{'cues': [...]}}.")
        return [Cue.from_dict(item) for item in items]
    return [Cue.from_dict(item) for item in source]


def drive(
    audio: str | Path | tuple[np.ndarray, int],
    *,
    transcript: str | None = None,
    cues: str | Path | Sequence[Cue | dict] | None = None,
    seed: int = 0,
    rig: str | Path | RigSpec | None = None,
    camera: str = "half",
    asr_model_dir: str | Path | None = None,
    speech_backend: str = "auto",
) -> Performance:
    """Drive a 3D presenter performance from audio (WAV, MP3, M4A, or in-memory PCM).

    Separates audio decoding, phonetic/prosodic speech analysis, and motion/cue synthesis
    so performances can be saved, inspected, edited, and replayed without re-recognizing speech.
    """
    rig_spec = load_rig(rig)
    decoded = load_audio(audio)
    cue_list = load_cues(cues)

    analysis = analyze_speech(
        decoded,
        transcript=transcript,
        asr_model_dir=asr_model_dir,
        backend=speech_backend,
    )

    morph_tracks, bone_tracks, resolved_cues, pose_timeline = synthesize_motion(
        rig=rig_spec,
        analysis=analysis,
        sample_rate=decoded.sample_rate,
        total_samples=decoded.total_samples,
        cues=cue_list,
        seed=seed,
        camera=camera,
    )

    perf = Performance(
        schema_version=PERFORMANCE_SCHEMA_VERSION,
        avatar_id=rig_spec.avatar_id,
        avatar_version=rig_spec.avatar_version,
        rig_schema_version=rig_spec.schema_version,
        sample_rate=decoded.sample_rate,
        total_samples=decoded.total_samples,
        seed=int(seed),
        camera_hint=camera,
        source_audio=decoded.metadata_dict(),
        analysis=analysis,
        cues=resolved_cues,
        morph_tracks=morph_tracks,
        bone_tracks=bone_tracks,
        pose_timeline=pose_timeline,
    )
    perf.validate(rig=rig_spec)
    return perf


def edit_cues(
    performance: Performance | str | Path,
    cues: str | Path | Sequence[Cue | dict] | None,
    *,
    rig: str | Path | RigSpec | None = None,
    seed: int | None = None,
    camera: str | None = None,
) -> Performance:
    """Re-synthesize gestures, expressions, gaze, and head motion without re-running speech analysis.

    Guarantees that all speech lip tracks (``jawOpen``, ``mouthClose``, ``mouthFunnel``,
    ``mouthPucker``, ``mouthStretch``, ``mouthLowerIn``, ``mouthUpperUp``) remain bit-for-bit identical.
    """
    rig_spec = load_rig(rig)
    base = (
        Performance.load(performance, rig=rig_spec)
        if isinstance(performance, (str, Path))
        else performance
    )
    base.validate(rig=rig_spec)
    cue_list = load_cues(cues)

    existing_lips = {
        ch: base.morph_tracks[ch]
        for ch in SPEECH_LIP_CHANNELS
        if ch in base.morph_tracks
    }
    use_seed = base.seed if seed is None else int(seed)
    use_camera = base.camera_hint if camera is None else camera

    morph_tracks, bone_tracks, resolved_cues, pose_timeline = synthesize_motion(
        rig=rig_spec,
        analysis=base.analysis,
        sample_rate=base.sample_rate,
        total_samples=base.total_samples,
        cues=cue_list,
        seed=use_seed,
        camera=use_camera,
        existing_lip_tracks=existing_lips,
    )

    updated = Performance(
        schema_version=base.schema_version,
        avatar_id=base.avatar_id,
        avatar_version=base.avatar_version,
        rig_schema_version=base.rig_schema_version,
        sample_rate=base.sample_rate,
        total_samples=base.total_samples,
        seed=use_seed,
        camera_hint=use_camera,
        source_audio=dict(base.source_audio),
        analysis=base.analysis,
        cues=resolved_cues,
        morph_tracks=morph_tracks,
        bone_tracks=bone_tracks,
        pose_timeline=pose_timeline,
    )
    updated.validate(rig=rig_spec)
    return updated
