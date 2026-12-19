"""Presenter3D: audio-driven 3D upper-body digital presenter Python SDK."""

from __future__ import annotations

from .audio import DecodedAudio, load_audio
from .engine import drive, edit_cues, load_cues
from .errors import (
    AudioDecodeError,
    CueValidationError,
    FixtureConfigError,
    PresenterError,
    RenderAdapterError,
    RigValidationError,
    StreamOverloadError,
    VersionCompatibilityError,
)
from .rig import build_avatar_pack, default_rig, load_rig, verify_avatar_pack
from .schema import (
    ArticulatorySegment,
    BoneSpec,
    CameraPreset,
    Cue,
    MorphChannelSpec,
    PERFORMANCE_SCHEMA_VERSION,
    Performance,
    PoseFrame,
    ProsodyBeat,
    QuaternionTrack,
    RIG_SCHEMA_VERSION,
    ReviewSpan,
    RigSpec,
    ScalarTrack,
    SpeechAnalysis,
    WordToken,
)
from .streaming import StreamSession, StreamStats

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RIG_SCHEMA_VERSION",
    "PERFORMANCE_SCHEMA_VERSION",
    "drive",
    "edit_cues",
    "load_cues",
    "load_audio",
    "DecodedAudio",
    "load_rig",
    "default_rig",
    "build_avatar_pack",
    "verify_avatar_pack",
    "RigSpec",
    "BoneSpec",
    "MorphChannelSpec",
    "CameraPreset",
    "Performance",
    "PoseFrame",
    "Cue",
    "ScalarTrack",
    "QuaternionTrack",
    "SpeechAnalysis",
    "WordToken",
    "ArticulatorySegment",
    "ProsodyBeat",
    "ReviewSpan",
    "StreamSession",
    "StreamStats",
    "PresenterError",
    "AudioDecodeError",
    "RigValidationError",
    "VersionCompatibilityError",
    "CueValidationError",
    "StreamOverloadError",
    "RenderAdapterError",
    "FixtureConfigError",
]
