"""Structured, actionable errors with deterministic CLI exit codes."""

from __future__ import annotations


class PresenterError(Exception):
    """Base error for all Presenter3D SDK and CLI failures."""

    exit_code: int = 1
    code: str = "PRESENTER_ERROR"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AudioDecodeError(PresenterError):
    """Raised when an audio file is missing, corrupt, unsupported, or has no audio track."""

    exit_code = 2
    code = "AUDIO_DECODE_ERROR"


class RigValidationError(PresenterError):
    """Raised when rig.json or avatar.glb is missing required channels, bones, or fails integrity checks."""

    exit_code = 3
    code = "RIG_VALIDATION_ERROR"


class VersionCompatibilityError(PresenterError):
    """Raised when schema_version or avatar_version does not match the expected contract."""

    exit_code = 4
    code = "VERSION_COMPATIBILITY_ERROR"


class CueValidationError(PresenterError):
    """Raised when a manual cue uses an unknown action, out-of-range timing/value, or unmatched word anchor."""

    exit_code = 5
    code = "CUE_VALIDATION_ERROR"


class StreamOverloadError(PresenterError):
    """Raised on invalid streaming PCM input or when strict backpressure overflow is triggered."""

    exit_code = 6
    code = "STREAM_OVERLOAD_ERROR"


class RenderAdapterError(PresenterError):
    """Raised when headless Blender or FFmpeg rendering/encoding fails."""

    exit_code = 7
    code = "RENDER_ADAPTER_ERROR"


class FixtureConfigError(PresenterError):
    """Raised when an isolated optional fixture generator is disabled or missing approved injection."""

    exit_code = 8
    code = "FIXTURE_CONFIG_ERROR"
