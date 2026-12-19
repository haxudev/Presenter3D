"""Speech pronunciation, acoustic articulatory analysis, and optional local ASR backends."""

from .pipeline import analyze_speech
from .visemes import VISEME_CLASSES, VISEME_TARGETS, enforce_mouth_closure, segments_to_lip_tracks

__all__ = [
    "VISEME_CLASSES",
    "VISEME_TARGETS",
    "analyze_speech",
    "enforce_mouth_closure",
    "segments_to_lip_tracks",
]
