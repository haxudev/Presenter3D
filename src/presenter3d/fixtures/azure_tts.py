"""Strictly isolated, OFF-by-default optional Azure TTS test-fixture generator.

SECURITY & COST BOUNDARIES:
  - Never imported by ``presenter3d`` core modules.
  - Disabled by default (``enabled=False``) — calling without explicit opt-in raises ``FixtureConfigError``.
  - Never reads intranet configs, private YAML/config files, or plaintext credential URLs.
  - Never retries failed cloud requests (avoiding duplicate charges).
  - Accepts only non-sensitive generic test sentences and an explicitly injected synthesizer provider.
  - Optional Azure Speech viseme events are converted to sample-clock comparison JSON only;
    core lip-sync tests must consume WAV audio alone without seeing transcripts or viseme events.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from ..errors import FixtureConfigError

# Mapping of Azure Speech viseme IDs (0..21) to Presenter3D articulatory classes for comparison ONLY
AZURE_VISEME_TO_ARTICULATORY: dict[int, str] = {
    0: "silence",
    1: "mid_open",     # æ, ə, ʌ
    2: "open",         # ɑ
    3: "round",        # ɔ
    4: "mid_open",     # ɛ, ʊ
    5: "round",        # ɝ
    6: "spread",       # j, i, ɪ
    7: "pucker",       # w, u
    8: "round",        # o
    9: "open",         # aʊ
    10: "round",       # ɔɪ
    11: "open",        # aɪ
    12: "alveolar",    # h
    13: "round",       # ɹ
    14: "alveolar",    # l
    15: "spread",      # s, z
    16: "round",       # ʃ, tʃ, dʒ, ʒ
    17: "alveolar",    # ð
    18: "labiodental", # f, v
    19: "alveolar",    # d, t, n, θ
    20: "alveolar",    # k, g, ŋ
    21: "bilabial",    # p, b, m
}


@dataclass(frozen=True)
class AzureFixtureConfig:
    """Explicit opt-in configuration for generating synthetic WAV test fixtures."""

    enabled: bool = False
    voice: str = "zh-CN-XiaoxiaoNeural"
    sample_rate: int = 24000
    allow_env_injection: bool = False
    region_env: str = "PRESENTER3D_AZURE_SPEECH_REGION"
    key_env: str = "PRESENTER3D_AZURE_SPEECH_KEY"


@dataclass(frozen=True)
class VisemeEvent:
    offset_ms: float
    viseme_id: int


def viseme_events_to_sample_clock(
    events: Sequence[VisemeEvent | dict[str, Any]],
    sample_rate: int,
) -> list[dict[str, Any]]:
    """Convert Azure Speech viseme offset timestamps (ms) to canonical sample-position references."""
    if sample_rate <= 0:
        raise FixtureConfigError(f"Invalid sample_rate: {sample_rate}")
    out: list[dict[str, Any]] = []
    for ev in events:
        if isinstance(ev, VisemeEvent):
            ms, vid = ev.offset_ms, ev.viseme_id
        else:
            ms = float(ev["offset_ms"])
            vid = int(ev["viseme_id"])
        sample = max(0, int(round((ms / 1000.0) * sample_rate)))
        out.append({
            "sample": sample,
            "offset_ms": round(ms, 3),
            "azure_viseme_id": vid,
            "articulatory_class": AZURE_VISEME_TO_ARTICULATORY.get(vid, "mid_open"),
        })
    return out


def generate_test_fixture(
    text: str,
    output_wav: str | Path,
    *,
    config: AzureFixtureConfig | None = None,
    provider: Callable[[str, Path, AzureFixtureConfig], Sequence[VisemeEvent]] | None = None,
    output_viseme_json: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a synthetic test WAV (and optional comparison viseme JSON) via explicit injection.

    Refuses to run when ``config.enabled`` is False (the default) or when no approved
    provider/injection is configured. Never reads private config files or makes unapproved requests.
    """
    cfg = config or AzureFixtureConfig(enabled=False)
    if not cfg.enabled:
        raise FixtureConfigError(
            "Azure TTS test-fixture generator is disabled by default (config.enabled=False). "
            "Core lip-sync uses local WAV files and does not require Azure TTS."
        )
    if not text or not text.strip():
        raise FixtureConfigError("Test sentence must be non-empty.")

    wav_path = Path(output_wav)
    if provider is None:
        if not cfg.allow_env_injection:
            raise FixtureConfigError(
                "No approved synthesizer provider injected and allow_env_injection=False. "
                "Refusing to access environment or external endpoints."
            )
        region = os.environ.get(cfg.region_env, "").strip()
        key = os.environ.get(cfg.key_env, "").strip()
        if not region or not key:
            raise FixtureConfigError(
                f"Approved environment injection requested, but {cfg.region_env} / {cfg.key_env} are not set. "
                "Not retrying or probing private configs."
            )
        raise FixtureConfigError(
            "azure-cognitiveservices-speech SDK is not installed in the isolated core environment; "
            "inject an approved provider callable if authorized synthetic fixture generation is required."
        )

    # Execute exactly once — never retry billable synthesis
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    events = list(provider(text, wav_path, cfg))
    result: dict[str, Any] = {
        "wav_path": str(wav_path),
        "sample_rate": cfg.sample_rate,
        "voice": cfg.voice,
        "synthetic_fixture": True,
        "viseme_count": len(events),
    }

    if output_viseme_json is not None and events:
        vis_path = Path(output_viseme_json)
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        mapped = viseme_events_to_sample_clock(events, cfg.sample_rate)
        payload = {
            "note": "Synthetic Azure Speech viseme reference for offline comparison ONLY; not human ground truth.",
            "sample_rate": cfg.sample_rate,
            "voice": cfg.voice,
            "events": mapped,
        }
        vis_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result["viseme_reference_path"] = str(vis_path)

    return result
