"""Articulatory viseme taxonomy, morph mapping, coarticulation smoothing, and lip-seal physics."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..math3d import clamp, smoothstep
from ..schema import ArticulatorySegment, SPEECH_LIP_CHANNELS, ScalarTrack

VISEME_CLASSES = (
    "silence",
    "bilabial",     # /b, p, m/ — complete upper/lower lip seal
    "labiodental",  # /f, v/    — lower lip tucked under upper teeth
    "open",         # /a, ai, an, ang/ — wide jaw opening
    "mid_open",     # /ə, ɛ, e, en, er/ — mid-open neutral vowel
    "spread",       # /i, ei, s, z, c, x, j, q/ — horizontal lip stretch
    "round",        # /o, ao, ou, sh, zh, ch, r/ — rounded funnel
    "pucker",       # /u, ü, w, uo, ui/ — protruded tight pucker
    "alveolar",     # /d, t, n, l, g, k, h/ — light neutral opening
)

# Target weights on Performer's Face mesh morph channels
VISEME_TARGETS: dict[str, dict[str, float]] = {
    "silence": {
        "jawOpen": 0.0,
        "mouthClose": 0.68,
        "mouthFunnel": 0.0,
        "mouthPucker": 0.0,
        "mouthStretch": 0.0,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.0,
    },
    "bilabial": {
        "jawOpen": 0.0,
        "mouthClose": 0.96,
        "mouthFunnel": 0.0,
        "mouthPucker": 0.0,
        "mouthStretch": 0.04,
        "mouthLowerIn": 0.08,
        "mouthUpperUp": 0.0,
    },
    "labiodental": {
        "jawOpen": 0.10,
        "mouthClose": 0.0,
        "mouthFunnel": 0.0,
        "mouthPucker": 0.0,
        "mouthStretch": 0.16,
        "mouthLowerIn": 0.80,
        "mouthUpperUp": 0.24,
    },
    "open": {
        "jawOpen": 0.80,
        "mouthClose": 0.0,
        "mouthFunnel": 0.10,
        "mouthPucker": 0.0,
        "mouthStretch": 0.12,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.18,
    },
    "mid_open": {
        "jawOpen": 0.46,
        "mouthClose": 0.0,
        "mouthFunnel": 0.08,
        "mouthPucker": 0.0,
        "mouthStretch": 0.22,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.10,
    },
    "spread": {
        "jawOpen": 0.22,
        "mouthClose": 0.0,
        "mouthFunnel": 0.0,
        "mouthPucker": 0.0,
        "mouthStretch": 0.78,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.20,
    },
    "round": {
        "jawOpen": 0.34,
        "mouthClose": 0.0,
        "mouthFunnel": 0.56,
        "mouthPucker": 0.22,
        "mouthStretch": 0.0,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.05,
    },
    "pucker": {
        "jawOpen": 0.12,
        "mouthClose": 0.0,
        "mouthFunnel": 0.34,
        "mouthPucker": 0.58,
        "mouthStretch": 0.0,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.0,
    },
    "alveolar": {
        "jawOpen": 0.28,
        "mouthClose": 0.0,
        "mouthFunnel": 0.04,
        "mouthPucker": 0.0,
        "mouthStretch": 0.18,
        "mouthLowerIn": 0.0,
        "mouthUpperUp": 0.14,
    },
}


def viseme_morph_weights(viseme: str, amplitude: float = 1.0) -> dict[str, float]:
    """Compute raw Performer mouth morph targets for an articulatory class and amplitude."""
    base = VISEME_TARGETS.get(viseme, VISEME_TARGETS["mid_open"])
    amp = clamp(amplitude, 0.35, 1.15)
    out: dict[str, float] = {}
    for ch in SPEECH_LIP_CHANNELS:
        val = base.get(ch, 0.0)
        if viseme == "silence":
            out[ch] = val
        elif viseme == "bilabial":
            # Bilabial closure must seal completely regardless of low vocal energy during occlusion
            out[ch] = val
        else:
            out[ch] = clamp(val * amp, 0.0, 1.0)
    return enforce_mouth_closure(out)


def enforce_mouth_closure(morphs: Mapping[str, float]) -> dict[str, float]:
    """Enforce Performer lip-seal invariant: pull back jawOpen/funnel/pucker when mouthClose engages.

    Also attenuates manual ``mouthSmile`` during strong bilabial closure so manual expressions
    never break speech lip sealing.
    """
    out = {k: clamp(float(v), 0.0, 1.0) for k, v in morphs.items()}
    close_val = out.get("mouthClose", 0.0)
    if close_val > 0.22:
        seal = smoothstep(0.22, 0.72, close_val)
        retract = 1.0 - seal
        for ch in ("jawOpen", "mouthFunnel", "mouthPucker", "mouthUpperUp"):
            if ch in out:
                out[ch] = out[ch] * retract
        if close_val >= 0.70:
            for ch in ("jawOpen", "mouthFunnel", "mouthPucker"):
                if ch in out:
                    out[ch] = min(out[ch], 0.02)
        if "mouthSmile" in out:
            # Preserve warm closed-lip smile flavor without pulling lips open
            out["mouthSmile"] = out["mouthSmile"] * (1.0 - 0.55 * seal)
    return out


def segments_to_lip_tracks(
    segments: list[ArticulatorySegment],
    sample_rate: int,
    total_samples: int,
    *,
    hop_ms: float = 10.0,
) -> dict[str, ScalarTrack]:
    """Convert sample-clocked articulatory segments into smooth, coarticulated lip morph tracks.

    Applies:
      - Anticipatory lip rounding before ``round``/``pucker`` segments (~25 ms)
      - Early bilabial pre-closure (~20 ms) and a bounded hold at vowel onsets
      - Asymmetric attack/release smoothing (crisp closure & plosive release, smooth vowel blending)
      - Strict ``enforce_mouth_closure`` at every sample grid point
      - Exact zero-padded leading/trailing silence preservation
    """
    hop_samples = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    n_grid = max(2, int(np.ceil(total_samples / hop_samples)) + 1)
    grid_samples = np.minimum(np.arange(n_grid, dtype=np.int64) * hop_samples, total_samples)
    if grid_samples[-1] != total_samples:
        grid_samples = np.append(grid_samples, total_samples)
        n_grid = len(grid_samples)

    raw = {ch: np.zeros(n_grid, dtype=np.float64) for ch in SPEECH_LIP_CHANNELS}
    raw["mouthClose"][:] = VISEME_TARGETS["silence"]["mouthClose"]

    # Leave one attack time constant for the close filter in addition to a 24 fps frame.
    close_attack_s = 0.014
    hold_steps = int(np.ceil((1 / 24 + close_attack_s) * sample_rate / hop_samples))
    protected = np.zeros(n_grid, dtype=bool)

    # Fill raw target grid from articulatory segments
    for index, seg in enumerate(segments):
        if seg.end_sample <= seg.start_sample:
            continue
        amp = 0.55 + 0.55 * clamp(seg.energy, 0.0, 1.0)
        w = viseme_morph_weights(seg.viseme, amplitude=amp)
        i0 = int(np.searchsorted(grid_samples, seg.start_sample, side="left"))
        i1 = int(np.searchsorted(grid_samples, seg.end_sample, side="right"))
        i0 = max(0, min(n_grid - 1, i0))
        i1 = max(i0 + 1, min(n_grid, i1))
        for ch in SPEECH_LIP_CHANNELS:
            raw[ch][i0:i1] = w[ch]

        # Anticipate closure and reserve the start of an adjacent vowel if needed.
        if seg.viseme == "bilabial":
            pre_steps = max(1, int(round(20.0 / hop_ms)))
            if index + 1 < len(segments):
                following = segments[index + 1]
                if following.start_sample == seg.end_sample and following.viseme in (
                    "open", "mid_open", "spread", "round", "pucker"
                ):
                    # Keep at least the second half of a short vowel available for release.
                    midpoint = (following.start_sample + following.end_sample) // 2
                    stop = int(np.searchsorted(grid_samples, midpoint))
                    protected[i0:min(i0 + hold_steps, stop)] = True
            for k in range(1, pre_steps + 1):
                idx = i0 - k
                if idx >= 0:
                    frac = 1.0 - (k / float(pre_steps + 1))
                    raw["mouthClose"][idx] = max(raw["mouthClose"][idx], 0.55 * frac)
                    raw["jawOpen"][idx] *= 1.0 - 0.65 * frac

        # Anticipatory coarticulation for rounded/puckered vowels (~25ms lookahead)
        elif seg.viseme in ("round", "pucker"):
            lookahead = max(1, int(round(25.0 / hop_ms)))
            for k in range(1, lookahead + 1):
                idx = i0 - k
                if idx >= 0 and raw["mouthClose"][idx] < 0.45:
                    frac = 0.45 * (1.0 - k / float(lookahead + 1))
                    raw["mouthFunnel"][idx] = max(raw["mouthFunnel"][idx], w["mouthFunnel"] * frac)
                    raw["mouthPucker"][idx] = max(raw["mouthPucker"][idx], w["mouthPucker"] * frac)

    # Apply after all segment writes and vowel lookahead, before smoothing the release.
    for ch in ("mouthClose", "jawOpen", "mouthFunnel", "mouthPucker", "mouthUpperUp"):
        raw[ch][protected] = VISEME_TARGETS["bilabial"][ch]

    # Asymmetric attack/release coarticulation filter
    dt = hop_ms / 1000.0
    smoothed = {ch: np.zeros(n_grid, dtype=np.float64) for ch in SPEECH_LIP_CHANNELS}
    for ch in SPEECH_LIP_CHANNELS:
        tau_attack = close_attack_s if ch == "mouthClose" else 0.024
        tau_release = 0.020 if ch == "mouthClose" else 0.048
        a_att = 1.0 - float(np.exp(-dt / tau_attack))
        a_rel = 1.0 - float(np.exp(-dt / tau_release))
        cur = float(raw[ch][0])
        smoothed[ch][0] = cur
        for i in range(1, n_grid):
            tgt = float(raw[ch][i])
            alpha = a_att if tgt >= cur else a_rel
            cur = cur + alpha * (tgt - cur)
            smoothed[ch][i] = cur

    # Enforce strict lip-seal invariant at every grid sample
    for i in range(n_grid):
        frame = {ch: float(smoothed[ch][i]) for ch in SPEECH_LIP_CHANNELS}
        fixed = enforce_mouth_closure(frame)
        for ch in SPEECH_LIP_CHANNELS:
            smoothed[ch][i] = fixed[ch]

    # Compress near-collinear interior keyframes while preserving exact endpoints and peaks
    tracks: dict[str, ScalarTrack] = {}
    for ch in SPEECH_LIP_CHANNELS:
        vals = smoothed[ch]
        kfs: list[tuple[int, float]] = [(int(grid_samples[0]), float(vals[0]))]
        for i in range(1, n_grid - 1):
            v_prev = kfs[-1][1]
            v_cur = float(vals[i])
            v_next = float(vals[i + 1])
            s_prev = kfs[-1][0]
            s_cur = int(grid_samples[i])
            s_next = int(grid_samples[i + 1])
            # Linear interpolation error check
            if s_next > s_prev:
                interp = v_prev + (v_next - v_prev) * ((s_cur - s_prev) / (s_next - s_prev))
            else:
                interp = v_prev
            if abs(v_cur - interp) > 0.004 or abs(v_cur - v_prev) > 0.06:
                kfs.append((s_cur, v_cur))
        last_s = int(grid_samples[-1])
        if kfs[-1][0] != last_s:
            kfs.append((last_s, float(vals[-1])))
        else:
            kfs[-1] = (last_s, float(vals[-1]))
        tracks[ch] = ScalarTrack(
            keyframes=[(s, round(v, 5)) for s, v in kfs],
            interpolation="linear",
            unit="weight",
        )
    return tracks
