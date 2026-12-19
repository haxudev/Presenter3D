"""Tests for articulatory discrimination, lip-seal exclusivity, G2P splitting, and transcript safety."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from presenter3d import drive
from presenter3d.schema import WordToken
from presenter3d.speech.acoustic import INTERNAL_SR, extract_acoustic_frames
from presenter3d.speech.g2p import english_word_to_slots, token_to_articulatory_slots
from presenter3d.speech.sherpa_backend import align_optional_transcript
from presenter3d.speech.visemes import enforce_mouth_closure


def _synth_formant_vowel(f1: float, f2: float, f3: float, dur_s: float = 0.35, sr: int = INTERNAL_SR, f0: float = 150.0) -> np.ndarray:
    """Synthesize a clean glottal-pulse-train vowel shaped through 3 formant resonators."""
    n = int(round(sr * dur_s))
    # Glottal impulse train with spectral roll-off
    src = np.zeros(n, dtype=np.float64)
    period = max(1, int(round(sr / f0)))
    src[::period] = 1.0
    # Cascade 2nd-order bandpass resonators at F1, F2, F3
    y = np.zeros(n, dtype=np.float64)
    for freq, bw, gain in ((f1, 70.0, 1.0), (f2, 100.0, 0.7), (f3, 140.0, 0.35)):
        lo = max(50.0, freq - bw)
        hi = min(sr * 0.48, freq + bw)
        sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        y += gain * sosfilt(sos, src)
    peak = np.max(np.abs(y)) + 1e-9
    return (0.65 * y / peak).astype(np.float32)


def _synth_band_noise(lo_hz: float, hi_hz: float, dur_s: float = 0.25, gain: float = 0.25, sr: int = INTERNAL_SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * dur_s))
    noise = rng.standard_normal(n)
    sos = butter(4, [lo_hz, min(sr * 0.48, hi_hz)], btype="bandpass", fs=sr, output="sos")
    y = sosfilt(sos, noise)
    y = gain * y / (np.max(np.abs(y)) + 1e-9)
    return y.astype(np.float32)


def test_acoustic_distinguishes_open_spread_pucker_and_bilabial_murmur():
    """Verify the acoustic engine classifies physically distinct vowels & bilabial murmur, not loudness."""
    sil = np.zeros(int(INTERNAL_SR * 0.2), dtype=np.float32)
    v_open = _synth_formant_vowel(780.0, 1250.0, 2600.0, dur_s=0.35)      # /a/
    v_spread = _synth_formant_vowel(300.0, 2350.0, 3100.0, dur_s=0.35)    # /i/
    v_pucker = _synth_formant_vowel(320.0, 820.0, 2400.0, dur_s=0.35)     # /u/
    # Bilabial nasal /m/: strong low-frequency murmur (<300Hz) with suppressed mid/high
    t_m = np.linspace(0, 0.30, int(INTERNAL_SR * 0.30), endpoint=False)
    v_murmur = (0.35 * np.sin(2 * np.pi * 160 * t_m) + 0.18 * np.sin(2 * np.pi * 320 * t_m)).astype(np.float32)
    # Labiodental /f/: diffuse broadband noise 2000-6000Hz at lower level
    v_labio = _synth_band_noise(2000.0, 5800.0, dur_s=0.28, gain=0.14, seed=42)

    clip = np.concatenate([sil, v_open, sil, v_spread, sil, v_pucker, sil, v_murmur, sil, v_labio, sil])
    perf = drive((clip, INTERNAL_SR), seed=0, speech_backend="acoustic")

    # Inspect centers of each synthetic phoneme island
    f_open = perf.evaluate_time(0.2 + 0.18)
    f_spread = perf.evaluate_time(0.2 + 0.35 + 0.2 + 0.18)
    f_pucker = perf.evaluate_time(0.2 + 0.35 + 0.2 + 0.35 + 0.2 + 0.18)
    f_murmur = perf.evaluate_time(0.2 + 0.35 + 0.2 + 0.35 + 0.2 + 0.35 + 0.2 + 0.15)
    f_labio = perf.evaluate_time(0.2 + 0.35 + 0.2 + 0.35 + 0.2 + 0.35 + 0.2 + 0.30 + 0.2 + 0.14)

    # Open /a/ has strongest jawOpen
    assert f_open.morphs["jawOpen"] > f_pucker.morphs["jawOpen"] + 0.20
    # Spread /i/ has strongest mouthStretch
    assert f_spread.morphs["mouthStretch"] > f_pucker.morphs["mouthStretch"] + 0.35
    # Pucker /u/ has strongest mouthPucker / mouthFunnel
    assert (f_pucker.morphs["mouthPucker"] + f_pucker.morphs["mouthFunnel"]) > (
        f_spread.morphs["mouthPucker"] + f_spread.morphs["mouthFunnel"] + 0.40
    )
    # Bilabial murmur /m/ seals mouthClose and retracts jawOpen/funnel/pucker
    assert f_murmur.morphs["mouthClose"] > 0.70
    assert f_murmur.morphs["jawOpen"] < 0.05
    # Labiodental /f/ activates mouthLowerIn (or distinct unvoiced shape)
    assert f_labio.morphs["mouthLowerIn"] > 0.25 or f_labio.viseme == "labiodental"


def test_mouth_closure_invariant_pulls_back_openers_and_softens_smile():
    raw = {
        "mouthClose": 0.92,
        "jawOpen": 0.65,
        "mouthFunnel": 0.50,
        "mouthPucker": 0.45,
        "mouthSmile": 0.80,
    }
    fixed = enforce_mouth_closure(raw)
    assert fixed["mouthClose"] == 0.92
    assert fixed["jawOpen"] <= 0.02
    assert fixed["mouthFunnel"] <= 0.02
    assert fixed["mouthPucker"] <= 0.02
    assert fixed["mouthSmile"] < 0.45


def test_g2p_splits_mandarin_and_english_acronyms_into_subsyllabic_slots():
    # Mandarin "白" (b-ai) -> bilabial + open + spread
    bai_slots = token_to_articulatory_slots("白")
    vis_bai = [s.viseme for s in bai_slots]
    assert len(bai_slots) >= 2
    assert vis_bai[0] == "bilabial"

    # Mandarin "放" (f-ang) -> labiodental + open
    fang_slots = token_to_articulatory_slots("放")
    assert fang_slots[0].viseme == "labiodental"

    # English acronym "AI" -> multi-slot diphthong sequence (not single word blob)
    ai_slots = english_word_to_slots("AI")
    assert len(ai_slots) >= 3
    assert "open" in {s.viseme for s in ai_slots}
    assert "spread" in {s.viseme for s in ai_slots}

    # English "API" includes bilabial /p/
    api_slots = english_word_to_slots("API")
    assert "bilabial" in {s.viseme for s in api_slots}


def test_optional_transcript_alignment_never_forces_skipped_words():
    asr_words = [
        WordToken(0, "我", 1000, 3000, 0.85, "asr"),
        WordToken(1, "们", 3000, 5000, 0.85, "asr"),
        WordToken(2, "复", 6000, 8000, 0.85, "asr"),
        WordToken(3, "盘", 8000, 10000, 0.85, "asr"),
    ]
    # Transcript has extra unspoken words "今天用AI来" in the middle
    updated, reviews = align_optional_transcript(asr_words, "我们今天用AI来复盘", total_samples=12000)
    # Must NOT force extra words into timeline; token count stays equal to actual spoken audio
    assert len(updated) == len(asr_words)
    assert [w.text for w in updated] == ["我", "们", "复", "盘"]
    # Must emit a review span documenting the unspoken transcript discrepancy
    assert any("unspoken_not_forced" in r.reason for r in reviews)
