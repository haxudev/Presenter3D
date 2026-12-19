"""Interpretable pure-CPU acoustic articulatory analyzer (LPC formants, stops, fricatives, prosody).

Works identically offline (full utterance) and incrementally (10 ms streaming frames),
requiring only NumPy and SciPy — no cloud services, no GPU, and no transcript.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..math3d import clamp
from ..schema import ArticulatorySegment, ProsodyBeat, ReviewSpan

INTERNAL_SR = 16000
FRAME_MS = 25.0
HOP_MS = 10.0


@dataclass(frozen=True)
class AcousticFrame:
    frame_index: int
    start_sample_16k: int
    end_sample_16k: int
    rms: float
    rms_db: float
    zcr: float
    voicing: float
    f0_hz: float
    f1_hz: float
    f2_hz: float
    f3_hz: float
    centroid_hz: float
    flatness: float
    murmur_ratio: float
    low_ratio: float
    mid_ratio: float
    high_ratio: float
    sibilant_ratio: float
    is_speech: bool
    viseme: str
    confidence: float


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Compute LPC polynomial ``a`` (length ``order + 1``, ``a[0] = 1``) via Levinson-Durbin."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 1e-12:
        return a
    for k in range(1, order + 1):
        acc = float(r[k])
        for j in range(1, k):
            acc += a[j] * float(r[k - j])
        kappa = -acc / e
        kappa = max(-0.99, min(0.99, kappa))
        a_prev = a.copy()
        a[k] = kappa
        for j in range(1, k):
            a[j] = a_prev[j] + kappa * a_prev[k - j]
        e *= 1.0 - kappa * kappa
        if e <= 1e-12:
            break
    return a


def estimate_formants_lpc(frame: np.ndarray, sr: int = INTERNAL_SR, order: int = 10) -> tuple[float, float, float]:
    """Estimate (F1, F2, F3) in Hz via 8 kHz anti-aliased decimation + order-10 LPC root finding."""
    if frame.size < 32:
        return (500.0, 1500.0, 2500.0)
    x = frame.astype(np.float64)
    eff_sr = sr
    # Decimate 16 kHz -> 8 kHz with a lightweight low-pass FIR so all LPC poles focus on F1-F3 (<3.8 kHz)
    if sr >= 14000 and x.size >= 64:
        lpf = np.array([0.025, 0.085, 0.215, 0.350, 0.215, 0.085, 0.025], dtype=np.float64)
        x = np.convolve(x, lpf, mode="same")[::2]
        eff_sr = sr // 2
    if x.size < order + 8:
        return (500.0, 1500.0, 2500.0)

    # Gentle pre-emphasis (0.82) preserves low F1 (~300 Hz for /u, i/) while resolving F2/F3
    emph = np.empty_like(x)
    emph[0] = x[0]
    emph[1:] = x[1:] - 0.82 * x[:-1]
    win = emph * np.hamming(emph.size)
    energy = float(np.dot(win, win))
    if energy < 1e-9:
        return (500.0, 1500.0, 2500.0)

    # Autocorrelation lags 0..order
    r = np.empty(order + 1, dtype=np.float64)
    for lag in range(order + 1):
        r[lag] = float(np.dot(win[: win.size - lag], win[lag:]))
    r[0] *= 1.0001  # slight diagonal loading for numerical stability

    a = _levinson_durbin(r, order)
    if not np.all(np.isfinite(a)):
        return (500.0, 1500.0, 2500.0)
    try:
        roots = np.roots(a)
    except np.linalg.LinAlgError:
        return (500.0, 1500.0, 2500.0)

    # Keep upper half-plane complex poles inside unit circle with reasonable bandwidth
    formants: list[float] = []
    for root in roots:
        if np.imag(root) <= 0.01:
            continue
        mag = float(abs(root))
        if mag < 0.45 or mag >= 1.0:
            continue
        ang = float(np.arctan2(np.imag(root), np.real(root)))
        freq = ang * (eff_sr / (2.0 * math.pi))
        bw = -0.5 * (eff_sr / math.pi) * math.log(max(mag, 1e-6))
        if 180.0 <= freq <= min(3800.0, eff_sr * 0.47) and bw < 580.0:
            formants.append(freq)
    formants.sort()
    f1 = formants[0] if len(formants) >= 1 else 500.0
    f2 = formants[1] if len(formants) >= 2 else max(f1 + 500.0, 1450.0)
    f3 = formants[2] if len(formants) >= 3 else max(f2 + 700.0, 2500.0)
    return (f1, f2, f3)


def estimate_voicing_and_f0(frame: np.ndarray, sr: int = INTERNAL_SR) -> tuple[float, float]:
    """Estimate voicing strength [0, 1] and fundamental frequency F0 (Hz) via autocorrelation."""
    x = frame.astype(np.float64) - float(np.mean(frame))
    r0 = float(np.dot(x, x))
    if r0 < 1e-9:
        return (0.0, 0.0)
    min_lag = max(1, int(sr / 420.0))  # 420 Hz max F0
    max_lag = min(x.size - 2, int(sr / 75.0))  # 75 Hz min F0
    if max_lag <= min_lag:
        return (0.0, 0.0)
    best_corr = 0.0
    best_lag = min_lag
    # Vectorized autocorrelation via FFT for speed
    n_fft = 1 << int(math.ceil(math.log2(x.size * 2)))
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    seg = ac[min_lag : max_lag + 1] / (r0 + 1e-12)
    idx = int(np.argmax(seg))
    best_corr = float(seg[idx])
    best_lag = min_lag + idx
    voicing = clamp(best_corr, 0.0, 1.0)
    f0 = (sr / float(best_lag)) if voicing > 0.30 else 0.0
    return (voicing, f0)


def _classify_frame_articulatory(
    *,
    rms: float,
    rms_db: float,
    noise_floor_db: float,
    peak_db: float,
    zcr: float,
    voicing: float,
    f1: float,
    f2: float,
    centroid: float,
    flatness: float,
    murmur_ratio: float,
    low_ratio: float,
    mid_ratio: float,
    high_ratio: float,
    sibilant_ratio: float,
    is_speech: bool,
) -> tuple[str, float]:
    """Score articulatory viseme classes from physical acoustic features."""
    if not is_speech:
        return ("silence", 0.96)

    rel_energy = clamp((rms_db - noise_floor_db) / max(12.0, peak_db - noise_floor_db), 0.0, 1.0)

    # Unvoiced or strongly fricated speech frames
    if voicing < 0.36 and (zcr > 0.14 or (high_ratio + sibilant_ratio) > 0.32):
        # Sharp alveolar sibilants /s, z, c, x/
        sib_score = 0.0
        if centroid > 3900.0 or sibilant_ratio > 0.34:
            sib_score = clamp(0.45 + 0.55 * sibilant_ratio + (centroid - 3800.0) / 5000.0, 0.0, 1.0)

        # Postalveolar rounded fricatives /sh, zh, ch/ (stronger, narrower band in 2.2-3.9 kHz)
        post_score = 0.0
        if 2100.0 <= centroid <= 3950.0 and high_ratio > 0.35 and flatness < 0.23 and rel_energy >= 0.42:
            post_score = clamp(0.45 + 0.50 * high_ratio + 0.20 * rel_energy - 0.90 * flatness, 0.0, 1.0)

        # Diffuse labiodental fricatives /f, v/ (broadband flat spectrum across 1.5-7 kHz, weaker energy)
        labio_score = 0.0
        if flatness > 0.19 and (high_ratio + sibilant_ratio) > 0.22 and sibilant_ratio < 0.46:
            labio_score = clamp(
                0.42 + 1.10 * flatness + 0.25 * (1.0 - rel_energy) + 0.15 * high_ratio,
                0.0,
                1.0,
            )

        # Low-centroid stop burst / weak occlusion
        stop_score = 0.0
        if centroid < 2100.0 and rel_energy < 0.38:
            stop_score = clamp(0.55 + (2100.0 - centroid) / 3000.0 - 0.5 * rel_energy, 0.0, 1.0)

        cands = [
            ("spread", sib_score),
            ("round", post_score),
            ("labiodental", labio_score),
            ("bilabial", stop_score),
            ("alveolar", 0.30),
        ]
        cands.sort(key=lambda kv: kv[1], reverse=True)
        top_v, top_s = cands[0]
        margin = top_s - cands[1][1]
        conf = clamp(0.48 + 0.45 * top_s + 0.25 * margin, 0.35, 0.92)
        return (top_v, conf)

    # Bilabial nasal murmur /m/ (strong low murmur <400Hz, suppressed mid/high antiformant)
    if (
        voicing >= 0.45
        and murmur_ratio > 0.68
        and mid_ratio < 0.14
        and (high_ratio + sibilant_ratio) < 0.06
        and f1 < 390.0
        and centroid < 760.0
    ):
        conf = clamp(0.60 + 0.6 * (murmur_ratio - 0.65), 0.58, 0.92)
        return ("bilabial", conf)

    # Voiced vowel triangle projection using F1 (jaw openness) & F2 (front-spread vs back-round)
    scores: dict[str, float] = {}

    # Open (/a/): high F1 (>= 600 Hz), mid F2 (~1000-1700 Hz)
    f1_open = clamp((f1 - 520.0) / 320.0, 0.0, 1.0)
    f2_mid = 1.0 - clamp(abs(f2 - 1350.0) / 900.0, 0.0, 1.0)
    scores["open"] = 0.72 * f1_open + 0.28 * f2_mid + 0.12 * rel_energy

    # Pucker (/u, ü, w/): low F1 (<= 460 Hz), low F2 (<= 1120 Hz)
    f1_close = clamp((500.0 - f1) / 220.0, 0.0, 1.0)
    f2_back = clamp((1220.0 - f2) / 480.0, 0.0, 1.0)
    scores["pucker"] = 0.52 * f1_close + 0.58 * f2_back + 0.15 * low_ratio - 0.30 * high_ratio

    # Round (/o, ao, ou/): mid F1 (420-660 Hz), low-mid F2 (800-1300 Hz)
    f1_round = 1.0 - clamp(abs(f1 - 520.0) / 220.0, 0.0, 1.0)
    f2_round = clamp((1320.0 - f2) / 450.0, 0.0, 1.0)
    scores["round"] = 0.48 * f1_round + 0.54 * f2_round

    # Spread (/i, e, ei/): low-mid F1 (<= 560 Hz), high F2 (>= 1650 Hz), wide F2-F1 gap
    f1_spread = clamp((580.0 - f1) / 260.0, 0.0, 1.0)
    f2_front = clamp((f2 - 1580.0) / 680.0, 0.0, 1.0)
    gap_front = clamp(((f2 - f1) - 1050.0) / 700.0, 0.0, 1.0)
    scores["spread"] = 0.32 * f1_spread + 0.46 * f2_front + 0.30 * gap_front

    # Mid-open (/ə, ɛ, ʌ/): center of vowel triangle
    f1_mid = 1.0 - clamp(abs(f1 - 500.0) / 260.0, 0.0, 1.0)
    f2_center = 1.0 - clamp(abs(f2 - 1500.0) / 550.0, 0.0, 1.0)
    scores["mid_open"] = 0.46 * f1_mid + 0.36 * f2_center

    # Light alveolar transition for low-energy voiced consonants (/n, l, d/)
    scores["alveolar"] = 0.48 * (1.0 - rel_energy) * (0.5 + 0.5 * f1_close)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_v, top_s = ranked[0]
    margin = top_s - ranked[1][1]
    conf = clamp(0.42 + 0.38 * top_s + 0.45 * margin + 0.12 * voicing, 0.30, 0.95)
    return (top_v, conf)


def extract_acoustic_frames(samples_16k: np.ndarray, sr: int = INTERNAL_SR) -> list[AcousticFrame]:
    """Run deterministic 10 ms hop acoustic articulatory feature extraction over 16 kHz mono audio."""
    n = int(samples_16k.shape[0])
    win_len = int(round(sr * FRAME_MS / 1000.0))
    hop_len = int(round(sr * HOP_MS / 1000.0))
    if n == 0:
        return []

    n_frames = max(1, int(math.ceil(max(1, n - win_len) / hop_len)) + 1)
    n_fft = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hann = np.hanning(win_len)

    mask_murmur = (freqs >= 70.0) & (freqs < 400.0)
    mask_low = (freqs >= 250.0) & (freqs < 900.0)
    mask_mid = (freqs >= 900.0) & (freqs < 2400.0)
    mask_high = (freqs >= 2400.0) & (freqs < 4500.0)
    mask_sib = (freqs >= 4500.0) & (freqs <= 7900.0)

    raw_feats: list[dict[str, float]] = []
    rms_dbs = np.empty(n_frames, dtype=np.float64)
    f1_arr = np.empty(n_frames, dtype=np.float64)
    f2_arr = np.empty(n_frames, dtype=np.float64)
    f3_arr = np.empty(n_frames, dtype=np.float64)

    for i in range(n_frames):
        s0 = i * hop_len
        s1 = s0 + win_len
        if s1 <= n:
            seg = samples_16k[s0:s1]
        else:
            seg = np.zeros(win_len, dtype=np.float32)
            avail = max(0, n - s0)
            if avail > 0:
                seg[:avail] = samples_16k[s0 : s0 + avail]

        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))
        rms_dbs[i] = rms_db

        # Zero-crossing rate
        zcr = float(np.mean(seg[:-1] * seg[1:] < 0.0)) if seg.size > 1 else 0.0
        voicing, f0 = estimate_voicing_and_f0(seg, sr)

        # Spectrum & band ratios
        spec = np.abs(np.fft.rfft(seg * hann, n=n_fft)) ** 2
        total_p = float(np.sum(spec)) + 1e-12
        murmur_r = float(np.sum(spec[mask_murmur])) / total_p
        low_r = float(np.sum(spec[mask_low])) / total_p
        mid_r = float(np.sum(spec[mask_mid])) / total_p
        high_r = float(np.sum(spec[mask_high])) / total_p
        sib_r = float(np.sum(spec[mask_sib])) / total_p

        centroid = float(np.sum(freqs * spec) / total_p)
        # Spectral flatness over frication band 1500-7000 Hz (separates diffuse /f, v/ from narrowband /sh, s/)
        valid_spec = spec[(freqs >= 1500.0) & (freqs <= 7000.0)] + 1e-12
        flatness = float(math.exp(np.mean(np.log(valid_spec))) / float(np.mean(valid_spec)))

        if rms > 0.004:
            f1, f2, f3 = estimate_formants_lpc(seg, sr)
        else:
            f1, f2, f3 = (500.0, 1500.0, 2500.0)
        f1_arr[i], f2_arr[i], f3_arr[i] = f1, f2, f3

        raw_feats.append({
            "s0": float(s0),
            "s1": float(min(n, s0 + hop_len)),
            "rms": rms,
            "rms_db": rms_db,
            "zcr": zcr,
            "voicing": voicing,
            "f0": f0,
            "centroid": centroid,
            "flatness": flatness,
            "murmur_r": murmur_r,
            "low_r": low_r,
            "mid_r": mid_r,
            "high_r": high_r,
            "sib_r": sib_r,
        })

    # 3-frame median smoothing on LPC formants to remove isolated pole swaps
    if n_frames >= 3:
        f1_s = np.copy(f1_arr)
        f2_s = np.copy(f2_arr)
        f3_s = np.copy(f3_arr)
        for i in range(1, n_frames - 1):
            f1_s[i] = float(np.median(f1_arr[i - 1 : i + 2]))
            f2_s[i] = float(np.median(f2_arr[i - 1 : i + 2]))
            f3_s[i] = float(np.median(f3_arr[i - 1 : i + 2]))
        f1_arr, f2_arr, f3_arr = f1_s, f2_s, f3_s

    # Adaptive noise floor & speech activity with hysteresis
    peak_db = float(np.percentile(rms_dbs, 98)) if n_frames > 0 else -120.0
    noise_floor_db = float(np.percentile(rms_dbs, 12)) if n_frames > 0 else -120.0

    # Absolute silence guard: all-silent / very low noise recordings stay silent
    if peak_db < -48.0:
        is_speech_arr = np.zeros(n_frames, dtype=bool)
    else:
        enter_db = max(-44.0, noise_floor_db + 10.0, peak_db - 28.0)
        exit_db = max(-48.0, noise_floor_db + 6.0, peak_db - 34.0)
        is_speech_arr = np.zeros(n_frames, dtype=bool)
        active = False
        hangover = 0
        for i in range(n_frames):
            db = float(rms_dbs[i])
            if not active:
                if db >= enter_db:
                    active = True
                    hangover = 3
            else:
                if db >= exit_db:
                    hangover = 3
                elif hangover > 0:
                    hangover -= 1
                else:
                    active = False
            is_speech_arr[i] = active

        # Bridge very short (<60ms) intra-word stop gaps as speech so plosive closures stay inside speech
        i = 0
        while i < n_frames:
            if not is_speech_arr[i]:
                j = i
                while j < n_frames and not is_speech_arr[j]:
                    j += 1
                gap_len = j - i
                if i > 0 and j < n_frames and gap_len <= 6:
                    is_speech_arr[i:j] = True
                i = j
            else:
                i += 1

    # Detect bilabial plosive occlusions (brief low-energy dip followed by low-centroid burst)
    plosive_bilabial = np.zeros(n_frames, dtype=bool)
    for i in range(2, n_frames - 2):
        if not is_speech_arr[i]:
            continue
        db_cur = float(rms_dbs[i])
        db_next = float(np.max(rms_dbs[i + 1 : min(n_frames, i + 4)]))
        db_prev = float(np.max(rms_dbs[max(0, i - 3) : i]))
        # Sharp occlusion trough before low-frequency release burst
        if (db_next - db_cur) >= 11.0 and (db_prev - db_cur) >= 6.0:
            burst_idx = min(n_frames - 1, i + 1)
            burst_cent = raw_feats[burst_idx]["centroid"]
            burst_sib = raw_feats[burst_idx]["sib_r"]
            if burst_cent < 2200.0 and burst_sib < 0.18:
                plosive_bilabial[max(0, i - 1) : i + 2] = True

    frames: list[AcousticFrame] = []
    for i in range(n_frames):
        rf = raw_feats[i]
        if plosive_bilabial[i]:
            vis, conf = ("bilabial", 0.78)
        else:
            vis, conf = _classify_frame_articulatory(
                rms=rf["rms"],
                rms_db=rf["rms_db"],
                noise_floor_db=noise_floor_db,
                peak_db=peak_db,
                zcr=rf["zcr"],
                voicing=rf["voicing"],
                f1=float(f1_arr[i]),
                f2=float(f2_arr[i]),
                centroid=rf["centroid"],
                flatness=rf["flatness"],
                murmur_ratio=rf["murmur_r"],
                low_ratio=rf["low_r"],
                mid_ratio=rf["mid_r"],
                high_ratio=rf["high_r"],
                sibilant_ratio=rf["sib_r"],
                is_speech=bool(is_speech_arr[i]),
            )
        frames.append(
            AcousticFrame(
                frame_index=i,
                start_sample_16k=int(rf["s0"]),
                end_sample_16k=int(rf["s1"]),
                rms=rf["rms"],
                rms_db=rf["rms_db"],
                zcr=rf["zcr"],
                voicing=rf["voicing"],
                f0_hz=rf["f0"],
                f1_hz=float(f1_arr[i]),
                f2_hz=float(f2_arr[i]),
                f3_hz=float(f3_arr[i]),
                centroid_hz=rf["centroid"],
                flatness=rf["flatness"],
                murmur_ratio=rf["murmur_r"],
                low_ratio=rf["low_r"],
                mid_ratio=rf["mid_r"],
                high_ratio=rf["high_r"],
                sibilant_ratio=rf["sib_r"],
                is_speech=bool(is_speech_arr[i]),
                viseme=vis,
                confidence=conf,
            )
        )
    return frames


def frames_to_segments_and_prosody(
    frames: list[AcousticFrame],
    *,
    target_sample_rate: int,
    total_target_samples: int,
    sr_16k: int = INTERNAL_SR,
) -> tuple[list[ArticulatorySegment], list[ProsodyBeat], list[ReviewSpan], int, int]:
    """Merge acoustic frames into sample-clocked articulatory segments, prosody beats, and review spans."""
    if not frames or total_target_samples == 0:
        return (
            [ArticulatorySegment(0, total_target_samples, "silence", "SIL", 1.0, 0.0, "acoustic")],
            [],
            [],
            total_target_samples,
            0,
        )

    scale = target_sample_rate / float(sr_16k)
    n = len(frames)

    # Light mode-smoothing over isolated 1-frame spikes (except bilabial closures which are brief!)
    visemes = [f.viseme for f in frames]
    for i in range(1, n - 1):
        if visemes[i] != "bilabial" and visemes[i - 1] == visemes[i + 1] and visemes[i] != visemes[i - 1]:
            visemes[i] = visemes[i - 1]

    peak_rms = max((f.rms for f in frames), default=1e-4)
    peak_rms = max(peak_rms, 1e-4)

    # Leading / trailing silence detection (exact sample clock)
    first_speech = next((i for i, f in enumerate(frames) if f.is_speech), None)
    last_speech = next((i for i in range(n - 1, -1, -1) if frames[i].is_speech), None)
    if first_speech is None or last_speech is None:
        return (
            [ArticulatorySegment(0, total_target_samples, "silence", "SIL", 1.0, 0.0, "acoustic")],
            [],
            [],
            total_target_samples,
            0,
        )
    leading_sil = int(round(frames[first_speech].start_sample_16k * scale))
    trailing_sil = max(0, total_target_samples - int(round(frames[last_speech].end_sample_16k * scale)))

    # Merge contiguous identical visemes
    segments: list[ArticulatorySegment] = []
    run_start = 0
    for i in range(1, n + 1):
        if i == n or visemes[i] != visemes[run_start]:
            s0 = int(round(frames[run_start].start_sample_16k * scale))
            s1 = total_target_samples if i == n else int(round(frames[i - 1].end_sample_16k * scale))
            s0 = max(0, min(total_target_samples, s0))
            s1 = max(s0, min(total_target_samples, s1))
            chunk = frames[run_start:i]
            mean_conf = float(np.mean([f.confidence for f in chunk]))
            mean_e = clamp(float(np.mean([f.rms for f in chunk])) / peak_rms, 0.0, 1.0)
            v = visemes[run_start]
            segments.append(
                ArticulatorySegment(
                    start_sample=s0,
                    end_sample=s1,
                    viseme=v,
                    label=v.upper(),
                    confidence=mean_conf,
                    energy=0.0 if v == "silence" else mean_e,
                    source="acoustic",
                )
            )
            run_start = i

    # Ensure gapless sample coverage [0, total_target_samples]
    if segments and segments[0].start_sample > 0:
        segments.insert(0, ArticulatorySegment(0, segments[0].start_sample, "silence", "SIL", 1.0, 0.0, "acoustic"))
    if segments and segments[-1].end_sample < total_target_samples:
        segments.append(
            ArticulatorySegment(segments[-1].end_sample, total_target_samples, "silence", "SIL", 1.0, 0.0, "acoustic")
        )

    # Extract prosody beats (syllabic energy+F0 prominence peaks & phrase starts after pauses)
    rms_arr = np.array([f.rms for f in frames], dtype=np.float64) / peak_rms
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    env = np.convolve(rms_arr, kernel, mode="same") if n >= 5 else rms_arr

    beats: list[ProsodyBeat] = []
    min_gap_frames = 28  # >= 280 ms between stress beats
    last_beat = -min_gap_frames
    sil_run = 999
    for i in range(n):
        if not frames[i].is_speech:
            sil_run += 1
            continue
        if sil_run >= 14:  # >= 140ms pause -> phrase onset
            s_pos = int(round(frames[i].start_sample_16k * scale))
            beats.append(ProsodyBeat(sample=s_pos, strength=0.75, kind="phrase_start"))
            last_beat = i
            sil_run = 0
            continue
        sil_run = 0
        if 1 <= i < n - 1 and (i - last_beat) >= min_gap_frames:
            if env[i] >= env[i - 1] and env[i] > env[i + 1] and env[i] >= 0.42:
                f0_bonus = 0.15 if frames[i].f0_hz > 140.0 else 0.0
                strength = clamp(float(env[i]) + f0_bonus, 0.35, 1.0)
                s_pos = int(round(frames[i].start_sample_16k * scale))
                beats.append(ProsodyBeat(sample=s_pos, strength=strength, kind="stress"))
                last_beat = i

    # Flag low-confidence speech spans (>= 120ms with confidence < 0.55) for human review
    review_spans: list[ReviewSpan] = []
    low_start: int | None = None
    low_confs: list[float] = []
    for i, f in enumerate(frames):
        is_low = f.is_speech and f.confidence < 0.55
        if is_low:
            if low_start is None:
                low_start = i
                low_confs = [f.confidence]
            else:
                low_confs.append(f.confidence)
        else:
            if low_start is not None and (i - low_start) >= 12:
                review_spans.append(
                    ReviewSpan(
                        start_sample=int(round(frames[low_start].start_sample_16k * scale)),
                        end_sample=int(round(frames[i - 1].end_sample_16k * scale)),
                        reason="low_acoustic_confidence",
                        confidence=float(np.mean(low_confs)),
                    )
                )
            low_start = None
            low_confs = []
    if low_start is not None and (n - low_start) >= 12:
        review_spans.append(
            ReviewSpan(
                start_sample=int(round(frames[low_start].start_sample_16k * scale)),
                end_sample=min(total_target_samples, int(round(frames[-1].end_sample_16k * scale))),
                reason="low_acoustic_confidence",
                confidence=float(np.mean(low_confs)),
            )
        )

    return segments, beats, review_spans, leading_sil, trailing_sil


class StreamingAcousticState:
    """Incremental 10 ms frame acoustic articulatory tracker for real-time PCM streams."""

    def __init__(self, sample_rate: int = INTERNAL_SR) -> None:
        self.sr = int(sample_rate)
        self.win_len = int(round(self.sr * FRAME_MS / 1000.0))
        self.hop_len = int(round(self.sr * HOP_MS / 1000.0))
        self.n_fft = 512
        self.freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.sr)
        self.hann = np.hanning(self.win_len)
        self.mask_murmur = (self.freqs >= 70.0) & (self.freqs < 400.0)
        self.mask_low = (self.freqs >= 250.0) & (self.freqs < 900.0)
        self.mask_mid = (self.freqs >= 900.0) & (self.freqs < 2400.0)
        self.mask_high = (self.freqs >= 2400.0) & (self.freqs < 4500.0)
        self.mask_sib = (self.freqs >= 4500.0) & (self.freqs <= 7900.0)
        self.reset()

    def reset(self) -> None:
        self.noise_floor_db = -60.0
        self.peak_db = -20.0
        self.active = False
        self.hangover = 0
        self.prev_rms_db = -80.0
        self.f1_hist = [500.0, 500.0, 500.0]
        self.f2_hist = [1500.0, 1500.0, 1500.0]
        self.frame_index = 0

    def analyze_window(self, seg: np.ndarray, start_sample_16k: int) -> AcousticFrame:
        if seg.size < self.win_len:
            padded = np.zeros(self.win_len, dtype=np.float32)
            padded[: seg.size] = seg
            seg = padded
        else:
            seg = seg[: self.win_len]

        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))

        # Slowly track noise floor on quiet frames and peak on active frames
        if rms_db < self.noise_floor_db + 6.0:
            self.noise_floor_db = 0.94 * self.noise_floor_db + 0.06 * rms_db
        else:
            self.noise_floor_db = min(self.noise_floor_db + 0.02, -36.0)
        if rms_db > self.peak_db:
            self.peak_db = 0.5 * self.peak_db + 0.5 * rms_db
        else:
            self.peak_db = max(self.peak_db - 0.08, -32.0)

        enter_db = max(-44.0, self.noise_floor_db + 10.0, self.peak_db - 28.0)
        exit_db = max(-48.0, self.noise_floor_db + 6.0, self.peak_db - 34.0)
        if not self.active:
            if rms_db >= enter_db:
                self.active = True
                self.hangover = 4
        else:
            if rms_db >= exit_db:
                self.hangover = 4
            elif self.hangover > 0:
                self.hangover -= 1
            else:
                self.active = False

        zcr = float(np.mean(seg[:-1] * seg[1:] < 0.0)) if seg.size > 1 else 0.0
        voicing, f0 = estimate_voicing_and_f0(seg, self.sr)
        spec = np.abs(np.fft.rfft(seg * self.hann, n=self.n_fft)) ** 2
        total_p = float(np.sum(spec)) + 1e-12
        murmur_r = float(np.sum(spec[self.mask_murmur])) / total_p
        low_r = float(np.sum(spec[self.mask_low])) / total_p
        mid_r = float(np.sum(spec[self.mask_mid])) / total_p
        high_r = float(np.sum(spec[self.mask_high])) / total_p
        sib_r = float(np.sum(spec[self.mask_sib])) / total_p
        centroid = float(np.sum(self.freqs * spec) / total_p)
        valid_spec = spec[(self.freqs >= 1500.0) & (self.freqs <= 7000.0)] + 1e-12
        flatness = float(math.exp(np.mean(np.log(valid_spec))) / float(np.mean(valid_spec)))

        if rms > 0.004:
            f1_raw, f2_raw, f3 = estimate_formants_lpc(seg, self.sr)
        else:
            f1_raw, f2_raw, f3 = (500.0, 1500.0, 2500.0)
        self.f1_hist = self.f1_hist[1:] + [f1_raw]
        self.f2_hist = self.f2_hist[1:] + [f2_raw]
        f1 = float(np.median(self.f1_hist))
        f2 = float(np.median(self.f2_hist))

        # Causal plosive dip check: sudden drop followed by low-freq recovery
        if self.active and (rms_db - self.prev_rms_db) >= 11.0 and centroid < 2200.0 and sib_r < 0.18:
            vis, conf = ("bilabial", 0.74)
        else:
            vis, conf = _classify_frame_articulatory(
                rms=rms,
                rms_db=rms_db,
                noise_floor_db=self.noise_floor_db,
                peak_db=self.peak_db,
                zcr=zcr,
                voicing=voicing,
                f1=f1,
                f2=f2,
                centroid=centroid,
                flatness=flatness,
                murmur_ratio=murmur_r,
                low_ratio=low_r,
                mid_ratio=mid_r,
                high_ratio=high_r,
                sibilant_ratio=sib_r,
                is_speech=self.active,
            )

        self.prev_rms_db = rms_db
        idx = self.frame_index
        self.frame_index += 1
        return AcousticFrame(
            frame_index=idx,
            start_sample_16k=start_sample_16k,
            end_sample_16k=start_sample_16k + self.hop_len,
            rms=rms,
            rms_db=rms_db,
            zcr=zcr,
            voicing=voicing,
            f0_hz=f0,
            f1_hz=f1,
            f2_hz=f2,
            f3_hz=f3,
            centroid_hz=centroid,
            flatness=flatness,
            murmur_ratio=murmur_r,
            low_ratio=low_r,
            mid_ratio=mid_r,
            high_ratio=high_r,
            sibilant_ratio=sib_r,
            is_speech=self.active,
            viseme=vis,
            confidence=conf,
        )
