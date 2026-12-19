"""Optional local CPU bilingual Mandarin+English ASR via sherpa-onnx (Apache-2.0).

Supports ``sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20`` (Apache-2.0)
for both offline coarse token timestamping and optional streaming correction.
Never downloads models automatically during tests or runtime, never requires CUDA,
and gracefully reports unavailability when the optional extra or model directory is absent.
"""

from __future__ import annotations

import difflib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .acoustic import AcousticFrame, INTERNAL_SR
from .g2p import is_cjk_char, token_to_articulatory_slots, tokenize_bilingual_text
from ..math3d import clamp
from ..schema import ArticulatorySegment, ReviewSpan, WordToken

try:
    import sherpa_onnx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional extra
    sherpa_onnx = None


@dataclass(frozen=True)
class SherpaModelBundle:
    model_dir: Path
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path
    model_name: str
    license_name: str = "Apache-2.0"


def resolve_sherpa_model(model_dir: str | Path | None = None) -> SherpaModelBundle | None:
    """Locate a local Apache-2.0 sherpa-onnx bilingual transducer model directory if configured."""
    if sherpa_onnx is None:
        return None
    candidate = model_dir or os.environ.get("PRESENTER3D_ASR_MODEL_DIR")
    if not candidate:
        return None
    p = Path(candidate)
    if not p.exists() or not p.is_dir():
        return None

    def _pick(patterns: tuple[str, ...]) -> Path | None:
        for pat in patterns:
            matches = sorted(p.glob(pat))
            if matches:
                return matches[0]
        return None

    encoder = _pick(("encoder*.int8.onnx", "encoder*.onnx"))
    # Prefer FP32 decoder/joiner when available to avoid INT8 blank-logit repetition loops
    decoder_fp32 = sorted(f for f in p.glob("decoder*.onnx") if not f.name.endswith(".int8.onnx"))
    joiner_fp32 = sorted(f for f in p.glob("joiner*.onnx") if not f.name.endswith(".int8.onnx"))
    decoder = decoder_fp32[0] if decoder_fp32 else _pick(("decoder*.int8.onnx", "decoder*.onnx"))
    joiner = joiner_fp32[0] if joiner_fp32 else _pick(("joiner*.int8.onnx", "joiner*.onnx"))
    tokens = _pick(("tokens.txt",))
    if not (encoder and decoder and joiner and tokens):
        return None
    return SherpaModelBundle(
        model_dir=p,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        tokens=tokens,
        model_name=p.name,
    )


def create_online_recognizer(bundle: SherpaModelBundle, *, num_threads: int = 2) -> Any:
    """Instantiate a CPU-only sherpa-onnx OnlineRecognizer for bilingual zh-en transducer."""
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(bundle.tokens),
        encoder=str(bundle.encoder),
        decoder=str(bundle.decoder),
        joiner=str(bundle.joiner),
        num_threads=num_threads,
        sample_rate=INTERNAL_SR,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )


def _merge_bpe_tokens(
    raw_tokens: list[str],
    timestamps_s: list[float],
    audio_duration_s: float,
) -> list[tuple[str, float, float]]:
    """Merge BPE English subwords into whole words while preserving Chinese character tokens."""
    if not raw_tokens or not timestamps_s:
        return []
    n = min(len(raw_tokens), len(timestamps_s))
    merged: list[tuple[str, float, float]] = []

    i = 0
    while i < n:
        tok = raw_tokens[i]
        t_start = max(0.0, float(timestamps_s[i]))
        # Clean SentencePiece whitespace marker
        clean = tok.replace("\u2581", " ").strip()
        if not clean:
            i += 1
            continue

        if any(is_cjk_char(c) for c in clean):
            # Split multi-CJK token evenly if needed
            chars = [c for c in clean if is_cjk_char(c)]
            t_next = float(timestamps_s[i + 1]) if (i + 1) < n else min(audio_duration_s, t_start + 0.24)
            t_end = max(t_start + 0.06, min(audio_duration_s, t_next))
            dt = (t_end - t_start) / max(1, len(chars))
            for k, c in enumerate(chars):
                merged.append((c, t_start + k * dt, t_start + (k + 1) * dt))
            i += 1
            continue

        # ASCII / English word: merge consecutive non-leading-space subwords
        word_parts = [clean]
        j = i + 1
        while j < n:
            nxt = raw_tokens[j]
            if nxt.startswith("\u2581") or nxt.startswith(" "):
                break
            nxt_clean = nxt.strip()
            if not nxt_clean or any(is_cjk_char(c) for c in nxt_clean):
                break
            if not nxt_clean.isalnum() and nxt_clean != "'":
                break
            word_parts.append(nxt_clean)
            j += 1
        word = "".join(word_parts)
        t_next = float(timestamps_s[j]) if j < n else min(audio_duration_s, float(timestamps_s[j - 1]) + 0.26)
        # Cap unreasonably long gaps between phrases so word doesn't stretch across silence
        t_end = min(audio_duration_s, max(t_start + 0.08, min(t_next, t_start + max(0.28, 0.14 * len(word)))))
        merged.append((word, t_start, t_end))
        i = j

    return merged


def recognize_offline_words(
    samples_16k: np.ndarray,
    bundle: SherpaModelBundle,
    *,
    target_sample_rate: int,
    total_target_samples: int,
) -> tuple[str, list[WordToken]]:
    """Run local CPU sherpa-onnx bilingual recognition and return sample-clocked WordTokens."""
    recognizer = create_online_recognizer(bundle, num_threads=2)
    stream = recognizer.create_stream()

    # Feed in 100ms chunks + 0.6s trailing silence to flush transducer lookahead cleanly
    chunk_size = int(INTERNAL_SR * 0.1)
    n = int(samples_16k.shape[0])
    for offset in range(0, n, chunk_size):
        stream.accept_waveform(INTERNAL_SR, samples_16k[offset : offset + chunk_size].astype(np.float32))
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)

    tail_pad = np.zeros(int(INTERNAL_SR * 0.6), dtype=np.float32)
    stream.accept_waveform(INTERNAL_SR, tail_pad)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)

    res = recognizer.get_result_all(stream) if hasattr(recognizer, "get_result_all") else recognizer.get_result(stream)
    if isinstance(res, str):
        return (res.strip(), [])

    text = str(getattr(res, "text", "")).strip()
    raw_tokens = list(getattr(res, "tokens", []) or [])
    timestamps = list(getattr(res, "timestamps", []) or [])

    audio_dur = n / float(INTERNAL_SR)
    merged = _merge_bpe_tokens(raw_tokens, timestamps, audio_dur)
    words: list[WordToken] = []
    for idx, (w_text, t0, t1) in enumerate(merged):
        s0 = max(0, min(total_target_samples, int(round(t0 * target_sample_rate))))
        s1 = max(s0 + 1, min(total_target_samples, int(round(t1 * target_sample_rate))))
        words.append(
            WordToken(
                index=idx,
                text=w_text,
                start_sample=s0,
                end_sample=s1,
                confidence=0.82,
                source="asr",
            )
        )
    return (text, words)


def align_optional_transcript(
    asr_words: list[WordToken],
    transcript: str,
    total_samples: int,
) -> tuple[list[WordToken], list[ReviewSpan]]:
    """Conservatively reconcile an optional transcript against actual spoken ASR words.

    Never forces omitted/unspoken transcript words into the timeline; flags large
    discrepancies as ``review_spans`` for human inspection.
    """
    ref_tokens = tokenize_bilingual_text(transcript)
    if not ref_tokens or not asr_words:
        return (asr_words, [])

    asr_norm = [w.text.lower() for w in asr_words]
    ref_norm = [t.lower() for t in ref_tokens]
    sm = difflib.SequenceMatcher(None, asr_norm, ref_norm)

    updated = list(asr_words)
    review_spans: list[ReviewSpan] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = updated[i1 + k]
                updated[i1 + k] = WordToken(
                    index=w.index,
                    text=ref_tokens[j1 + k],
                    start_sample=w.start_sample,
                    end_sample=w.end_sample,
                    confidence=min(0.96, w.confidence + 0.12),
                    source="aligned_transcript",
                )
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            # Same token count: likely homophone/accent substitution — adopt transcript spelling
            # but keep ASR timestamp and flag slightly lower confidence if >2 chars differ
            for k in range(i2 - i1):
                w = updated[i1 + k]
                updated[i1 + k] = WordToken(
                    index=w.index,
                    text=ref_tokens[j1 + k],
                    start_sample=w.start_sample,
                    end_sample=w.end_sample,
                    confidence=0.72,
                    source="aligned_transcript",
                )
        elif tag in ("insert", "replace"):
            # Transcript contains extra words NOT spoken in audio — DO NOT force them!
            anchor_s = updated[min(i1, len(updated) - 1)].start_sample if updated else 0
            anchor_e = updated[min(max(i1, i2 - 1), len(updated) - 1)].end_sample if updated else total_samples
            skipped = "".join(ref_tokens[j1:j2])
            review_spans.append(
                ReviewSpan(
                    start_sample=anchor_s,
                    end_sample=max(anchor_s + 1, anchor_e),
                    reason=f"transcript_unspoken_not_forced:{skipped[:32]}",
                    confidence=0.40,
                )
            )

    return (updated, review_spans)


def refine_words_with_acoustics(
    words: list[WordToken],
    acoustic_frames: list[AcousticFrame],
    *,
    target_sample_rate: int,
    total_target_samples: int,
) -> tuple[list[WordToken], list[ArticulatorySegment], list[ReviewSpan]]:
    """Refine coarse ASR word timestamps into sub-syllabic articulatory segments snapped to acoustics."""
    if not words or not acoustic_frames:
        return (words, [], [])

    scale = target_sample_rate / float(INTERNAL_SR)
    n_f = len(acoustic_frames)
    hop_target = max(1, int(round((INTERNAL_SR * 0.010) * scale)))
    peak_rms = max((f.rms for f in acoustic_frames), default=1e-4) or 1e-4

    def _sample_to_frame(s: int) -> int:
        return max(0, min(n_f - 1, int(round(s / hop_target))))

    # Estimate transducer emission lag: streaming Zipformer emits tokens near syllable nucleus/end
    # (~60-140 ms after true acoustic consonant onset).
    first_speech_f = next((i for i, f in enumerate(acoustic_frames) if f.is_speech), 0)
    first_speech_s = int(round(acoustic_frames[first_speech_f].start_sample_16k * scale))
    lag_samples = int(round(0.080 * target_sample_rate))
    if words:
        raw_lag = words[0].start_sample - first_speech_s
        if 0 <= raw_lag <= int(0.16 * target_sample_rate):
            lag_samples = raw_lag

    # Pass 1: find each word's true acoustic start frame BEFORE locking the previous word's end
    # so a trailing vowel never swallows the next word's bilabial stop-closure trough.
    word_slots = [token_to_articulatory_slots(w.text) for w in words]
    start_frames: list[int] = []
    bilabial_troughs: list[int | None] = []
    prev_start_f = 0

    for idx, (w, slots) in enumerate(zip(words, word_slots)):
        est_s0 = max(0, w.start_sample - lag_samples)
        f0 = max(prev_start_f, _sample_to_frame(est_s0))
        trough_s: int | None = None

        if not acoustic_frames[f0].is_speech:
            found = next((k for k in range(f0, min(n_f, f0 + 10)) if acoustic_frames[k].is_speech), None)
            if found is None:
                found = next((k for k in range(f0, max(prev_start_f - 1, f0 - 10), -1) if acoustic_frames[k].is_speech), None)
            if found is not None:
                f0 = found

        if slots and slots[0].viseme == "bilabial":
            # Search [-120ms, +60ms] around est_s0 for the local acoustic occlusion trough before release
            win_lo = max(prev_start_f + (2 if idx > 0 else 0), f0 - 10)
            win_hi = min(n_f - 1, f0 + 6)
            if win_hi >= win_lo:
                trough_f = min(range(win_lo, win_hi + 1), key=lambda k: acoustic_frames[k].rms)
                post_peak = max((acoustic_frames[k].rms for k in range(trough_f, min(n_f, trough_f + 12))), default=0.0)
                if post_peak > acoustic_frames[trough_f].rms * 1.05:
                    f0 = max(prev_start_f + (2 if idx > 0 else 0), trough_f - 2)
                    trough_s = int(round(acoustic_frames[trough_f].start_sample_16k * scale))
        elif slots and slots[0].viseme == "labiodental":
            win_lo = max(prev_start_f + (2 if idx > 0 else 0), f0 - 8)
            win_hi = min(n_f - 1, f0 + 6)
            if win_hi >= win_lo:
                fric_f = max(
                    range(win_lo, win_hi + 1),
                    key=lambda k: acoustic_frames[k].flatness * (acoustic_frames[k].high_ratio + acoustic_frames[k].sibilant_ratio),
                )
                if acoustic_frames[fric_f].flatness > 0.18:
                    f0 = fric_f

        start_frames.append(f0)
        bilabial_troughs.append(trough_s)
        prev_start_f = f0

    # Pass 2: build non-overlapping sample-clocked words and sub-syllabic articulatory slots
    refined_words: list[WordToken] = []
    segments: list[ArticulatorySegment] = []
    review_spans: list[ReviewSpan] = []

    cursor = 0
    for idx, (w, slots, f0, bilabial_trough_s) in enumerate(zip(words, word_slots, start_frames, bilabial_troughs)):
        if not slots:
            continue
        next_f0 = start_frames[idx + 1] if (idx + 1) < len(start_frames) else (n_f - 1)
        est_end_f = min(next_f0, _sample_to_frame(max(0, w.end_sample - lag_samples)))
        f1_trim = max(f0 + 1, min(n_f - 1, est_end_f))
        while f1_trim > f0 + 1 and not acoustic_frames[f1_trim].is_speech:
            f1_trim -= 1

        w_s0 = max(cursor, int(round(acoustic_frames[f0].start_sample_16k * scale)))
        next_cap = int(round(acoustic_frames[next_f0].start_sample_16k * scale)) if (idx + 1) < len(start_frames) else total_target_samples
        w_s1 = min(total_target_samples, next_cap, max(w_s0 + hop_target * 2, int(round(acoustic_frames[f1_trim].end_sample_16k * scale))))
        if w_s1 <= w_s0:
            w_s1 = min(total_target_samples, w_s0 + hop_target * 2)

        # Fill silence gap before this word
        if w_s0 > cursor:
            segments.append(
                ArticulatorySegment(cursor, w_s0, "silence", "SIL", 0.96, 0.0, "g2p_refined")
            )

        refined_words.append(
            WordToken(
                index=idx,
                text=w.text,
                start_sample=w_s0,
                end_sample=w_s1,
                confidence=w.confidence,
                source=w.source,
            )
        )

        # Allocate sub-syllabic articulatory slots inside [w_s0, w_s1] with physical consonant bounds
        dur = max(1, w_s1 - w_s0)
        slot_cursor = w_s0
        agree_hits = 0
        for s_idx, slot in enumerate(slots):
            if s_idx == len(slots) - 1:
                slot_end = w_s1
            elif s_idx == 0 and slot.viseme == "bilabial":
                # Physical bilabial closure duration: 45-75ms centered on the acoustic occlusion trough
                min_b = int(0.042 * target_sample_rate)
                max_b = int(0.075 * target_sample_rate)
                if bilabial_trough_s is not None:
                    slot_end = min(w_s1, max(slot_cursor + min_b, min(slot_cursor + max_b, bilabial_trough_s + int(0.030 * target_sample_rate))))
                else:
                    slot_end = min(w_s1, slot_cursor + max(min_b, min(max_b, int(round(dur * slot.weight)))))
            elif s_idx == 0 and slot.viseme == "labiodental":
                min_f = int(0.045 * target_sample_rate)
                max_f = int(0.105 * target_sample_rate)
                slot_end = min(w_s1, slot_cursor + max(min_f, min(max_f, int(round(dur * slot.weight)))))
            else:
                min_slot = int(0.040 * target_sample_rate) if slot.viseme == "bilabial" else hop_target
                max_slot = int(0.080 * target_sample_rate) if slot.viseme == "bilabial" else dur
                alloc = max(min_slot, min(max_slot, int(round(dur * slot.weight))))
                slot_end = min(w_s1, slot_cursor + alloc)
            if slot_end <= slot_cursor:
                continue

            sf0 = _sample_to_frame(slot_cursor)
            sf1 = max(sf0 + 1, _sample_to_frame(slot_end))
            chunk = acoustic_frames[sf0:sf1]
            mean_e = clamp(float(np.mean([f.rms for f in chunk])) / peak_rms, 0.0, 1.0) if chunk else 0.5
            ac_visemes = {f.viseme for f in chunk}
            ac_match = slot.viseme in ac_visemes
            if ac_match:
                agree_hits += 1
            seg_conf = clamp(w.confidence * (1.05 if ac_match else 0.78), 0.35, 0.97)
            segments.append(
                ArticulatorySegment(
                    start_sample=slot_cursor,
                    end_sample=slot_end,
                    viseme=slot.viseme,
                    label=slot.label,
                    confidence=seg_conf,
                    energy=mean_e,
                    source="g2p_refined",
                )
            )
            slot_cursor = slot_end

        # Flag word span for review if acoustic energy was nearly absent or very low confidence
        wf_chunk = acoustic_frames[_sample_to_frame(w_s0) : max(_sample_to_frame(w_s0) + 1, _sample_to_frame(w_s1))]
        speech_frac = float(np.mean([1.0 if f.is_speech else 0.0 for f in wf_chunk])) if wf_chunk else 0.0
        if speech_frac < 0.35 or w.confidence < 0.55:
            review_spans.append(
                ReviewSpan(
                    start_sample=w_s0,
                    end_sample=w_s1,
                    reason="low_asr_acoustic_alignment",
                    confidence=round(min(w.confidence, speech_frac), 4),
                )
            )

        cursor = w_s1

    if cursor < total_target_samples:
        segments.append(
            ArticulatorySegment(cursor, total_target_samples, "silence", "SIL", 0.96, 0.0, "g2p_refined")
        )

    return (refined_words, segments, review_spans)
