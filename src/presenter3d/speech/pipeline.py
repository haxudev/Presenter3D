"""Unified offline speech analysis orchestrator (pure acoustic + optional local sherpa-onnx hybrid)."""

from __future__ import annotations

from pathlib import Path

from ..audio import DecodedAudio
from ..schema import ArticulatorySegment, ReviewSpan, SpeechAnalysis, WordToken
from .acoustic import INTERNAL_SR, extract_acoustic_frames, frames_to_segments_and_prosody
from .g2p import tokenize_bilingual_text
from .sherpa_backend import (
    align_optional_transcript,
    recognize_offline_words,
    refine_words_with_acoustics,
    resolve_sherpa_model,
)


def analyze_speech(
    audio: DecodedAudio,
    *,
    transcript: str | None = None,
    asr_model_dir: str | Path | None = None,
    backend: str = "auto",
) -> SpeechAnalysis:
    """Analyze speech pronunciation and prosody from decoded audio.

    ``backend`` choices:
      - ``"auto"`` (default): uses hybrid local CPU ``sherpa-onnx`` bilingual ASR + Pinyin/English
        G2P + acoustic boundary refinement when a verified model directory is configured, otherwise
        uses pure interpretable acoustic formant/stop/fricative analysis (``"acoustic"``).
      - ``"acoustic"``: forces pure NumPy/SciPy acoustic articulatory analysis (zero model weights).
      - ``"sherpa"``: requires local ``sherpa-onnx`` + bilingual model directory.
    """
    samples_16k = audio.resampled(INTERNAL_SR)
    ac_frames = extract_acoustic_frames(samples_16k, sr=INTERNAL_SR)
    ac_segments, prosody_beats, ac_review, leading_sil, trailing_sil = frames_to_segments_and_prosody(
        ac_frames,
        target_sample_rate=audio.sample_rate,
        total_target_samples=audio.total_samples,
        sr_16k=INTERNAL_SR,
    )

    bundle = None if backend == "acoustic" else resolve_sherpa_model(asr_model_dir)

    if backend == "sherpa" and bundle is None:
        from ..errors import PresenterError

        raise PresenterError(
            "Requested backend='sherpa', but sherpa-onnx or a valid local model directory was not found. "
            "Set asr_model_dir or PRESENTER3D_ASR_MODEL_DIR."
        )

    if bundle is not None:
        rec_text, asr_words = recognize_offline_words(
            samples_16k,
            bundle,
            target_sample_rate=audio.sample_rate,
            total_target_samples=audio.total_samples,
        )
        review_spans: list[ReviewSpan] = []
        if transcript and asr_words:
            asr_words, tx_reviews = align_optional_transcript(asr_words, transcript, audio.total_samples)
            review_spans.extend(tx_reviews)

        if asr_words:
            refined_words, refined_segments, align_reviews = refine_words_with_acoustics(
                asr_words,
                ac_frames,
                target_sample_rate=audio.sample_rate,
                total_target_samples=audio.total_samples,
            )
            review_spans.extend(align_reviews)
            # Also retain acoustic segments inside any speech region not covered by ASR words
            final_segments = _fill_uncovered_speech(refined_segments, ac_segments)
            return SpeechAnalysis(
                backend="hybrid_sherpa_acoustic_v1",
                model_info={
                    "engine": "sherpa-onnx",
                    "model_name": bundle.model_name,
                    "license": bundle.license_name,
                    "provider": "cpu",
                },
                transcript_provided=transcript is not None,
                recognized_text=rec_text or None,
                words=refined_words,
                segments=final_segments,
                prosody_beats=prosody_beats,
                review_spans=review_spans,
                leading_silence_samples=leading_sil,
                trailing_silence_samples=trailing_sil,
            )

    # Pure acoustic mode (always available offline, zero weights required)
    words: list[WordToken] = []
    review_spans = list(ac_review)
    if transcript:
        # Without ASR, conservatively attach transcript tokens only across detected speech islands
        # and explicitly mark the span as coarse review (never masquerading word timing as phonemes).
        tokens = tokenize_bilingual_text(transcript)
        speech_segs = [s for s in ac_segments if s.viseme != "silence"]
        if tokens and speech_segs:
            sp_start = speech_segs[0].start_sample
            sp_end = speech_segs[-1].end_sample
            span = max(1, sp_end - sp_start)
            per_tok = span / float(len(tokens))
            for idx, tok in enumerate(tokens):
                s0 = int(round(sp_start + idx * per_tok))
                s1 = int(round(sp_start + (idx + 1) * per_tok))
                words.append(
                    WordToken(
                        index=idx,
                        text=tok,
                        start_sample=s0,
                        end_sample=max(s0 + 1, s1),
                        confidence=0.45,
                        source="coarse_transcript",
                    )
                )
            review_spans.append(
                ReviewSpan(
                    start_sample=sp_start,
                    end_sample=sp_end,
                    reason="coarse_transcript_without_asr",
                    confidence=0.45,
                )
            )

    return SpeechAnalysis(
        backend="acoustic_formant_v1",
        model_info=None,
        transcript_provided=transcript is not None,
        recognized_text=None,
        words=words,
        segments=ac_segments,
        prosody_beats=prosody_beats,
        review_spans=review_spans,
        leading_silence_samples=leading_sil,
        trailing_silence_samples=trailing_sil,
    )


def _fill_uncovered_speech(
    asr_segments: list[ArticulatorySegment],
    ac_segments: list[ArticulatorySegment],
) -> list[ArticulatorySegment]:
    """If ASR missed a speech island that acoustic VAD clearly heard, preserve acoustic visemes there."""
    out: list[ArticulatorySegment] = []
    for seg in asr_segments:
        if seg.viseme != "silence" or (seg.end_sample - seg.start_sample) < 1600:
            out.append(seg)
            continue
        # Check if any non-silence acoustic segment overlaps strongly inside this silence gap
        overlapping = [
            a
            for a in ac_segments
            if a.viseme != "silence" and a.end_sample > seg.start_sample and a.start_sample < seg.end_sample
        ]
        if not overlapping:
            out.append(seg)
            continue
        cur = seg.start_sample
        for a in overlapping:
            ov0 = max(seg.start_sample, a.start_sample)
            ov1 = min(seg.end_sample, a.end_sample)
            if ov0 > cur:
                out.append(ArticulatorySegment(cur, ov0, "silence", "SIL", 0.95, 0.0, "g2p_refined"))
            if ov1 > ov0:
                out.append(
                    ArticulatorySegment(ov0, ov1, a.viseme, a.label, a.confidence * 0.85, a.energy, "acoustic_fallback")
                )
            cur = max(cur, ov1)
        if cur < seg.end_sample:
            out.append(ArticulatorySegment(cur, seg.end_sample, "silence", "SIL", 0.95, 0.0, "g2p_refined"))
    return out
