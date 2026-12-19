"""Offline Mandarin (Pinyin initial/final) + English G2P articulatory mapper.

Splits Chinese syllables and English words/acronyms into sub-syllabic articulatory
viseme slots with relative duration weights — never pretending a whole word is a single phoneme.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from pypinyin import Style, pinyin as _pypinyin  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional extra
    _pypinyin = None
    Style = None


@dataclass(frozen=True)
class SubPhonemeSlot:
    viseme: str
    label: str
    weight: float  # relative share of parent token duration


# Mandarin initial consonants -> articulatory viseme
_PINYIN_INITIAL_VISEME: dict[str, tuple[str, float]] = {
    "b": ("bilabial", 0.28),
    "p": ("bilabial", 0.30),
    "m": ("bilabial", 0.32),
    "f": ("labiodental", 0.32),
    "w": ("pucker", 0.28),
    "y": ("spread", 0.24),
    "zh": ("round", 0.28),
    "ch": ("round", 0.30),
    "sh": ("round", 0.30),
    "r": ("round", 0.26),
    "j": ("spread", 0.26),
    "q": ("spread", 0.28),
    "x": ("spread", 0.28),
    "z": ("spread", 0.26),
    "c": ("spread", 0.28),
    "s": ("spread", 0.28),
    "d": ("alveolar", 0.22),
    "t": ("alveolar", 0.24),
    "n": ("alveolar", 0.24),
    "l": ("alveolar", 0.22),
    "g": ("alveolar", 0.22),
    "k": ("alveolar", 0.24),
    "h": ("alveolar", 0.24),
}

# Mandarin finals (including diphthongs/triphthongs) -> ordered articulatory slots
_PINYIN_FINAL_SLOTS: dict[str, list[tuple[str, float]]] = {
    "a": [("open", 1.0)],
    "an": [("open", 0.72), ("alveolar", 0.28)],
    "ang": [("open", 0.78), ("mid_open", 0.22)],
    "ai": [("open", 0.58), ("spread", 0.42)],
    "ao": [("open", 0.56), ("round", 0.44)],
    "o": [("round", 1.0)],
    "ong": [("round", 0.68), ("pucker", 0.32)],
    "ou": [("round", 0.55), ("pucker", 0.45)],
    "e": [("mid_open", 1.0)],
    "ei": [("mid_open", 0.54), ("spread", 0.46)],
    "en": [("mid_open", 0.72), ("alveolar", 0.28)],
    "eng": [("mid_open", 0.80), ("alveolar", 0.20)],
    "er": [("mid_open", 0.65), ("round", 0.35)],
    "i": [("spread", 1.0)],
    "ia": [("spread", 0.38), ("open", 0.62)],
    "ian": [("spread", 0.35), ("open", 0.45), ("alveolar", 0.20)],
    "iang": [("spread", 0.36), ("open", 0.64)],
    "iao": [("spread", 0.30), ("open", 0.40), ("round", 0.30)],
    "ie": [("spread", 0.44), ("mid_open", 0.56)],
    "in": [("spread", 0.74), ("alveolar", 0.26)],
    "ing": [("spread", 0.78), ("alveolar", 0.22)],
    "iong": [("spread", 0.34), ("round", 0.66)],
    "iu": [("spread", 0.38), ("round", 0.34), ("pucker", 0.28)],
    "iou": [("spread", 0.36), ("round", 0.34), ("pucker", 0.30)],
    "u": [("pucker", 1.0)],
    "ua": [("pucker", 0.40), ("open", 0.60)],
    "uai": [("pucker", 0.32), ("open", 0.38), ("spread", 0.30)],
    "uan": [("pucker", 0.36), ("open", 0.44), ("alveolar", 0.20)],
    "uang": [("pucker", 0.38), ("open", 0.62)],
    "ue": [("pucker", 0.48), ("mid_open", 0.52)],
    "ve": [("pucker", 0.48), ("mid_open", 0.52)],
    "üe": [("pucker", 0.48), ("mid_open", 0.52)],
    "ui": [("pucker", 0.46), ("spread", 0.54)],
    "uei": [("pucker", 0.40), ("mid_open", 0.24), ("spread", 0.36)],
    "un": [("pucker", 0.68), ("alveolar", 0.32)],
    "uen": [("pucker", 0.48), ("mid_open", 0.32), ("alveolar", 0.20)],
    "uo": [("pucker", 0.46), ("round", 0.54)],
    "v": [("pucker", 1.0)],
    "ü": [("pucker", 1.0)],
    "van": [("pucker", 0.42), ("open", 0.38), ("alveolar", 0.20)],
    "üan": [("pucker", 0.42), ("open", 0.38), ("alveolar", 0.20)],
    "vn": [("pucker", 0.72), ("alveolar", 0.28)],
    "ün": [("pucker", 0.72), ("alveolar", 0.28)],
}

# Spoken English letter names for ALL-CAPS acronyms (AI, API, SDK, GPU, etc.)
_ENGLISH_LETTER_VISEMES: dict[str, list[tuple[str, str, float]]] = {
    "A": [("mid_open", "eɪ", 0.55), ("spread", "ɪ", 0.45)],
    "B": [("bilabial", "b", 0.32), ("spread", "iː", 0.68)],
    "C": [("spread", "s", 0.35), ("spread", "iː", 0.65)],
    "D": [("alveolar", "d", 0.30), ("spread", "iː", 0.70)],
    "E": [("spread", "iː", 1.0)],
    "F": [("mid_open", "ɛ", 0.45), ("labiodental", "f", 0.55)],
    "G": [("round", "dʒ", 0.34), ("spread", "iː", 0.66)],
    "H": [("mid_open", "eɪ", 0.50), ("round", "tʃ", 0.50)],
    "I": [("open", "aɪ", 0.55), ("spread", "ɪ", 0.45)],
    "J": [("round", "dʒ", 0.34), ("mid_open", "eɪ", 0.36), ("spread", "ɪ", 0.30)],
    "K": [("alveolar", "k", 0.30), ("mid_open", "eɪ", 0.40), ("spread", "ɪ", 0.30)],
    "L": [("mid_open", "ɛ", 0.55), ("alveolar", "l", 0.45)],
    "M": [("mid_open", "ɛ", 0.48), ("bilabial", "m", 0.52)],
    "N": [("mid_open", "ɛ", 0.55), ("alveolar", "n", 0.45)],
    "O": [("round", "oʊ", 0.58), ("pucker", "ʊ", 0.42)],
    "P": [("bilabial", "p", 0.34), ("spread", "iː", 0.66)],
    "Q": [("alveolar", "k", 0.25), ("spread", "j", 0.25), ("pucker", "uː", 0.50)],
    "R": [("open", "ɑː", 0.65), ("round", "ɹ", 0.35)],
    "S": [("mid_open", "ɛ", 0.46), ("spread", "s", 0.54)],
    "T": [("alveolar", "t", 0.30), ("spread", "iː", 0.70)],
    "U": [("spread", "j", 0.32), ("pucker", "uː", 0.68)],
    "V": [("labiodental", "v", 0.36), ("spread", "iː", 0.64)],
    "W": [("alveolar", "d", 0.15), ("mid_open", "ʌ", 0.20), ("bilabial", "b", 0.20), ("alveolar", "l", 0.15), ("pucker", "uː", 0.30)],
    "X": [("mid_open", "ɛ", 0.36), ("alveolar", "k", 0.26), ("spread", "s", 0.38)],
    "Y": [("pucker", "w", 0.28), ("open", "aɪ", 0.42), ("spread", "ɪ", 0.30)],
    "Z": [("spread", "z", 0.34), ("spread", "iː", 0.66)],
}

# Common bilingual presentation English terms (lowercase)
_ENGLISH_LEXICON: dict[str, list[tuple[str, str, float]]] = {
    "ai": [("mid_open", "eɪ", 0.26), ("spread", "ɪ", 0.22), ("open", "aɪ", 0.30), ("spread", "ɪ", 0.22)],
    "api": [("mid_open", "eɪ", 0.22), ("bilabial", "p", 0.16), ("spread", "iː", 0.20), ("open", "aɪ", 0.24), ("spread", "ɪ", 0.18)],
    "sdk": [("spread", "s", 0.20), ("alveolar", "d", 0.14), ("spread", "iː", 0.20), ("alveolar", "k", 0.16), ("mid_open", "eɪ", 0.30)],
    "cli": [("spread", "s", 0.18), ("spread", "iː", 0.18), ("mid_open", "ɛ", 0.14), ("alveolar", "l", 0.14), ("open", "aɪ", 0.20), ("spread", "ɪ", 0.16)],
    "gpu": [("round", "dʒ", 0.16), ("spread", "iː", 0.18), ("bilabial", "p", 0.18), ("spread", "iː", 0.18), ("pucker", "uː", 0.30)],
    "cpu": [("spread", "s", 0.16), ("spread", "iː", 0.18), ("bilabial", "p", 0.18), ("spread", "iː", 0.18), ("pucker", "uː", 0.30)],
    "llm": [("mid_open", "ɛ", 0.18), ("alveolar", "l", 0.14), ("mid_open", "ɛ", 0.18), ("alveolar", "l", 0.14), ("mid_open", "ɛ", 0.16), ("bilabial", "m", 0.20)],
    "pcm": [("bilabial", "p", 0.18), ("spread", "iː", 0.18), ("spread", "s", 0.16), ("spread", "iː", 0.16), ("mid_open", "ɛ", 0.14), ("bilabial", "m", 0.18)],
    "glb": [("round", "dʒ", 0.18), ("spread", "iː", 0.18), ("alveolar", "l", 0.16), ("bilabial", "b", 0.20), ("spread", "iː", 0.28)],
    "wav": [("pucker", "w", 0.26), ("open", "æ", 0.44), ("labiodental", "v", 0.30)],
    "demo": [("alveolar", "d", 0.18), ("mid_open", "ɛ", 0.28), ("bilabial", "m", 0.22), ("round", "oʊ", 0.32)],
    "model": [("bilabial", "m", 0.24), ("open", "ɑ", 0.34), ("alveolar", "d", 0.18), ("alveolar", "l", 0.24)],
    "python": [("bilabial", "p", 0.20), ("open", "aɪ", 0.30), ("alveolar", "θ", 0.22), ("mid_open", "ɑn", 0.28)],
    "blender": [("bilabial", "b", 0.18), ("alveolar", "l", 0.14), ("mid_open", "ɛ", 0.24), ("alveolar", "nd", 0.20), ("round", "ɚ", 0.24)],
    "frame": [("labiodental", "f", 0.24), ("round", "ɹ", 0.18), ("mid_open", "eɪ", 0.32), ("bilabial", "m", 0.26)],
    "video": [("labiodental", "v", 0.22), ("spread", "ɪ", 0.22), ("alveolar", "d", 0.16), ("spread", "i", 0.16), ("round", "oʊ", 0.24)],
    "audio": [("round", "ɔː", 0.30), ("alveolar", "d", 0.18), ("spread", "i", 0.22), ("round", "oʊ", 0.30)],
    "agent": [("mid_open", "eɪ", 0.30), ("round", "dʒ", 0.24), ("mid_open", "ə", 0.22), ("alveolar", "nt", 0.24)],
    "copilot": [("alveolar", "k", 0.14), ("round", "oʊ", 0.22), ("bilabial", "p", 0.18), ("open", "aɪ", 0.24), ("alveolar", "lət", 0.22)],
    "foundry": [("labiodental", "f", 0.22), ("open", "aʊ", 0.28), ("alveolar", "nd", 0.20), ("round", "ɹ", 0.14), ("spread", "i", 0.16)],
    "local": [("alveolar", "l", 0.20), ("round", "oʊ", 0.34), ("alveolar", "k", 0.20), ("alveolar", "l", 0.26)],
    "offline": [("round", "ɔ", 0.22), ("labiodental", "f", 0.22), ("alveolar", "l", 0.16), ("open", "aɪ", 0.24), ("alveolar", "n", 0.16)],
    "stream": [("spread", "s", 0.18), ("alveolar", "t", 0.14), ("round", "ɹ", 0.16), ("spread", "iː", 0.28), ("bilabial", "m", 0.24)],
    "cloud": [("alveolar", "k", 0.18), ("alveolar", "l", 0.18), ("open", "aʊ", 0.40), ("alveolar", "d", 0.24)],
    "three": [("alveolar", "θ", 0.24), ("round", "ɹ", 0.24), ("spread", "iː", 0.52)],
    "azure": [("open", "æ", 0.34), ("round", "ʒ", 0.32), ("round", "ɚ", 0.34)],
    "windows": [("pucker", "w", 0.20), ("spread", "ɪ", 0.22), ("alveolar", "nd", 0.20), ("round", "oʊ", 0.22), ("spread", "z", 0.16)],
    "json": [("round", "dʒ", 0.24), ("mid_open", "eɪ", 0.30), ("spread", "s", 0.22), ("alveolar", "n", 0.24)],
    "onnx": [("open", "ɑ", 0.30), ("alveolar", "n", 0.22), ("spread", "ɪ", 0.22), ("spread", "ks", 0.26)],
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def is_cjk_char(ch: str) -> bool:
    return bool(_CJK_RE.match(ch))


def pinyin_to_viseme_slots(initial: str, final: str, syllable_label: str) -> list[SubPhonemeSlot]:
    """Map a Mandarin pinyin (initial, final) pair to ordered articulatory slots."""
    slots: list[SubPhonemeSlot] = []
    ini = initial.strip().lower()
    fin = final.strip().lower().replace("u:", "ü")

    ini_w = 0.0
    if ini and ini in _PINYIN_INITIAL_VISEME:
        v_ini, ini_w = _PINYIN_INITIAL_VISEME[ini]
        slots.append(SubPhonemeSlot(viseme=v_ini, label=f"{syllable_label}:{ini}", weight=ini_w))

    fin_share = max(0.30, 1.0 - ini_w)
    fin_def = _PINYIN_FINAL_SLOTS.get(fin)
    if fin_def is None:
        # Fallback on vowel nuclei inside unfamiliar final
        if any(c in fin for c in ("u", "ü", "v")):
            fin_def = [("pucker", 1.0)]
        elif "o" in fin:
            fin_def = [("round", 1.0)]
        elif "a" in fin:
            fin_def = [("open", 1.0)]
        elif "i" in fin:
            fin_def = [("spread", 1.0)]
        else:
            fin_def = [("mid_open", 1.0)]

    for v_fin, frac in fin_def:
        slots.append(SubPhonemeSlot(viseme=v_fin, label=f"{syllable_label}:{fin or v_fin}", weight=fin_share * frac))

    total = sum(s.weight for s in slots) or 1.0
    return [SubPhonemeSlot(s.viseme, s.label, s.weight / total) for s in slots]


def chinese_char_to_slots(ch: str) -> list[SubPhonemeSlot]:
    """Convert a single Chinese character to articulatory initial/final viseme slots."""
    if _pypinyin is not None and Style is not None:
        ini = _pypinyin(ch, style=Style.INITIALS, strict=False, errors="ignore")[0][0]
        fin = _pypinyin(ch, style=Style.FINALS, strict=False, errors="ignore")[0][0]
        if ini or fin:
            return pinyin_to_viseme_slots(ini, fin, ch)
    return [SubPhonemeSlot("mid_open", ch, 1.0)]


def english_word_to_slots(word: str) -> list[SubPhonemeSlot]:
    """Convert an English word or ALL-CAPS acronym into ordered articulatory viseme slots."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", word)
    if not cleaned:
        return []
    low = cleaned.lower()
    if low in _ENGLISH_LEXICON:
        return [SubPhonemeSlot(v, lbl, w) for v, lbl, w in _ENGLISH_LEXICON[low]]

    # Treat short ALL-CAPS alphabetic tokens (2-5 chars) without vowels or standard acronyms as letter-by-letter
    if cleaned.isupper() and 2 <= len(cleaned) <= 5 and cleaned.isalpha():
        all_slots: list[SubPhonemeSlot] = []
        per_letter = 1.0 / len(cleaned)
        for ch in cleaned:
            for v, lbl, w in _ENGLISH_LETTER_VISEMES.get(ch, [("mid_open", ch, 1.0)]):
                all_slots.append(SubPhonemeSlot(v, f"{ch}:{lbl}", w * per_letter))
        return all_slots

    # Orthographic digraph/grapheme English G2P fallback
    slots: list[SubPhonemeSlot] = []
    i = 0
    n = len(low)
    while i < n:
        dig = low[i : i + 2]
        if dig in ("ph",):
            slots.append(SubPhonemeSlot("labiodental", dig, 1.0))
            i += 2
        elif dig in ("sh", "ch", "ow", "ou", "oa", "au", "aw", "or"):
            slots.append(SubPhonemeSlot("round", dig, 1.0))
            i += 2
        elif dig in ("oo", "qu", "wh"):
            slots.append(SubPhonemeSlot("pucker", dig, 1.0))
            i += 2
        elif dig in ("ee", "ea", "ey", "ie"):
            slots.append(SubPhonemeSlot("spread", dig, 1.0))
            i += 2
        elif dig in ("ai", "ay"):
            slots.append(SubPhonemeSlot("mid_open", dig, 0.55))
            slots.append(SubPhonemeSlot("spread", dig, 0.45))
            i += 2
        elif dig in ("th", "ng", "ck"):
            slots.append(SubPhonemeSlot("alveolar", dig, 1.0))
            i += 2
        else:
            c = low[i]
            if c in ("b", "p", "m"):
                slots.append(SubPhonemeSlot("bilabial", c, 0.9))
            elif c in ("f", "v"):
                slots.append(SubPhonemeSlot("labiodental", c, 0.95))
            elif c in ("w", "u"):
                slots.append(SubPhonemeSlot("pucker", c, 1.0))
            elif c == "o":
                slots.append(SubPhonemeSlot("round", c, 1.1))
            elif c == "a":
                slots.append(SubPhonemeSlot("open", c, 1.15))
            elif c in ("i", "y", "s", "z", "x"):
                slots.append(SubPhonemeSlot("spread", c, 0.95))
            elif c == "e":
                # Skip silent trailing 'e' on multi-letter words
                if i == n - 1 and n > 2:
                    i += 1
                    continue
                slots.append(SubPhonemeSlot("mid_open", c, 1.0))
            elif c == "r":
                slots.append(SubPhonemeSlot("round", c, 0.85))
            else:
                slots.append(SubPhonemeSlot("alveolar", c, 0.75))
            i += 1

    if not slots:
        return [SubPhonemeSlot("mid_open", cleaned, 1.0)]
    # Merge adjacent identical visemes
    merged: list[SubPhonemeSlot] = [slots[0]]
    for s in slots[1:]:
        if s.viseme == merged[-1].viseme:
            merged[-1] = SubPhonemeSlot(s.viseme, merged[-1].label, merged[-1].weight + s.weight)
        else:
            merged.append(s)
    total = sum(s.weight for s in merged) or 1.0
    return [SubPhonemeSlot(s.viseme, s.label, s.weight / total) for s in merged]


def token_to_articulatory_slots(token: str) -> list[SubPhonemeSlot]:
    """Convert any bilingual Mandarin/English token into sub-syllabic articulatory slots."""
    tok = token.strip()
    if not tok:
        return []
    if len(tok) == 1 and is_cjk_char(tok):
        return chinese_char_to_slots(tok)
    if all(is_cjk_char(c) for c in tok):
        slots: list[SubPhonemeSlot] = []
        per_ch = 1.0 / len(tok)
        for c in tok:
            for s in chinese_char_to_slots(c):
                slots.append(SubPhonemeSlot(s.viseme, s.label, s.weight * per_ch))
        return slots
    return english_word_to_slots(tok)


def tokenize_bilingual_text(text: str) -> list[str]:
    """Split mixed Mandarin/English text into Chinese characters and English words."""
    return re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z]+)?", text)
