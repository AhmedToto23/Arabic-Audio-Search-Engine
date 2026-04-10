"""
src/utils.py — Arabic text utilities
=========================================================
* normalise_query()    — extended to 10 rules (was 9); now exported as the
                         canonical normaliser for BOTH query and stored text.
* normalise_text()     — alias kept for backwards compatibility.
* keyword_score()      — NEW: computes token-overlap score between a
                         normalised query and a normalised segment text.
                         Used by hybrid search in search.py.
* score_to_label()     — unchanged.
* seconds_to_hms()     — unchanged.
* highlight_matches()  — unchanged.
"""

from __future__ import annotations

import re
from typing import Optional


# ── Compiled regex patterns (module-level → compiled once) ────────────────────

_DIACRITICS = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670"
    r"\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]"
)
_MULTI_SPACE  = re.compile(r"\s+")
_NON_ARABIC   = re.compile(r"[^\u0600-\u06FF\s]")
_REPEAT_CHARS = re.compile(r"([\u0600-\u06FF])\1{2,}")


# ── Core normaliser ───────────────────────────────────────────────────────────

def normalise_query(text: str) -> str:
    """
    Comprehensive Arabic normalisation.

    Applied to BOTH stored segment text (at index-build time) and
    user queries (at search time) to ensure they live in the same
    normalised space and improve embedding + keyword matching quality.

    Rules (in order)
    ----------------
    1.  Remove diacritics / tashkeel
    2.  Unify alef variants   (أ إ آ ٱ)  →  ا
    3.  Unify alef-maqsura    (ى)         →  ي
    4.  Unify ya-hamza        (ئ)         →  ي
    5.  Unify waw-hamza       (ؤ)         →  و
    6.  Unify ta-marbuta      (ة)         →  ه
    7.  Remove tatweel / kashida (ـ)
    8.  Remove non-Arabic characters (punctuation, Latin, digits…)
    9.  Collapse repeated chars  (كككك → كك, max 2 consecutive)
    10. Collapse and strip whitespace

    Parameters
    ----------
    text : str  — Raw Arabic (or mixed) string.

    Returns
    -------
    str — Normalised Arabic string. Empty string for invalid input.

    Examples
    --------
    >>> normalise_query("الكِتَابُ جَمِيلٌ")
    'الكتاب جميل'
    >>> normalise_query("أحمد وإبراهيم وآدم")
    'احمد وابراهيم واdam'   # → 'احمد وابراهيم وادم'
    >>> normalise_query("مـرحـبـاً!")
    'مرحبا'
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Diacritics
    text = _DIACRITICS.sub("", text)
    # 2. Alef variants → ا
    text = re.sub(r"[أإآأٱ]", "ا", text)
    # 3 & 4. ى ئ → ي
    text = re.sub(r"[ىئ]", "ي", text)
    # 5. ؤ → و
    text = text.replace("ؤ", "و")
    # 6. ة → ه
    text = text.replace("ة", "ه")
    # 7. Tatweel
    text = text.replace("ـ", "")
    # 8. Keep Arabic + spaces only
    text = _NON_ARABIC.sub(" ", text)
    # 9. Collapse repeated chars (max 2)
    text = _REPEAT_CHARS.sub(r"\1\1", text)
    # 10. Whitespace
    text = _MULTI_SPACE.sub(" ", text).strip()

    return text


# Backwards-compatibility alias used in older notebook cells
normalise_text = normalise_query


# ── Keyword overlap score ─────────────────────────────────────────────────────

def keyword_score(query: str, segment_text: str) -> float:
    """
    Compute a normalised token-overlap score between query and segment.

    Formula
    -------
        score = |query_tokens ∩ segment_tokens| / |query_tokens|

    Both strings are normalised before tokenisation so diacritics and
    character variants do not prevent a match.

    Parameters
    ----------
    query        : str — User query (raw or normalised).
    segment_text : str — Transcribed segment text (raw or normalised).

    Returns
    -------
    float in [0.0, 1.0].  Returns 0.0 if either input is empty.

    Examples
    --------
    >>> keyword_score("الظلم في القرى", "الظلم الاجتماعي في القرى النائية")
    0.6667   # 2 of 3 query tokens matched
    """
    q_norm   = normalise_query(query)
    seg_norm = normalise_query(segment_text)

    q_tokens   = set(q_norm.split())
    seg_tokens = set(seg_norm.split())

    if not q_tokens:
        return 0.0

    overlap = q_tokens & seg_tokens
    return len(overlap) / len(q_tokens)


# ── Formatting helpers ────────────────────────────────────────────────────────

def seconds_to_hms(seconds: float) -> str:
    """
    Convert float seconds → human-readable timestamp string.

    Examples
    --------
    >>> seconds_to_hms(0.0)
    '0:00.0'
    >>> seconds_to_hms(75.4)
    '1:15.4'
    >>> seconds_to_hms(3661.0)
    '1:01:01.0'
    """
    seconds  = max(0.0, float(seconds))
    total_s  = int(seconds)
    ms       = int((seconds - total_s) * 10)
    h        = total_s // 3600
    m        = (total_s % 3600) // 60
    s        = total_s % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}.{ms}"
    return f"{m}:{s:02d}.{ms}"


def score_to_label(score: float) -> str:
    """Map cosine similarity score to an emoji relevance label."""
    if score >= 0.75:
        return "🟢 High"
    elif score >= 0.55:
        return "🟡 Moderate"
    elif score >= 0.35:
        return "🟠 Low"
    return "🔴 Weak"


def highlight_matches(text: str, query: str, tag: str = "**") -> str:
    """
    Wrap query tokens found in *text* with *tag* (markdown or HTML).

    Parameters
    ----------
    text  : Segment text to annotate.
    query : Raw user query.
    tag   : Wrapping string — '**' for Streamlit markdown bold,
            '<mark>' / '</mark>' for HTML.

    Returns
    -------
    str — Annotated text.
    """
    if not text or not query:
        return text

    tokens = [t.strip() for t in query.split() if t.strip()]
    result = text

    for tok in tokens:
        norm = normalise_query(tok)
        if not norm:
            continue
        try:
            result = re.sub(
                r"(" + re.escape(norm) + r")",
                rf"{tag}\1{tag}",
                normalise_query(result),
                flags=re.UNICODE,
            )
        except re.error:
            pass

    return result
