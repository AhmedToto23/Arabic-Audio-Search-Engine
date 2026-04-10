"""
src/embeddings.py — Embedding model loader 
==============================================================
* SUPPORTED_MODELS dict — three model choices with metadata.
* get_embed_model(model_id)  — now accepts any model ID, caches each
                               separately so switching is instant after
                               the first load.
* get_model_info()           — NEW: returns a summary dict for the UI.
* DEFAULT_MODEL              — can be overridden via EMBED_MODEL env var
                               or by passing model_id to get_embed_model().

Backwards compatibility
-----------------------
Calling get_embed_model() with no arguments loads the same default model, so the Streamlit app requires no changes.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer


# ── Model registry ────────────────────────────────────────────────────────────

SUPPORTED_MODELS: dict[str, dict] = {
    "paraphrase-multilingual-MiniLM-L12-v2": {
        "label":     "MiniLM-L12 (default)",
        "dim":       384,
        "size_mb":   470,
        "speed":     "Fast",
        "quality":   "Good",
        "note":      "Best for CPU — balanced speed and quality on 50+ languages",
    },
    "intfloat/multilingual-e5-base": {
        "label":     "multilingual-E5-base",
        "dim":       768,
        "size_mb":   1100,
        "speed":     "Medium",
        "quality":   "Better",
        "note":      "Higher quality; prefix queries with 'query: ' and docs with 'passage: '",
    },
    "distiluse-base-multilingual-cased-v2": {
        "label":     "DistilUSE multilingual v2",
        "dim":       512,
        "size_mb":   480,
        "speed":     "Fast",
        "quality":   "Good",
        "note":      "Good Arabic support; lighter than E5",
    },
}

# Default model (can be overridden by EMBED_MODEL environment variable)
DEFAULT_MODEL: str = os.environ.get(
    "EMBED_MODEL",
    "paraphrase-multilingual-MiniLM-L12-v2",
)

ENCODE_BATCH: int = 64   # safe for CPU; increase for GPU

# ── Per-model singleton cache ─────────────────────────────────────────────────
_model_cache: dict[str, SentenceTransformer] = {}

# Current active model ID (used by encode_query / encode_corpus shortcuts)
_active_model_id: str = DEFAULT_MODEL


# ── Public API ────────────────────────────────────────────────────────────────

def get_embed_model(model_id: Optional[str] = None) -> SentenceTransformer:
    """
    Return a SentenceTransformer instance, loading it on first call.

    Each model ID is cached independently — switching between models
    after the first load is instant.

    Parameters
    ----------
    model_id : str, optional
        HuggingFace model ID.  Defaults to DEFAULT_MODEL.

    Returns
    -------
    SentenceTransformer — ready-to-use embedding model.
    """
    global _active_model_id

    mid = model_id or DEFAULT_MODEL
    _active_model_id = mid

    if mid not in _model_cache:
        _model_cache[mid] = SentenceTransformer(mid)

    return _model_cache[mid]


def get_model_info(model_id: Optional[str] = None) -> dict:
    """
    Return metadata for *model_id* from SUPPORTED_MODELS.

    Falls back to a generic dict for unknown model IDs.
    """
    mid  = model_id or _active_model_id
    info = SUPPORTED_MODELS.get(mid, {"label": mid, "dim": "?", "note": ""})
    model = _model_cache.get(mid)
    if model is not None:
        info["dim"] = model.get_sentence_embedding_dimension()
    return info


# Convenience properties (read active model's dimension)
@property
def EMBED_DIM() -> int:  # type: ignore[misc]
    m = _model_cache.get(_active_model_id)
    return m.get_sentence_embedding_dimension() if m else 384


# ── Encoding helpers ──────────────────────────────────────────────────────────

def encode_query(
    text: str,
    model_id: Optional[str] = None,
    e5_prefix: bool = True,
) -> np.ndarray:
    """
    Encode a single query string → L2-normalised float32 vector.

    Parameters
    ----------
    text      : Query text (already normalised preferred).
    model_id  : Model to use (defaults to active model).
    e5_prefix : If True and using an E5 model, prepend 'query: ' automatically.

    Returns
    -------
    np.ndarray — shape (1, dim), dtype float32, L2-normalised.
    """
    model = get_embed_model(model_id)
    mid   = model_id or _active_model_id

    # E5 models need task prefixes for best performance
    if e5_prefix and "e5" in mid.lower():
        text = f"query: {text}"

    vec = model.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    return vec   # shape: (1, dim)


def encode_corpus(
    texts: list[str],
    model_id: Optional[str] = None,
    batch_size: int = ENCODE_BATCH,
    e5_prefix: bool = True,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Encode a list of texts in batches → L2-normalised float32 matrix.

    Parameters
    ----------
    texts         : Texts to encode.
    model_id      : Model to use.
    batch_size    : Encoding batch size.
    e5_prefix     : Prepend 'passage: ' for E5 models.
    show_progress : Show tqdm progress bar.

    Returns
    -------
    np.ndarray — shape (len(texts), dim), dtype float32, L2-normalised.
    """
    model = get_embed_model(model_id)
    mid   = model_id or _active_model_id

    if e5_prefix and "e5" in mid.lower():
        texts = [f"passage: {t}" for t in texts]

    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    return vecs


# ── Legacy constants ──────────────────────────────────
EMBED_MODEL_ID: str = DEFAULT_MODEL
# EMBED_DIM is now dynamic; use get_model_info()["dim"] instead
