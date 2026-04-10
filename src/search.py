"""
src/search.py — Semantic search engine
===========================================================
* Normalisation applied to BOTH query AND stored segment text before
  embedding lookup, so character variants and diacritics no longer
  cause misses.
* Hybrid search mode (BONUS) — final_score = α * semantic + (1-α) * keyword
  where keyword overlap is computed by utils.keyword_score().
* HYBRID_ALPHA config constant — 0.0 = pure semantic, 1.0 = pure keyword.
* search() gains a `hybrid` parameter (default True).
* load_artifacts() now normalises stored segment texts in-place so keyword
  comparison is always apples-to-apples.
* All interfaces are preserved: return dict keys, load_artifacts()
  signature, is_loaded(), get_index_size() are unchanged.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from src.embeddings import encode_query, get_embed_model
from src.utils import keyword_score, normalise_query, score_to_label, seconds_to_hms


# ── Configuration ─────────────────────────────────────────────────────────────

# Weight of semantic score in hybrid ranking.
# final = HYBRID_ALPHA * semantic + (1 - HYBRID_ALPHA) * keyword
HYBRID_ALPHA: float = 0.7


# ── Module-level singletons ───────────────────────────────────────────────────

_faiss_index:      Optional[faiss.Index] = None
_segments:         Optional[list[dict]]  = None   # normalised texts stored here
_ground_truth_map: dict[str, str]        = {}

_DEFAULT_INDEX    = Path("data/faiss.index")
_DEFAULT_SEGMENTS = Path("data/segments.pkl")
_DEFAULT_META     = Path("data/metadata.json")


# ── Artifact loader ───────────────────────────────────────────────────────────

def load_artifacts(
    index_path:    str | Path = _DEFAULT_INDEX,
    segments_path: str | Path = _DEFAULT_SEGMENTS,
    meta_path:     str | Path | None = _DEFAULT_META,
) -> None:
    """
    Load FAISS index and segment metadata into module-level singletons.

    normalise_query() is applied to every segment's
    'text' field after loading so keyword_score() comparisons work
    correctly without extra overhead at search time.

    Parameters
    ----------
    index_path    : Path to faiss.index file.
    segments_path : Path to segments.pkl file.
    meta_path     : Optional path to metadata.json (ground-truth lookup).

    Raises
    ------
    FileNotFoundError — if index or segments file is missing.
    """
    global _faiss_index, _segments, _ground_truth_map

    index_path    = Path(index_path)
    segments_path = Path(segments_path)

    for p in [index_path, segments_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {p}\n"
            )

    # Load FAISS index
    _faiss_index = faiss.read_index(str(index_path))

    # Load segment metadata and normalise stored text in-place
    with open(segments_path, "rb") as f:
        raw_segs = pickle.load(f)

    _segments = []
    for seg in raw_segs:
        seg_copy = dict(seg)
        # Store normalised version in a separate key so the original is kept
        seg_copy["text_norm"] = normalise_query(seg_copy.get("text", ""))
        _segments.append(seg_copy)

    # Optional ground-truth map
    if meta_path is not None:
        meta_path = Path(meta_path)
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            records = meta if isinstance(meta, list) else meta.get("results", [])
            _ground_truth_map = {
                r.get("audio", ""): r.get("ground_truth", "")
                for r in records
            }


def is_loaded() -> bool:
    """Return True if artifacts are loaded and search is ready."""
    return _faiss_index is not None and _segments is not None


def get_index_size() -> int:
    """Return the number of indexed vectors."""
    return _faiss_index.ntotal if _faiss_index is not None else 0


# ── Main search function ──────────────────────────────────────────────────────

def search(
    query:   str,
    top_k:   int  = 5,
    hybrid:  bool = True,
    verbose: bool = False,
) -> list[dict]:
    """
    Semantic (+ optional keyword) search over Arabic audio segments.

    Pipeline
    --------
    1. normalise_query(query)
    2. encode_query(normalised_query)   → FAISS cosine search → top candidates
    3. [hybrid] re-rank with:
       final = HYBRID_ALPHA * semantic_score + (1-HYBRID_ALPHA) * keyword_score
    4. Return sorted result dicts.

    Parameters
    ----------
    query   : Natural language query (Arabic or English).
    top_k   : Number of results to return.
    hybrid  : If True, blend semantic + keyword scores (default True).
    verbose : Print a formatted table to stdout.

    Returns
    -------
    list[dict] — Ranked results, best first. Keys:
        rank, score, semantic_score, keyword_score, relevance,
        audio_path, audio_name, start, end, timestamp_str,
        text, text_norm, ground_truth, query_raw, query_norm.

    Raises
    ------
    RuntimeError  — if load_artifacts() has not been called.
    ValueError    — if query is empty.
    """
    if not is_loaded():
        raise RuntimeError("Artifacts not loaded. Call load_artifacts() first.")
    if not query or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    # ── Step 1: Normalise query ───────────────────────────────
    query_raw  = query.strip()
    query_norm = normalise_query(query_raw)
    embed_text = query_norm if query_norm else query_raw

    # ── Step 2: Encode → FAISS search ────────────────────────
    # Fetch more candidates than top_k when hybrid re-ranking is on
    # so the final slice has enough material after score adjustment.
    fetch_k   = min(top_k * 3 if hybrid else top_k, _faiss_index.ntotal)
    query_vec = encode_query(embed_text)              # (1, dim) float32

    sem_scores, indices = _faiss_index.search(query_vec, fetch_k)
    sem_scores = sem_scores[0].tolist()
    indices    = indices[0].tolist()

    # ── Step 3: Build & (optionally) re-rank results ─────────
    candidates: list[dict] = []

    for sem_score, idx in zip(sem_scores, indices):
        if idx == -1:
            continue

        seg       = _segments[idx]
        audio     = seg.get("audio", "")
        start     = float(seg.get("start", 0.0))
        end       = float(seg.get("end",   0.0))
        text_norm = seg.get("text_norm", "")

        # Keyword overlap on normalised strings
        kw_score = keyword_score(query_norm or query_raw, text_norm)

        # Final hybrid score
        if hybrid:
            final_score = HYBRID_ALPHA * float(sem_score) + (1 - HYBRID_ALPHA) * kw_score
        else:
            final_score = float(sem_score)

        candidates.append({
            "score":          round(final_score, 4),
            "semantic_score": round(float(sem_score), 4),
            "keyword_score":  round(kw_score, 4),
            "audio_path":     audio,
            "audio_name":     Path(audio).name if audio else "",
            "start":          start,
            "end":            end,
            "timestamp_str":  f"{seconds_to_hms(start)} → {seconds_to_hms(end)}",
            "text":           seg.get("text", ""),
            "text_norm":      text_norm,
            "ground_truth":   _ground_truth_map.get(audio, ""),
            "query_raw":      query_raw,
            "query_norm":     query_norm,
        })

    # Sort by final score (descending) and slice to top_k
    candidates.sort(key=lambda x: x["score"], reverse=True)
    results = candidates[:top_k]

    # Add rank and relevance label
    for rank, r in enumerate(results, start=1):
        r["rank"]      = rank
        r["relevance"] = score_to_label(r["score"])

    if verbose:
        _print_results(query_raw, query_norm, results, hybrid)

    return results


# ── Internal helpers ──────────────────────────────────────────────────────────

def _print_results(
    query_raw:  str,
    query_norm: str,
    results:    list[dict],
    hybrid:     bool,
) -> None:
    """Pretty-print search results to stdout."""
    SEP = "═" * 70
    print(f"\n╔{SEP}╗")
    print(f"║  🔍 Query  : {query_raw:<55}  ║")
    print(f"║  📝 Normed : {query_norm:<55}  ║")
    mode = f"Hybrid (α={HYBRID_ALPHA})" if hybrid else "Semantic only"
    print(f"║  ⚙️  Mode   : {mode:<55}  ║")
    print(f"╠{SEP}╣")

    for r in results:
        fill = max(1, int(r["score"] * 30))
        bar  = "█" * fill + "░" * (30 - fill)
        print(f"  #{r['rank']}  [{bar}]  {r['score']:+.4f}  {r['relevance']}")
        if hybrid:
            print(f"       sem={r['semantic_score']:.4f}  kw={r['keyword_score']:.4f}")
        print(f"       📁  {r['audio_name']}")
        print(f"       ⏱   {r['timestamp_str']}")
        print(f"       📝  {r['text']}")
        if r["ground_truth"]:
            print(f"       ✏️   GT: {r['ground_truth'][:65]}")
        print()

    print(f"╚{SEP}╝\n")
