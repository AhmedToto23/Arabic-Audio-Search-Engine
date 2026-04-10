"""
evaluation.py — Search Quality Evaluation
======================================================
Provides
--------
evaluate_search(queries, top_k, hybrid, verbose)
    Run a batch of queries, measure Top-1 / Top-k accuracy, and
    print a clean summary.

compare_models(queries, model_ids, top_k)
    Encode the SAME segment corpus with multiple embedding models,
    build a temporary FAISS index for each, run all queries, and
    produce a side-by-side accuracy comparison table.

Usage (standalone)
------------------
    python evaluation.py

Usage (from notebook / another script)
---------------------------------------
    from evaluation import evaluate_search, compare_models
    from src.search  import load_artifacts

    load_artifacts()   # must be called first

    results = evaluate_search(
        queries=[
            {"query": "الظلم في القرى",   "expected_keyword": "الظلم"},
            {"query": "التعليم والمدرسة", "expected_keyword": "تعليم"},
        ],
        top_k=5,
    )
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ── Make src/ importable when run directly ────────────────────────────────────
ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search     import load_artifacts, search, is_loaded, _segments, _ground_truth_map
from src.embeddings import encode_corpus, get_embed_model, SUPPORTED_MODELS, DEFAULT_MODEL
from src.utils      import normalise_query


# ── Type aliases ──────────────────────────────────────────────────────────────
QuerySpec = dict   # {"query": str, "expected_keyword": str | None}


# ── Core evaluation function ──────────────────────────────────────────────────

def evaluate_search(
    queries:  list[QuerySpec],
    top_k:    int  = 5,
    hybrid:   bool = True,
    verbose:  bool = True,
) -> dict:
    """
    Evaluate search quality on a list of queries.

    A result is considered a HIT if the expected_keyword appears
    (after normalisation) in any of the top-k segment texts.
    If no expected_keyword is given for a query, that query is skipped
    from accuracy computation but its results are still returned.

    Parameters
    ----------
    queries  : list of dicts with keys:
                 "query"            : str  — the search query
                 "expected_keyword" : str  — Arabic word that must appear
                                            in a correct result (optional)
    top_k    : int  — number of results to retrieve per query.
    hybrid   : bool — use hybrid scoring (default True).
    verbose  : bool — print detailed output (default True).

    Returns
    -------
    dict with keys:
        top1_accuracy   : float  — fraction of queries where rank-1 result is a hit
        topk_accuracy   : float  — fraction of queries where any top-k result is a hit
        n_queries       : int    — total queries run
        n_evaluated     : int    — queries with expected_keyword (used for accuracy)
        avg_top1_score  : float  — mean cosine score of rank-1 results
        avg_latency_ms  : float  — mean search latency in milliseconds
        per_query       : list   — per-query result dicts
    """
    if not is_loaded():
        raise RuntimeError("Call load_artifacts() before evaluate_search().")

    if not queries:
        raise ValueError("queries list must not be empty.")

    top1_hits    = 0
    topk_hits    = 0
    n_evaluated  = 0
    top1_scores  = []
    latencies_ms = []
    per_query    = []

    SEP = "─" * 70

    if verbose:
        print(f"\n{'═'*70}")
        print(f"  SEARCH QUALITY EVALUATION")
        print(f"  Queries: {len(queries)}  |  top_k={top_k}  |  hybrid={hybrid}")
        print(f"{'═'*70}\n")

    for i, spec in enumerate(queries, start=1):
        query    = spec.get("query", "").strip()
        expected = spec.get("expected_keyword", None)

        if not query:
            continue

        # ── Run search and time it ────────────────────────────
        t0      = time.perf_counter()
        results = search(query, top_k=top_k, hybrid=hybrid, verbose=False)
        latency = (time.perf_counter() - t0) * 1000   # ms

        latencies_ms.append(latency)
        top1_score = results[0]["score"] if results else 0.0
        top1_scores.append(top1_score)

        # ── Check hit ─────────────────────────────────────────
        top1_hit = False
        topk_hit = False

        if expected:
            n_evaluated += 1
            norm_exp = normalise_query(expected)
            # Top-1 hit
            if results:
                if norm_exp in results[0].get("text_norm", ""):
                    top1_hit = True
                    top1_hits += 1
            # Top-k hit
            for r in results:
                if norm_exp in r.get("text_norm", ""):
                    topk_hit = True
                    topk_hits += 1
                    break

        per_query.append({
            "query":     query,
            "expected":  expected,
            "top1_hit":  top1_hit,
            "topk_hit":  topk_hit,
            "top1_score": round(top1_score, 4),
            "latency_ms": round(latency, 1),
            "results":    results,
        })

        # ── Verbose output ────────────────────────────────────
        if verbose:
            hit_icon = "✅" if topk_hit else ("➖" if not expected else "❌")
            print(f"  [{i:02d}] {hit_icon}  Query: {query}")
            if expected:
                print(f"        Expected keyword: «{expected}»  |  "
                      f"Top-1 hit: {top1_hit}  |  Top-{top_k} hit: {topk_hit}")
            print(f"        Top-1 score: {top1_score:.4f}  |  Latency: {latency:.1f}ms")

            for r in results[:3]:   # show first 3 results
                kw_col = f"  kw={r['keyword_score']:.3f}" if hybrid else ""
                print(f"         #{r['rank']}  {r['score']:.4f}{kw_col}  "
                      f"{r['audio_name']}  [{r['timestamp_str']}]")
                print(f"              {r['text'][:65]}")
            print()

    # ── Compute summary metrics ───────────────────────────────
    top1_acc   = top1_hits / n_evaluated if n_evaluated else float("nan")
    topk_acc   = topk_hits / n_evaluated if n_evaluated else float("nan")
    avg_score  = float(np.mean(top1_scores)) if top1_scores else float("nan")
    avg_lat    = float(np.mean(latencies_ms)) if latencies_ms else float("nan")

    summary = {
        "top1_accuracy":  round(top1_acc,  4),
        "topk_accuracy":  round(topk_acc,  4),
        "n_queries":      len(queries),
        "n_evaluated":    n_evaluated,
        "avg_top1_score": round(avg_score, 4),
        "avg_latency_ms": round(avg_lat,   1),
        "per_query":      per_query,
    }

    if verbose:
        _print_summary(summary, top_k)

    return summary


def _print_summary(summary: dict, top_k: int) -> None:
    """Print a formatted evaluation summary box."""
    SEP = "═" * 70
    print(f"\n╔{SEP}╗")
    print(f"║  EVALUATION SUMMARY{' '*50}  ║")
    print(f"╠{SEP}╣")
    print(f"║  Queries run      : {summary['n_queries']:<48}  ║")
    print(f"║  Queries evaluated: {summary['n_evaluated']:<48}  ║")

    def pct(v):
        return f"{v*100:.1f}%" if v == v else "N/A (no expected_keyword set)"

    print(f"║  Top-1  Accuracy  : {pct(summary['top1_accuracy']):<48}  ║")
    print(f"║  Top-{top_k} Accuracy  : {pct(summary['topk_accuracy']):<48}  ║")
    print(f"║  Avg Top-1 Score  : {summary['avg_top1_score']:<48}  ║")
    print(f"║  Avg Latency      : {summary['avg_latency_ms']:.1f} ms{'':<43}  ║")
    print(f"╚{SEP}╝\n")


# ── Model comparison function ─────────────────────────────────────────────────

def compare_models(
    queries:   list[QuerySpec],
    model_ids: Optional[list[str]] = None,
    top_k:     int = 5,
    hybrid:    bool = False,
) -> dict:
    """
    Compare search quality across multiple embedding models.

    For each model:
      1. Re-encode all stored segments with that model.
      2. Build a temporary FAISS IndexFlatIP.
      3. Run all queries and compute accuracy + avg score.

    Parameters
    ----------
    queries   : Same format as evaluate_search().
    model_ids : List of HuggingFace model IDs to compare.
                Defaults to all SUPPORTED_MODELS.
    top_k     : Results per query.
    hybrid    : Whether to apply hybrid scoring during comparison.

    Returns
    -------
    dict — {model_id: evaluation_summary_dict}

    Notes
    -----
    This function temporarily swaps the global FAISS index so search()
    uses the re-encoded index.  The original index is restored afterwards.
    """
    import faiss
    from src import search as _search_module   # access module globals

    if not is_loaded():
        raise RuntimeError("Call load_artifacts() before compare_models().")

    if model_ids is None:
        model_ids = list(SUPPORTED_MODELS.keys())

    # Collect segment texts for re-encoding
    seg_texts  = [s.get("text_norm") or s.get("text", "") for s in _segments]
    results_by_model: dict[str, dict] = {}

    # Save original index
    _orig_index = _search_module._faiss_index

    SEP = "=" * 70
    print(f"\n{SEP}")
    print(f"  MODEL COMPARISON  |  {len(model_ids)} models  |  {len(queries)} queries")
    print(f"{SEP}\n")

    for mid in model_ids:
        info = SUPPORTED_MODELS.get(mid, {"label": mid})
        print(f"🔄  Loading model: {info.get('label', mid)} …")

        try:
            model    = get_embed_model(mid)
            dim      = model.get_sentence_embedding_dimension()

            # Re-encode corpus
            vecs = encode_corpus(
                seg_texts,
                model_id=mid,
                batch_size=32,
                show_progress=False,
            )

            # Build temporary FAISS index
            tmp_index = faiss.IndexFlatIP(dim)
            tmp_index.add(vecs)

            # Swap in temporary index
            _search_module._faiss_index = tmp_index

            # Override encode_query to use this model
            import src.embeddings as _emb
            _emb._active_model_id = mid

            # Evaluate
            print(f"   Running {len(queries)} queries …")
            eval_result = evaluate_search(
                queries, top_k=top_k, hybrid=hybrid, verbose=False
            )
            eval_result["model_id"]    = mid
            eval_result["model_label"] = info.get("label", mid)
            eval_result["embed_dim"]   = dim

            results_by_model[mid] = eval_result

            print(f"   ✅  Top-1: {eval_result['top1_accuracy']*100:.1f}%  "
                  f"Top-{top_k}: {eval_result['topk_accuracy']*100:.1f}%  "
                  f"Avg score: {eval_result['avg_top1_score']:.4f}\n")

        except Exception as exc:
            print(f"   ❌  Failed: {exc}\n")
            results_by_model[mid] = {"error": str(exc)}
        finally:
            # Always restore original index
            _search_module._faiss_index = _orig_index
            import src.embeddings as _emb
            _emb._active_model_id = DEFAULT_MODEL

    # ── Print comparison table ────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  {'Model':<42} {'Top-1':>6} {'Top-k':>6} {'AvgScore':>9} {'Dim':>5}")
    print(f"{'─'*70}")
    for mid, res in results_by_model.items():
        if "error" in res:
            label = SUPPORTED_MODELS.get(mid, {}).get("label", mid)
            print(f"  {label:<42} {'ERROR':>6}")
            continue
        label = res.get("model_label", mid)[:42]
        t1    = f"{res['top1_accuracy']*100:.1f}%" if res['n_evaluated'] else "N/A"
        tk    = f"{res['topk_accuracy']*100:.1f}%" if res['n_evaluated'] else "N/A"
        sc    = f"{res['avg_top1_score']:.4f}"
        dim   = str(res.get("embed_dim", "?"))
        print(f"  {label:<42} {t1:>6} {tk:>6} {sc:>9} {dim:>5}")
    print(f"{'─'*70}\n")

    return results_by_model


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Arabic Audio Search Engine")
    parser.add_argument("--index",    default="data/faiss.index",  help="FAISS index path")
    parser.add_argument("--segments", default="data/segments.pkl", help="Segments pickle path")
    parser.add_argument("--meta",     default="data/metadata.json",help="Metadata JSON path")
    parser.add_argument("--top-k",    type=int, default=5,         help="Results per query")
    parser.add_argument("--no-hybrid",action="store_true",         help="Disable hybrid scoring")
    parser.add_argument("--compare",  action="store_true",         help="Run model comparison")
    args = parser.parse_args()

    # Load artifacts
    load_artifacts(
        index_path    = args.index,
        segments_path = args.segments,
        meta_path     = args.meta,
    )

    # ── Built-in Arabic test queries ──────────────────────────
    TEST_QUERIES: list[QuerySpec] = [
        {"query": "الظلم في القرى",          "expected_keyword": "الظلم"},
        {"query": "التعليم والمدرسة",         "expected_keyword": "تعليم"},
        {"query": "الصداقة والمحبة والناس",   "expected_keyword": "صداقه"},
        {"query": "الاقتصاد والتجارة",        "expected_keyword": "تجاره"},
        {"query": "الطيور والأشجار والطبيعة", "expected_keyword": "طيور"},
        # Queries without expected keyword — measured on score only
        {"query": "المجتمع العربي"},
        {"query": "family and children"},     # cross-lingual
    ]

    hybrid = not args.no_hybrid

    print("\n" + "=" * 70)
    print("SEARCH QUALITY EVALUATION")
    print("=" * 70)

    # Main evaluation
    summary = evaluate_search(TEST_QUERIES, top_k=args.top_k, hybrid=hybrid)

    # Optional model comparison
    if args.compare:
        compare_models(TEST_QUERIES, top_k=args.top_k, hybrid=False)
