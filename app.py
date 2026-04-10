from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import streamlit as st

# ── Make src/ importable regardless of cwd ────────────────────────────────────
ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search      import load_artifacts, search, is_loaded, get_index_size, _segments
from src.embeddings  import get_embed_model, EMBED_MODEL_ID, SUPPORTED_MODELS, get_model_info
from src.utils       import normalise_query, score_to_label
from src.audio_utils import (
    transcribe_audio, load_whisper_model, is_whisper_loaded, WHISPER_MODEL_ID,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR      = ROOT / "data"
INDEX_PATH    = DATA_DIR / "faiss.index"
SEGMENTS_PATH = DATA_DIR / "segments.pkl"
META_PATH     = DATA_DIR / "metadata.json"

# ── Predefined evaluation queries ───────────────────────────────────
EVAL_QUERIES = [
    {"query": "وما كان ربك",              "expected_keyword": "ربك"},
    {"query": "لمن هذا الكتاب",            "expected_keyword": "كتاب"},
    {"query": "انه خطير للغاية",           "expected_keyword": "خطير"},
    {"query": "للطيور أعشاش وللناس الصداقات", "expected_keyword": "طيور"},
    {"query": "الظلم الاجتماعي",           "expected_keyword": "ظلم"},
]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Arabic Audio Search Engine",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"]          { background: #161b27; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #1a1f2e;
    border: 1px solid #2a3050;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="stMetricValue"] { font-size: 2rem !important; }

/* ── Result card ── */
.r-card {
    background: #1a1f2e; border: 1px solid #2a3050;
    border-radius: 12px; padding: 20px 24px 14px 24px;
    margin-bottom: 6px;
}
.r-header {
    display:flex; align-items:center;
    gap:10px; margin-bottom:10px; flex-wrap:wrap;
}
.r-rank {
    background:#4a6fa5; color:#fff; font-weight:700;
    font-size:0.8rem; border-radius:50%;
    width:26px; height:26px;
    display:flex; align-items:center; justify-content:center; flex-shrink:0;
}
.r-file  { color:#6c7a9c; font-size:0.82rem; font-family:monospace; }
.r-rel   { font-size:0.85rem; font-weight:600; }
.sbar-wrap { margin:2px 0 12px 0; }
.sbar-bg   { background:#2a3050; border-radius:6px; height:7px; width:100%; }
.sbar-fill { border-radius:6px; height:7px;
             background:linear-gradient(90deg,#4a6fa5,#56b4d3); }
.r-text {
    direction:rtl; text-align:right;
    font-size:1.2rem; font-weight:600; color:#dde3f8;
    line-height:1.9; padding:4px 0 10px 0;
    font-family:'Noto Naskh Arabic','Amiri',serif;
}
mark {
    background:#f0c040; color:#12111a;
    border-radius:3px; padding:0 3px; font-weight:700;
}
.r-meta { display:flex; gap:18px; flex-wrap:wrap;
          font-size:0.8rem; color:#7a88aa; margin-top:4px; }
.r-gt   { direction:rtl; text-align:right; color:#6c7a9c;
          font-size:0.88rem; margin-top:6px; font-style:italic; }
.r-divider { border:none; border-top:1px solid #1e2438; margin:4px 0 14px 0; }

/* ── Pipeline box ── */
.pipeline-box {
    background:#111827; border:1px solid #2a4070;
    border-radius:12px; padding:24px 28px;
    font-family:monospace; font-size:0.92rem;
    color:#a8c0f0; line-height:2.2;
}
.pipeline-step {
    display:flex; align-items:center; gap:14px;
    padding:6px 0;
}
.p-icon  { font-size:1.3rem; width:32px; text-align:center; flex-shrink:0; }
.p-label { color:#dde3f8; font-weight:600; font-size:1rem; }
.p-note  { color:#5a6a8a; font-size:0.82rem; margin-left:6px; }
.p-arrow { color:#2a4070; font-size:1.2rem; margin-left:32px; }

/* ── Info card ── */
.info-card {
    background:#1a1f2e; border:1px solid #2a3050;
    border-radius:10px; padding:16px 20px; margin-bottom:10px;
}
.info-card h4 { color:#7eb8f7; margin:0 0 8px 0; font-size:1rem; }
.info-card p  { color:#9099b7; margin:0; font-size:0.88rem; line-height:1.6; }

/* ── Eval query row ── */
.eq-row {
    background:#13182a; border:1px solid #222a42;
    border-radius:10px; padding:14px 18px; margin-bottom:8px;
}

/* ── Voice banner ── */
.voice-banner {
    background:linear-gradient(135deg,#1a2540,#0d1b35);
    border:1px solid #2a4070; border-radius:14px;
    padding:22px 28px; margin-bottom:18px; text-align:center;
}
.voice-banner h3 { color:#7eb8f7; margin:0 0 6px 0; }
.voice-banner p  { color:#6c7a9c; margin:0; font-size:0.9rem; }

/* ── Transcript box ── */
.transcript-box {
    background:#111827; border:1px solid #2a4070;
    border-left:4px solid #4a8fe8; border-radius:10px;
    padding:16px 20px; margin:14px 0;
    direction:rtl; text-align:right;
    font-size:1.3rem; font-weight:600; color:#c8d8f8;
    font-family:'Noto Naskh Arabic','Amiri',serif; line-height:2;
}
.transcript-label {
    font-size:0.78rem; color:#4a8fe8;
    font-weight:700; letter-spacing:0.08em;
    text-transform:uppercase; margin-bottom:6px;
}

/* ── Phase timeline ── */
.phase-row {
    display:flex; align-items:flex-start; gap:16px;
    padding:10px 0; border-bottom:1px solid #1e2438;
}
.phase-num {
    background:#4a6fa5; color:#fff;
    font-weight:700; font-size:0.78rem;
    border-radius:6px; padding:3px 9px;
    flex-shrink:0; margin-top:2px;
}
.phase-title { color:#dde3f8; font-weight:600; font-size:0.95rem; }
.phase-desc  { color:#6c7a9c; font-size:0.83rem; margin-top:2px; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# SHARED: Result card renderer
# ═════════════════════════════════════════════════════════════════════════════

def _highlight(text: str, query: str) -> str:
    if not text or not query:
        return text
    result = text
    for tok in query.split():
        norm = normalise_query(tok)
        if not norm:
            continue
        try:
            result = re.sub(
                r"(" + re.escape(norm) + r")",
                r"<mark>\1</mark>",
                normalise_query(result),
                flags=re.UNICODE,
            )
        except re.error:
            pass
    return result


def _render_card(r: dict, query: str, show_gt: bool) -> None:
    score    = r["score"]
    bar_pct  = int(max(0.0, min(1.0, score)) * 100)
    text_hl  = _highlight(r.get("text", ""), query)
    rel_color = {"🟢": "#56d364", "🟡": "#e3b341", "🟠": "#d29922", "🔴": "#f85149"}
    dot_color = next((v for k, v in rel_color.items() if k in r.get("relevance", "")), "#888")
    rel_label = r.get("relevance", "").split(" ", 1)[-1]
    hybrid_row = ""
    if "semantic_score" in r and "keyword_score" in r:
        hybrid_row = (
            f'<span style="font-size:0.75rem;color:#555f7a;margin-left:8px;">'
            f'sem={r["semantic_score"]:.3f} | kw={r["keyword_score"]:.3f}</span>'
        )
    card = f"""
<div class="r-card">
  <div class="r-header">
    <div class="r-rank">#{r['rank']}</div>
    <span style="width:10px;height:10px;border-radius:50%;background:{dot_color};
                 display:inline-block;flex-shrink:0;"></span>
    <span class="r-rel" style="color:{dot_color};">{rel_label}</span>
    <span class="r-file">{r.get('audio_name','')}</span>
    {hybrid_row}
  </div>
  <div class="sbar-wrap">
    <div class="sbar-bg"><div class="sbar-fill" style="width:{bar_pct}%;"></div></div>
  </div>
  <div class="r-text">{text_hl}</div>
  <div class="r-meta">
    <span>📊 Score: <strong>{score:.4f}</strong></span>
    <span>⏱ {r.get('timestamp_str','')}</span>
  </div>
</div>"""
    st.markdown(card, unsafe_allow_html=True)
    audio_path = Path(r.get("audio_path", ""))
    if audio_path.exists():
        with open(audio_path, "rb") as af:
            st.audio(af.read(), format="audio/wav", start_time=int(r.get("start", 0)))
    else:
        st.caption(f"⚠️ Audio not found: `{r.get('audio_name','')}`")
    if show_gt and r.get("ground_truth"):
        st.markdown(
            f'<div class="r-gt">✏️ Ground truth: {r["ground_truth"]}</div>',
            unsafe_allow_html=True,
        )
    st.markdown('<hr class="r-divider">', unsafe_allow_html=True)


def _show_results(results: list, query: str, top_k: int,
                  min_score: float, show_gt: bool) -> None:
    filtered = [r for r in results if r["score"] >= min_score]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Results found", len(filtered))
    m2.metric("Requested", top_k)
    if filtered:
        m3.metric("Best score",  f"{filtered[0]['score']:.4f}")
        m4.metric("Relevance",   filtered[0].get("relevance", ""))
    st.divider()
    if not filtered:
        st.info("No results met the minimum similarity threshold.")
    else:
        for r in filtered:
            _render_card(r, query, show_gt)


# ═════════════════════════════════════════════════════════════════════════════
# CACHED LOADERS
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="⏳ Loading FAISS index…")
def _load_index():
    load_artifacts(
        index_path    = INDEX_PATH,
        segments_path = SEGMENTS_PATH,
        meta_path     = META_PATH if META_PATH.exists() else None,
    )
    return get_index_size()


@st.cache_resource(show_spinner="⏳ Loading embedding model…")
def _load_embed_model():
    return get_embed_model()


@st.cache_resource(show_spinner="⏳ Loading Whisper (first run ~1.5 GB)…")
def _load_whisper():
    return load_whisper_model(WHISPER_MODEL_ID)


@st.cache_data(show_spinner="📊 Running evaluation queries…")
def _run_evaluation(top_k: int = 5, hybrid: bool = True) -> dict:
    """
    Run all EVAL_QUERIES and return accuracy + timing stats.
    Cached so it only re-runs when top_k or hybrid changes.
    """
    if not is_loaded():
        return {}

    top1_hits    = 0
    topk_hits    = 0
    n_evaluated  = 0
    latencies    = []
    scores       = []
    per_query    = []

    for spec in EVAL_QUERIES:
        query    = spec["query"]
        expected = spec.get("expected_keyword", "")

        t0      = time.perf_counter()
        try:
            results = search(query, top_k=top_k, hybrid=hybrid, verbose=False)
        except Exception:
            results = []
        latency = (time.perf_counter() - t0) * 1000

        latencies.append(round(latency, 1))
        top1_score = results[0]["score"] if results else 0.0
        scores.append(top1_score)

        top1_hit = False
        topk_hit = False

        if expected and results:
            n_evaluated += 1
            norm_exp = normalise_query(expected)
            if norm_exp in results[0].get("text_norm", ""):
                top1_hit = True
                top1_hits += 1
            for r in results:
                if norm_exp in r.get("text_norm", ""):
                    topk_hit = True
                    topk_hits += 1
                    break

        per_query.append({
            "query":      query,
            "expected":   expected,
            "top1_hit":   top1_hit,
            "topk_hit":   topk_hit,
            "top1_score": round(top1_score, 4),
            "latency_ms": round(latency, 1),
            "results":    results,
        })

    import numpy as np
    return {
        "top1_acc":      round(top1_hits / n_evaluated, 4) if n_evaluated else None,
        "topk_acc":      round(topk_hits / n_evaluated, 4) if n_evaluated else None,
        "avg_latency":   round(float(np.mean(latencies)), 1) if latencies else 0,
        "avg_score":     round(float(np.mean(scores)),    4) if scores    else 0,
        "n_evaluated":   n_evaluated,
        "latencies":     latencies,
        "scores":        scores,
        "per_query":     per_query,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:8px 0 4px;font-size:2.5rem;'>🎧</div>",
        unsafe_allow_html=True,
    )
    st.title("⚙️ Settings")
    st.divider()

    top_k     = st.slider("Number of results", 1, 10, 5)
    show_gt   = st.toggle("Show ground-truth sentence", value=False)
    min_score = st.slider("Minimum similarity score", 0.0, 1.0, 0.0, 0.05)
    hybrid    = st.toggle("Hybrid search", value=True,
                          help="Blends semantic + keyword scores.")

    st.divider()
    st.markdown("🧠 **Embedding model**")
    st.caption(f"`{EMBED_MODEL_ID}`")
    st.markdown("🎙️ **ASR model**")
    st.caption(f"`{WHISPER_MODEL_ID}`")
    st.divider()

    _index_ok   = False
    _whisper_ok = False
    _n_segments = 0

    try:
        _n_segments = _load_index()
        _load_embed_model()
        st.markdown(f"✅ **Index ready — {_n_segments:,} segments**")
        _index_ok = True
    except FileNotFoundError as e:
        st.markdown("❌ **Index not found**")
        st.error(str(e))
    except Exception as e:
        st.markdown("❌ **Index load failed**")
        st.error(str(e))

    try:
        _load_whisper()
        st.markdown("✅ **Whisper ready**")
        _whisper_ok = True
    except Exception as e:
        st.markdown("⚠️ **Whisper not loaded**")
        st.warning(str(e))

    st.divider()
    st.caption("Arabic Audio Search Engine ·")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN TITLE
# ═════════════════════════════════════════════════════════════════════════════

st.title("Arabic Audio Search Engine 🎧")
st.markdown(
    "Semantic search over transcribed Arabic audio — "
    "type or speak a query to find matching audio segments with timestamps."
)
st.divider()

# ── Four tabs ─────────────────────────────────────────────────────────────────
tab_text, tab_voice, tab_eval, tab_system = st.tabs([
    "⌨️  Text Search",
    "🎙️  Voice Search",
    "📊  Evaluation Dashboard",
    "🧠  System Overview",
])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — TEXT SEARCH
# ═════════════════════════════════════════════════════════════════════════════

with tab_text:

    c1, c2 = st.columns([5, 1])
    with c1:
        typed_query = st.text_input(
            "text_q", placeholder="مثال: الظلم في القرى  |  Example: education",
            label_visibility="collapsed", key="text_query_input",
        )
    with c2:
        do_search = st.button("Search", use_container_width=True,
                              type="primary", key="text_search_btn")

    st.markdown("**Quick examples:**")
    ex_cols  = st.columns(4)
    examples = ["الظلم في القرى", "التعليم والمدرسة", "الصداقة والمحبة", "الاقتصاد والتجارة"]
    clicked  = None
    for col, ex in zip(ex_cols, examples):
        if col.button(ex, key=f"ex_{ex}"):
            clicked = ex

    active_text_query = clicked or (typed_query.strip() if (do_search or typed_query) else "")

    if active_text_query:
        if not _index_ok:
            st.error("Index not ready. Copy artifacts to project/data/ first.")
        else:
            with st.spinner("🔍 Searching…"):
                try:
                    results = search(active_text_query, top_k=top_k,
                                     hybrid=hybrid, verbose=False)
                except Exception as exc:
                    st.error(f"Search error: {exc}")
                    results = []
            st.markdown(f"### Results for: `{active_text_query}`")
            _show_results(results, active_text_query, top_k, min_score, show_gt)
    else:
        st.markdown(
            "<div style='text-align:center;padding:60px 0;color:#4a5270;'>"
            "<div style='font-size:3.5rem;'>⌨️</div>"
            "<div style='font-size:1.1rem;margin-top:12px;'>"
            "Type a query above and press <strong style='color:#6c7fff;'>Search</strong>"
            "</div></div>",
            unsafe_allow_html=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — VOICE SEARCH
# ═════════════════════════════════════════════════════════════════════════════

with tab_voice:

    st.markdown("""
    <div class="voice-banner">
      <h3>🎙️ Voice Search</h3>
      <p>Record your query in Arabic — Whisper will transcribe it and search automatically.</p>
    </div>""", unsafe_allow_html=True)

    if not _whisper_ok:
        st.warning("⚠️ Whisper not loaded — use Text Search tab instead.")
    elif not _index_ok:
        st.error("Index not ready. Copy artifacts to project/data/.")
    else:
        with st.expander("ℹ️ How to use voice search", expanded=False):
            st.markdown("""
            1. Click **▶ Start recording** below and speak clearly in Arabic
            2. Click **⏹ Stop** when done
            3. Whisper transcribes your speech (~5–15 s on CPU)
            4. Edit the text if needed, then search
            """)

        st.markdown("#### 🎤 Record your query")
        audio_value = st.audio_input(
            label="Click to start recording",
            key="voice_recorder",
            label_visibility="collapsed",
        )

        if audio_value is not None:
            audio_bytes = audio_value.read()
            st.markdown("**🔁 Your recording:**")
            st.audio(audio_bytes, format="audio/wav")

            transcribed_text = ""
            transcription_ok = False

            with st.spinner("🎙️ Transcribing with Whisper…"):
                try:
                    transcribed_text = transcribe_audio(audio_bytes, language="arabic")
                    transcription_ok = True
                except ValueError as e:
                    st.warning(f"⚠️ Recording issue: {e}")
                except Exception as e:
                    st.error(f"❌ Transcription failed: {e}")

            if transcription_ok and transcribed_text:
                st.markdown(
                    f'<div class="transcript-label">📝 RECOGNISED SPEECH</div>'
                    f'<div class="transcript-box">{transcribed_text}</div>',
                    unsafe_allow_html=True,
                )
                edited_query = st.text_input(
                    "✏️ Edit if needed:",
                    value=transcribed_text, key="voice_edited_query",
                )
                col_s, col_c = st.columns([3, 1])
                with col_s:
                    voice_btn = st.button(
                        f"🔍 Search for: \"{edited_query[:40]}{'…' if len(edited_query)>40 else ''}\"",
                        type="primary", use_container_width=True, key="voice_search_btn",
                    )
                with col_c:
                    if st.button("🗑️ Clear", use_container_width=True, key="voice_clear_btn"):
                        st.rerun()

                if voice_btn or transcription_ok:
                    final_q = (edited_query or transcribed_text).strip()
                    if final_q:
                        st.divider()
                        st.markdown(f"### Results for: `{final_q}`")
                        with st.spinner("🔍 Searching…"):
                            try:
                                results = search(final_q, top_k=top_k,
                                                 hybrid=hybrid, verbose=False)
                            except Exception as exc:
                                st.error(f"Search error: {exc}")
                                results = []
                        _show_results(results, final_q, top_k, min_score, show_gt)
            elif transcription_ok:
                st.warning("⚠️ Whisper returned empty text. Please try speaking again.")
        else:
            st.markdown(
                "<div style='text-align:center;padding:50px 0;color:#4a5270;'>"
                "<div style='font-size:4rem;'>🎙️</div>"
                "<div style='font-size:1.1rem;margin-top:14px;'>Click <strong "
                "style='color:#4a8fe8;'>Start recording</strong> above and speak your query."
                "</div></div>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — EVALUATION DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

with tab_eval:

    st.markdown("## 📊 Evaluation Dashboard")
    st.markdown(
        "Live performance metrics computed by running predefined Arabic test queries "
        "against the FAISS index. Results update automatically."
    )
    st.divider()

    if not _index_ok:
        st.error("Index not ready — metrics cannot be computed.")
    else:

        # ── Run evaluation (cached) ───────────────────────────
        eval_data = _run_evaluation(top_k=top_k, hybrid=hybrid)

        # ── Section 1: Key metrics ────────────────────────────
        st.markdown("### 🎯 Accuracy Metrics")

        m1, m2, m3, m4 = st.columns(4)

        if eval_data.get("top1_acc") is not None:
            m1.metric(
                "Top-1 Accuracy",
                f"{eval_data['top1_acc']*100:.1f}%",
                help="Fraction of queries where the best result contains the expected keyword.",
            )
            m2.metric(
                f"Top-{top_k} Accuracy",
                f"{eval_data['topk_acc']*100:.1f}%",
                help=f"Fraction of queries where any of the top-{top_k} results is a hit.",
            )
        else:
            m1.metric("Top-1 Accuracy", "N/A")
            m2.metric(f"Top-{top_k} Accuracy", "N/A")

        m3.metric(
            "Avg Top-1 Score",
            f"{eval_data.get('avg_score', 0):.4f}",
            help="Mean cosine similarity of the best result across all queries.",
        )
        m4.metric(
            "Avg Latency",
            f"{eval_data.get('avg_latency', 0):.1f} ms",
            help="Mean wall-clock time per search query (includes encoding + FAISS lookup).",
        )

        st.divider()

        # ── Section 2: Per-query results table ───────────────
        st.markdown("### 🧪 Per-Query Results")
        st.caption(
            "Click any query button to see its full search results below the table."
        )

        per_q = eval_data.get("per_query", [])
        selected_eq = st.session_state.get("selected_eq", None)

        for i, pq in enumerate(per_q):
            hit_icon = "✅" if pq["topk_hit"] else ("➖" if not pq["expected"] else "❌")

            col_a, col_b, col_c, col_d, col_e = st.columns([3, 1, 1, 1, 1.5])

            with col_a:
                st.markdown(
                    f'<div style="direction:rtl;text-align:right;padding:6px 0;'
                    f'font-size:1rem;color:#dde3f8;">{pq["query"]}</div>',
                    unsafe_allow_html=True,
                )
            col_b.markdown(
                f"<div style='padding:9px 0;color:#9099b7;font-size:0.85rem;'>"
                f"{hit_icon} {'Hit' if pq['topk_hit'] else 'Miss'}</div>",
                unsafe_allow_html=True,
            )
            col_c.markdown(
                f"<div style='padding:9px 0;color:#9099b7;font-size:0.85rem;'>"
                f"Score: {pq['top1_score']:.3f}</div>",
                unsafe_allow_html=True,
            )
            col_d.markdown(
                f"<div style='padding:9px 0;color:#9099b7;font-size:0.85rem;'>"
                f"{pq['latency_ms']} ms</div>",
                unsafe_allow_html=True,
            )
            with col_e:
                if st.button(f"View results", key=f"eq_view_{i}"):
                    st.session_state["selected_eq"] = i

            st.markdown(
                "<hr style='border:none;border-top:1px solid #1e2438;margin:2px 0;'>",
                unsafe_allow_html=True,
            )

        st.divider()

        # ── Section 3: Charts ─────────────────────────────────
        st.markdown("### 📈 Score & Latency Charts")

        import numpy as np

        queries_short = [q["query"][:20] + "…" if len(q["query"]) > 20
                         else q["query"] for q in per_q]
        scores_arr    = eval_data.get("scores", [])
        latency_arr   = eval_data.get("latencies", [])

        if scores_arr:
            import pandas as pd

            chart_df = pd.DataFrame({
                "Query":      queries_short,
                "Top-1 Score": scores_arr,
                "Latency (ms)": latency_arr,
            })

            ch1, ch2 = st.columns(2)

            with ch1:
                st.markdown("**Top-1 Similarity Score per Query**")
                st.bar_chart(
                    chart_df.set_index("Query")["Top-1 Score"],
                    use_container_width=True,
                    color="#4a8fe8",
                    height=280,
                )
                st.caption("Higher = more relevant best result")

            with ch2:
                st.markdown("**Search Latency per Query (ms)**")
                st.bar_chart(
                    chart_df.set_index("Query")["Latency (ms)"],
                    use_container_width=True,
                    color="#56b4d3",
                    height=280,
                )
                st.caption("Time from query input to ranked results")

        st.divider()

        # ── Section 4: Drill-down result viewer ───────────────
        sel_idx = st.session_state.get("selected_eq", None)
        if sel_idx is not None and sel_idx < len(per_q):
            pq_sel = per_q[sel_idx]
            st.markdown(f"### 🔎 Results for: `{pq_sel['query']}`")

            if pq_sel["results"]:
                _show_results(pq_sel["results"], pq_sel["query"],
                              top_k, min_score=0.0, show_gt=show_gt)
            else:
                st.info("No results were returned for this query.")

        # ── Section 5: Score interpretation guide ─────────────
        st.divider()
        st.markdown("### 📖 Score Interpretation")
        interp_cols = st.columns(4)
        for col, (label, color, rng) in zip(interp_cols, [
            ("🟢 High",     "#1a3a2a", "0.75 – 1.00"),
            ("🟡 Moderate", "#3a3010", "0.55 – 0.75"),
            ("🟠 Low",      "#3a2010", "0.35 – 0.55"),
            ("🔴 Weak",     "#3a1a1a", "0.00 – 0.35"),
        ]):
            col.markdown(
                f"<div style='background:{color};border-radius:8px;"
                f"padding:12px 14px;text-align:center;'>"
                f"<div style='font-size:1.1rem;font-weight:700;color:#dde3f8;'>{label}</div>"
                f"<div style='color:#9099b7;font-size:0.85rem;margin-top:4px;'>{rng}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — SYSTEM OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════

with tab_system:

    st.markdown("## 🧠 System Overview")
    st.markdown(
        "Technical architecture, performance statistics, and project timeline "
        "for the Arabic Audio Search Engine."
    )
    st.divider()

    # ── Section 1: Pipeline diagram ───────────────────────────
    st.markdown("### 🔄 System Pipeline")

    pipeline_steps = [
        ("🎙️",  "Audio Input",        "User-uploaded WAV or Common Voice corpus"),
        ("⚙️",  "Preprocessing",      "Mono · 16 kHz · soundfile + librosa"),
        ("🤖",  "Whisper ASR",         f"openai/whisper-large-v3-turbo · Arabic forced"),
        ("📝",  "Text Normalisation",  "Remove tashkeel · unify alef/ya/ha/waw · collapse repeats"),
        ("🔢",  "Embedding",           f"{EMBED_MODEL_ID} · 384-dim · L2 normalised"),
        ("🗄️",  "FAISS Indexing",      "IndexFlatIP (cosine) · in-memory · instant reload"),
        ("🔍",  "Hybrid Search",       "Semantic (70%) + Keyword overlap (30%)"),
        ("🎯",  "Ranked Results",      "Top-k segments · timestamp · audio player"),
    ]

    html_steps = ""
    for i, (icon, label, note) in enumerate(pipeline_steps):
        html_steps += f"""
        <div class="pipeline-step">
          <span class="p-icon">{icon}</span>
          <div>
            <span class="p-label">{label}</span>
            <span class="p-note">— {note}</span>
          </div>
        </div>"""
        if i < len(pipeline_steps) - 1:
            html_steps += '<div class="p-arrow">↓</div>'

    st.markdown(
        f'<div class="pipeline-box">{html_steps}</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Section 2: Performance insights ──────────────────────
    st.markdown("### ⚡ Performance Insights")

    # Gather runtime stats
    n_segments    = _n_segments
    n_audio_files = len(set(s.get("audio", "") for s in (_segments or [])))
    try:
        m_info   = get_model_info(EMBED_MODEL_ID)
        emb_dim  = m_info.get("dim", 384)
        emb_size = m_info.get("size_mb", "~470")
    except Exception:
        emb_dim  = 384
        emb_size = "~470"

    pi1, pi2, pi3, pi4 = st.columns(4)
    pi1.metric("Indexed Segments",   f"{n_segments:,}",
               help="Total audio segments stored in FAISS index.")
    pi2.metric("Audio Files",         f"{n_audio_files:,}",
               help="Unique audio files transcribed and indexed.")
    pi3.metric("Embedding Dimension", str(emb_dim),
               help="Dimensionality of each semantic vector.")
    pi4.metric("Model Size",          f"~{emb_size} MB",
               help="Approximate download size for the embedding model.")

    st.divider()

    # ── Section 3: Model cards ────────────────────────────────
    st.markdown("### 🤖 Model Cards")

    mc1, mc2 = st.columns(2)

    with mc1:
        st.markdown("""
<div class="info-card">
  <h4>🎙️ ASR Model — Whisper large-v3-turbo</h4>
  <p>
    <strong>Developer:</strong> OpenAI<br>
    <strong>Task:</strong> Automatic Speech Recognition<br>
    <strong>Languages:</strong> 99+ languages including Arabic<br>
    <strong>Approach:</strong> Encoder-decoder transformer trained on 680K hours<br>
    <strong>Arabic forcing:</strong> Decoder prompt locked to Arabic tokens<br>
    <strong>Timestamps:</strong> Chunk-level (30 s windows)<br>
    <strong>No fine-tuning:</strong> Used as-is (zero-shot)
  </p>
</div>""", unsafe_allow_html=True)

    with mc2:
        st.markdown(f"""
<div class="info-card">
  <h4>🔢 Embedding Model — MiniLM-L12 Multilingual</h4>
  <p>
    <strong>Model ID:</strong> {EMBED_MODEL_ID}<br>
    <strong>Developer:</strong> UKP Lab / sentence-transformers<br>
    <strong>Embedding dim:</strong> {emb_dim}<br>
    <strong>Languages:</strong> 50+ including Arabic<br>
    <strong>Training:</strong> Paraphrase data in 50 languages<br>
    <strong>Normalisation:</strong> L2 → cosine = dot product<br>
    <strong>No fine-tuning:</strong> Used as-is (zero-shot)
  </p>
</div>""", unsafe_allow_html=True)

    st.divider()

    # ── Section 4: Phase timeline ─────────────────────────────
    st.markdown("### 📅 Project Timeline")

    phases = [
        ("1", "Audio Preprocessing",
         "Load Common Voice Arabic · convert to 16 kHz mono WAV · build manifests"),
        ("2", "ASR Transcription",
         "Whisper large-v3-turbo · forced Arabic · chunk-level timestamps · JSON output"),
        ("3", "Embeddings + FAISS",
         "MiniLM multilingual · L2-normalise · IndexFlatIP · pickle segment metadata"),
        ("4", "Semantic Search",
         "search(query, top_k) · normalise query · encode · FAISS lookup · ranked dicts"),
        ("5", "Streamlit App",
         "Modular src/ package · search.py · embeddings.py · utils.py · Dark UI"),
        ("6", "Search Quality",
         "Enhanced normalisation (10 rules) · hybrid scoring · evaluate_search()"),
        ("7", "Voice Search",
         "st.audio_input() · audio_utils.py · transcribe_audio() · editable transcript"),
        ("8", "Evaluation Dashboard",
         "Live metrics · per-query charts · pipeline diagram · model cards · this tab"),
    ]

    for num, title, desc in phases:
        st.markdown(
            f'<div class="phase-row">'
            f'  <div class="phase-num">Phase {num}</div>'
            f'  <div>'
            f'    <div class="phase-title">{title}</div>'
            f'    <div class="phase-desc">{desc}</div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Section 5: Tech stack ─────────────────────────────────
    st.markdown("### 🛠️ Technology Stack")

    ts1, ts2, ts3 = st.columns(3)

    with ts1:
        st.markdown("""
<div class="info-card">
  <h4>🐍 Core Libraries</h4>
  <p>
    Python 3.10+<br>
    PyTorch (CPU / CUDA)<br>
    HuggingFace Transformers<br>
    sentence-transformers<br>
    FAISS-CPU<br>
    librosa · soundfile
  </p>
</div>""", unsafe_allow_html=True)

    with ts2:
        st.markdown("""
<div class="info-card">
  <h4>🌐 Application Layer</h4>
  <p>
    Streamlit ≥ 1.35<br>
    st.audio_input (voice)<br>
    st.cache_resource (models)<br>
    st.cache_data (evaluation)<br>
    Custom CSS dark theme<br>
    RTL Arabic rendering
  </p>
</div>""", unsafe_allow_html=True)

    with ts3:
        st.markdown("""
<div class="info-card">
  <h4>📁 Project Structure</h4>
  <p>
    project/<br>
    ├── app.py<br>
    ├── evaluation.py<br>
    ├── src/<br>
    │&nbsp;&nbsp;&nbsp;├── search.py<br>
    │&nbsp;&nbsp;&nbsp;├── embeddings.py<br>
    │&nbsp;&nbsp;&nbsp;├── utils.py<br>
    │&nbsp;&nbsp;&nbsp;└── audio_utils.py<br>
    └── data/ (faiss.index …)
  </p>
</div>""", unsafe_allow_html=True)
