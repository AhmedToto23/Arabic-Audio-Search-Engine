# src/__init__.py
# ─────────────────────────────────────────────────────────────────
# Public API surface for the Arabic Audio Search Engine.
# Import from here to stay decoupled from internal module structure.

from src.utils import (
    normalise_query,
    normalise_text,        # backwards-compat alias
    keyword_score,
    seconds_to_hms,
    score_to_label,
    highlight_matches,
)
from src.embeddings import (
    get_embed_model,
    get_model_info,
    encode_query,
    encode_corpus,
    EMBED_MODEL_ID,
    SUPPORTED_MODELS,
    DEFAULT_MODEL,
    ENCODE_BATCH,
)
from src.search import (
    load_artifacts,
    search,
    is_loaded,
    get_index_size,
    HYBRID_ALPHA,
)

__all__ = [
    # utils
    "normalise_query", "normalise_text", "keyword_score",
    "seconds_to_hms", "score_to_label", "highlight_matches",
    # embeddings
    "get_embed_model", "get_model_info", "encode_query", "encode_corpus",
    "EMBED_MODEL_ID", "SUPPORTED_MODELS", "DEFAULT_MODEL", "ENCODE_BATCH",
    # search
    "load_artifacts", "search", "is_loaded", "get_index_size", "HYBRID_ALPHA",
]
