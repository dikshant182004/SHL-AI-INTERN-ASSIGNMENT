"""
core/retriever.py
─────────────────
Qdrant hybrid search: dense (Cohere) + sparse (BM25 fastembed) + RRF fusion.

Fix vs original:
  _fmt() was dropping 'languages' and 'duration' even though the data pipeline
  (data_pipeline_final.py) writes both into the Qdrant payload. Added all
  payload fields so nothing is silently lost between Qdrant and the agent nodes.
  No external catalog fetch needed — everything is already in Qdrant.

Fix v2:
  job_levels removed from build_filter (hard payload exclusion).
  Reason: many catalog items (OPQ32r, Verify G+, etc.) have sparse or empty
  job_levels arrays despite being appropriate for any seniority level. A hard
  MatchAny filter silently drops them from the result set even when they are
  the best semantic match. Seniority is already present in the search_text
  field and in generated_keywords, so the dense + BM25 ranking handles it
  correctly without a hard cut. job_levels remains available in the returned
  payload so the LLM can still reference it in its reply.
"""

import os
from dotenv import load_dotenv
load_dotenv()

try:
    from google.colab import userdata
    def _secret(k):
        try: return userdata.get(k) or os.getenv(k)
        except: return os.getenv(k)
except ImportError:
    def _secret(k): return os.getenv(k)

import cohere
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchAny, MatchValue, Range,
    Prefetch, FusionQuery, Fusion, Document,
)

# ── Clients ───────────────────────────────────────────────
COHERE_KEY   = _secret("COHERE_API_KEY")
QDRANT_URL   = _secret("QDRANT_URL")
QDRANT_KEY   = _secret("QDRANT_API_KEY")
COLLECTION   = os.getenv("QDRANT_COLLECTION", "shl_assessments_v4")
COHERE_MODEL = "embed-english-v3.0"

co     = cohere.ClientV2(api_key=COHERE_KEY)
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_KEY)

_VALID_URLS: set[str] | None = None


def _embed_dense(text: str) -> list[float]:
    resp = co.embed(
        texts=[text],
        model=COHERE_MODEL,
        input_type="search_query",
    )
    return resp.embeddings.float_[0]


def build_filter(constraints: dict) -> Filter | None:
    """
    Build a Qdrant payload filter from hard constraints only.

    INTENTIONALLY EXCLUDED: job_levels
      Many high-quality assessments (OPQ32r, Verify G+, etc.) have empty or
      incomplete job_levels arrays in the catalog. A MatchAny hard filter on
      job_levels silently drops these from the result set even when they are
      the best semantic match for the query. Seniority context is baked into
      search_text and generated_keywords at pipeline time, so the dense + BM25
      ranking already handles it as a soft signal. job_levels is still returned
      in the payload so the LLM can surface it in its reply when relevant.

    Hard filters kept (these are reliable, discrete, binary catalog attributes):
      keys          — explicit test-type category gates (e.g. only Simulations)
      remote        — "yes"/"no" flag, fully populated in the catalog
      adaptive      — "yes"/"no" flag, fully populated in the catalog
      max_duration  — numeric cap the user explicitly stated
    """
    conditions = []

    # ── job_levels: NOT filtered here — see docstring above ──────────────────

    if constraints.get("keys"):
        conditions.append(FieldCondition(
            key="keys", match=MatchAny(any=constraints["keys"])
        ))
    if constraints.get("remote"):
        conditions.append(FieldCondition(
            key="remote", match=MatchValue(value=constraints["remote"])
        ))
    if constraints.get("adaptive"):
        conditions.append(FieldCondition(
            key="adaptive", match=MatchValue(value=constraints["adaptive"])
        ))
    if constraints.get("max_duration"):
        conditions.append(FieldCondition(
            key="duration_minutes",
            range=Range(lte=int(constraints["max_duration"]))
        ))
    return Filter(must=conditions) if conditions else None


def search(
    query: str,
    top_k: int = 20,
    constraints: dict | None = None,
) -> list[dict]:
    """
    Hybrid RRF search: dense (Cohere) + sparse (BM25) fused server-side.
    Returns top_k enriched dicts ready for _fmt_catalog() in nodes.py.
    """
    constraints   = constraints or {}
    qdrant_filter = build_filter(constraints)
    dense_vec     = _embed_dense(query)
    PREFETCH_K    = 50

    results = client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(
                query=dense_vec,
                using="dense",
                filter=qdrant_filter,
                limit=PREFETCH_K,
            ),
            Prefetch(
                query=Document(text=query, model="Qdrant/bm25"),
                using="sparse",
                filter=qdrant_filter,
                limit=PREFETCH_K,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return [_fmt(p) for p in results.points]


def get_by_name(name: str) -> dict | None:
    """Exact name match first, semantic fallback for typos/variants."""
    try:
        results, _ = client.scroll(
            collection_name=COLLECTION,
            scroll_filter=Filter(must=[
                FieldCondition(key="name", match=MatchValue(value=name))
            ]),
            limit=1,
            with_payload=True,
        )
        if results:
            return _fmt(results[0])
    except Exception:
        pass

    hits = search(query=name, top_k=3)
    if hits:
        nl = name.strip().lower()
        for h in hits:
            if nl in h["name"].lower() or h["name"].lower() in nl:
                return h
        return hits[0]
    return None


def get_valid_urls() -> set[str]:
    """Load all catalog URLs from Qdrant once at startup for URL validation."""
    global _VALID_URLS
    if _VALID_URLS is not None:
        return _VALID_URLS

    valid, offset = set(), None
    while True:
        results, next_offset = client.scroll(
            collection_name=COLLECTION,
            offset=offset,
            limit=250,
            with_payload=["url"],
        )
        for r in results:
            if r.payload and r.payload.get("url"):
                valid.add(r.payload["url"])
        if next_offset is None:
            break
        offset = next_offset

    _VALID_URLS = valid
    return valid


def _fmt(p) -> dict:
    """
    Map Qdrant payload → agent dict.

    BUG FIX vs original: 'languages' and 'duration' were not returned
    even though the pipeline writes them. All payload fields the pipeline
    stores are now included so nothing is silently dropped before the
    LLM sees the catalog context.
    """
    pl = p.payload or {}
    return {
        "name":               pl.get("name", ""),
        "url":                pl.get("url", ""),
        "test_type":          pl.get("test_type", "K"),
        "keys":               pl.get("keys", []),
        "job_levels":         pl.get("job_levels", []),
        "languages":          pl.get("languages", []),
        "duration":           pl.get("duration", ""),
        "duration_minutes":   pl.get("duration_minutes"),
        "remote":             pl.get("remote", ""),
        "adaptive":           pl.get("adaptive", ""),
        "description":        pl.get("description", ""),
        "generated_keywords": pl.get("generated_keywords", ""),
        "entity_id":          pl.get("entity_id", ""),
    }