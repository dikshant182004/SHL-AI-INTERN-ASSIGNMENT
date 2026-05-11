"""
data_pipeline_final.py  ── FINAL VERSION (all bugs fixed)
══════════════════════════════════════════════════════════
Run in Colab as a cell (not exec from file — see bottom).

Stack:
  Groq  llama-3.3-70b  → keyword expansion (dual-key failover + disk cache)
  Cohere embed-v3.0    → dense vectors 1024-dim
  fastembed Qdrant/bm25→ sparse vectors (TF client-side, IDF server-side)
  Qdrant Cloud         → hybrid collection (dense + sparse + payload indexes)

Bugs fixed vs all previous versions:
  1. UTF-8 decode first + proper else-raise (no UnboundLocalError)
  2. Hyphen NOT stripped from keywords (self-awareness, entry-level safe)
  3. if __name__==__main__ guard removed → runs fine in Colab cells
  4. Cohere embed rate limit corrected: 100 req/min trial
     → batch_size=90, sleep=2s → 4 batches total, ~8 seconds, not 4 minutes
  5. fastembed BM25 sparse vectors properly uploaded (TF per point)
  6. Modifier.IDF applies IDF server-side at query time
  7. No PayloadSchemaType.TEXT (that is payload filtering, NOT sparse search)
  8. Groq sleep=2.5s (safe under 30 RPM free tier)
  9. Dual Groq key failover + keyword disk cache (resume on crash)
  10. Embed disk cache (resume if Cohere fails mid-run)
  11. cohere.ClientV2() — current SDK style

Install (run this cell first in Colab):
  !pip install cohere "qdrant-client[fastembed]" groq requests python-dotenv
"""

import os, json, re, math, time
from collections import Counter
from pathlib import Path

# ── Colab-safe secret loader ──────────────────────────────
try:
    from google.colab import userdata
    def _secret(k):
        try:
            return userdata.get(k) or os.getenv(k)
        except Exception:
            return os.getenv(k)
except ImportError:
    def _secret(k):
        return os.getenv(k)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import requests
import cohere
from groq import Groq
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams,
    SparseVectorParams, SparseIndexParams, Modifier,
    PointStruct, SparseVector,
    PayloadSchemaType,
)
from fastembed import SparseTextEmbedding

# ══════════════════════════════════════════════════════════
# CONFIG  — edit these if needed
# ══════════════════════════════════════════════════════════
CATALOG_URL        = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"
RAW_PATH           = Path("data/catalog_raw.json")
CLEAN_PATH         = Path("data/catalog_clean_final.json")
KEYWORD_CACHE_PATH = Path("data/keyword_cache_final.json")
EMBED_CACHE_PATH   = Path("data/embed_cache_final.json")

COLLECTION   = "shl_assessments_v4"     # new name — old collections untouched
COHERE_MODEL = "embed-english-v3.0"
DENSE_DIM    = 1024
GROQ_MODEL   = "llama-3.3-70b-versatile"

# Cohere trial: embed endpoint = 100 req/min
# batch_size=90 + sleep=2s is safe (1 req per ~2s, well under 100/min)
EMBED_BATCH_SIZE  = 90
EMBED_BATCH_SLEEP = 2    # seconds between embed batches

# Groq free: 30 RPM = 1 req per 2s
GROQ_SLEEP = 2.5         # seconds between Groq keyword calls

# ── Keys ──────────────────────────────────────────────────
COHERE_KEY = _secret("COHERE_API_KEY")
GROQ_KEY_1 = _secret("GROQ_API_KEY_1") or _secret("GROQ_API_KEY")
GROQ_KEY_2 = _secret("GROQ_API_KEY_2")   # optional backup key
QDRANT_URL = _secret("QDRANT_URL")
QDRANT_KEY = _secret("QDRANT_API_KEY")

Path("data").mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════
# STEP 1 — DOWNLOAD
# ══════════════════════════════════════════════════════════
def _safe_parse_json(raw_bytes: bytes) -> list:
    """
    SHL catalog JSON has two problems:
      a) literal \\n / \\r inside string values (invalid JSON)
      b) may need UTF-8 decoding (em-dash etc.)

    Strategy: try UTF-8 first (preserves real unicode like –),
    fall back to latin-1 only if UTF-8 fails.
    Then strip bare control characters before json.loads().
    """
    text = None
    for enc in ("utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise ValueError("Could not decode catalog bytes as UTF-8 or latin-1.")

    # Strip bare newlines inside JSON string values
    text = re.sub(r'[\r\n]+', ' ', text)
    # Strip other non-printable control chars
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', text)

    return json.loads(text)


def download_catalog() -> list:
    print("\n[1/5] Downloading catalog ...")
    try:
        resp = requests.get(CATALOG_URL, timeout=30)
        resp.raise_for_status()
        data = _safe_parse_json(resp.content)
        RAW_PATH.write_text(
            json.dumps(data, indent=2, ensure_ascii=False)
        )
        print(f"      ✓ {len(data)} items downloaded → {RAW_PATH}")
        return data
    except Exception as e:
        if RAW_PATH.exists():
            print(f"      Download failed ({e}) — using cached {RAW_PATH}")
            return json.loads(RAW_PATH.read_text())
        raise RuntimeError(
            f"Cannot download catalog and no local cache found.\n"
            f"URL: {CATALOG_URL}\nError: {e}"
        )


# ══════════════════════════════════════════════════════════
# STEP 2 — EDA
# ══════════════════════════════════════════════════════════
def run_eda(data: list) -> None:
    print("\n[2/5] EDA ...")
    keys_c = Counter()
    for item in data:
        for k in item.get("keys", []):
            keys_c[k] += 1
    empty_desc   = sum(1 for x in data if not x.get("description","").strip())
    empty_levels = sum(1 for x in data if not x.get("job_levels"))
    print(f"      Total items     : {len(data)}")
    print(f"      Empty desc      : {empty_desc}")
    print(f"      Empty job_levels: {empty_levels}")
    print(f"      Test type dist  :")
    for k, v in keys_c.most_common():
        print(f"        {v:>4}  {k}")


# ══════════════════════════════════════════════════════════
# STEP 3 — CLEAN + GROQ KEYWORD EXPANSION
# ══════════════════════════════════════════════════════════
KEY_TO_TYPE = {
    "Knowledge & Skills":             "K",
    "Personality & Behavior":         "P",
    "Simulations":                    "S",
    "Competencies":                   "C",
    "Biodata & Situational Judgment": "B",
    "Ability & Aptitude":             "A",
    "Assessment Exercises":           "E",
    "Development & 360":              "D",
}
FIELDS_TO_DROP = {
    "scraped_at", "job_levels_raw", "languages_raw", "duration_raw", "status"
}


def _parse_minutes(raw) -> int | None:
    s = str(raw).strip().lower() if raw else ""
    if not s or s in ("variable", "untimed"):
        return None
    nums = re.findall(r"\d+", s)
    return int(nums[-1]) if nums else None


# ── Dual Groq client with failover ───────────────────────
class DualGroqGenerator:
    def __init__(self, key1: str, key2: str = None):
        self.clients = []
        if key1:
            self.clients.append(Groq(api_key=key1))
        if key2:
            self.clients.append(Groq(api_key=key2))
        if not self.clients:
            raise ValueError("At least one Groq API key required.")
        self.active = 0

    def _is_rate_limit(self, e: Exception) -> bool:
        msg = str(e).lower()
        return any(x in msg for x in (
            "rate_limit", "rate limit", "tokens per day", "429"
        ))

    def call(self, system_msg: str, user_msg: str) -> str:
        last_err = None
        for offset in range(len(self.clients)):
            idx = (self.active + offset) % len(self.clients)
            try:
                resp = self.clients[idx].chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user",   "content": user_msg},
                    ],
                    temperature=0.2,
                    max_tokens=350,
                )
                self.active = idx
                return resp.choices[0].message.content.strip()
            except Exception as e:
                last_err = e
                if self._is_rate_limit(e):
                    print(f"\n      ⚠ Groq key #{idx+1} rate-limited — trying next key.")
                    continue
                raise
        raise RuntimeError(
            f"All Groq keys failed. Last error: {last_err}"
        )


def _keyword_prompt(item: dict) -> str:
    name   = item.get("name", "")
    desc   = item.get("description", "")[:1500]
    keys   = ", ".join(item.get("keys", [])) or "General"
    levels = ", ".join(item.get("job_levels", [])) or "All levels"
    dur    = item.get("duration", "Variable")
    remote = item.get("remote", "no")
    ada    = item.get("adaptive", "no")
    return (
        f"SHL Assessment:\n"
        f"Name: {name}\n"
        f"Description: {desc}\n"
        f"Categories: {keys}\n"
        f"Job Levels: {levels}\n"
        f"Duration: {dur} | Remote: {remote} | Adaptive: {ada}\n\n"
        f"Generate 25-35 search terms a recruiter or HR manager would use "
        f"to find this assessment. Cover:\n"
        f"1. Plain-English description of what it measures\n"
        f"2. Hiring scenarios (e.g. 'graduate screening', 'executive selection')\n"
        f"3. Job roles and industries that typically use it\n"
        f"4. Synonyms for traits and skills assessed\n"
        f"5. HR and psychometric jargon alternatives\n\n"
        f"RULES: Return ONLY a comma-separated list. "
        f"No bullets, no numbers, no explanation."
    )


def _sanitise_keywords(raw: str) -> str:
    """
    Clean Groq output.
    FIX: do NOT strip hyphens — they appear in valid keywords like
    'self-awareness', 'problem-solving', 'entry-level'.
    Only strip actual control chars and bullet symbols.
    """
    # Remove newlines, bullet points, asterisks — but NOT hyphens
    cleaned = re.sub(r'[\r\n•*]', ' ', raw)
    # Collapse multiple spaces
    cleaned = re.sub(r' {2,}', ' ', cleaned).strip()
    return cleaned


def clean_catalog(data: list, generator: DualGroqGenerator) -> list:
    print("\n[3/5] Cleaning + Groq keyword generation ...")

    # Load keyword disk cache
    cache: dict = {}
    if KEYWORD_CACHE_PATH.exists():
        cache = json.loads(KEYWORD_CACHE_PATH.read_text())
        done = sum(1 for v in cache.values() if v.strip())
        print(f"      Keyword cache loaded: {done}/{len(cache)} items done.")

    cleaned = []
    total   = len(data)

    for i, item in enumerate(data, 1):
        name = item.get("name", "")
        print(f"      [{i:>3}/{total}] {name[:60]}", end="", flush=True)

        # ── Drop junk fields, rename link→url ────────────
        clean = {k: v for k, v in item.items() if k not in FIELDS_TO_DROP}
        clean["url"]      = clean.pop("link", "")
        clean["remote"]   = "yes" if str(clean.get("remote","")).lower() == "yes" else "no"
        clean["adaptive"] = "yes" if str(clean.get("adaptive","")).lower() == "yes" else "no"
        clean["duration_minutes"] = _parse_minutes(
            item.get("duration_raw") or item.get("duration")
        )
        keys = clean.get("keys", [])
        clean["test_type"] = KEY_TO_TYPE.get(keys[0], "K") if keys else "K"

        # ── Keywords (from cache or Groq) ─────────────────
        eid = str(clean.get("entity_id", i))
        if eid in cache and cache[eid].strip():
            keywords = cache[eid]
            print(" [cached]")
        else:
            try:
                raw_kw   = generator.call(
                    system_msg=(
                        "You are an expert at generating precise recruiter "
                        "search keywords for talent assessments."
                    ),
                    user_msg=_keyword_prompt(clean),
                )
                keywords = _sanitise_keywords(raw_kw)
                cache[eid] = keywords
                KEYWORD_CACHE_PATH.write_text(
                    json.dumps(cache, indent=2, ensure_ascii=False)
                )
                kw_count = len([k for k in keywords.split(",") if k.strip()])
                print(f" [{kw_count} keywords]")
            except Exception as e:
                keywords   = ""
                cache[eid] = ""
                KEYWORD_CACHE_PATH.write_text(
                    json.dumps(cache, indent=2, ensure_ascii=False)
                )
                print(f" [FAILED: {e}]")

            # Rate-limit safe delay between Groq calls
            time.sleep(GROQ_SLEEP)

        clean["generated_keywords"] = keywords

        # ── Build search_text (used for dense embed + BM25) ──
        levels_str   = ", ".join(clean.get("job_levels", [])) or "General"
        keys_str     = ", ".join(keys) or "General"
        langs_str    = ", ".join(clean.get("languages", ["English"]))
        dur_str      = clean.get("duration", "").strip() or "Variable"
        remote_str   = "remote testing available" if clean["remote"] == "yes" else "supervised delivery"
        adaptive_str = "adaptive test" if clean["adaptive"] == "yes" else "fixed-form test"
        desc         = clean.get("description", "").strip()

        clean["search_text"] = (
            f"{name}. "
            f"{desc} "
            f"Type: {keys_str}. "
            f"Levels: {levels_str}. "
            f"Duration: {dur_str}. "
            f"Languages: {langs_str}. "
            f"{remote_str}. {adaptive_str}. "
            f"Keywords: {keywords}"
        ).strip()

        cleaned.append(clean)

    CLEAN_PATH.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False))
    print(f"\n      ✓ Saved {len(cleaned)} enriched items → {CLEAN_PATH}")
    return cleaned


# ══════════════════════════════════════════════════════════
# STEP 4 — BUILD BM25 SPARSE VECTORS (fastembed)
# ══════════════════════════════════════════════════════════
def build_sparse_vectors(catalog: list) -> list:
    """
    fastembed Qdrant/bm25 computes TF (term frequency) values per document.
    Qdrant applies IDF server-side at query time via Modifier.IDF.
    TF * IDF = BM25 score — this is the ONLY correct way to use Modifier.IDF.

    At query time use:
        Prefetch(query=Document(text=query, model="Qdrant/bm25"), using="sparse")
    fastembed handles the tokenisation consistently between index and query time.
    """
    print("\n[4/5] Building BM25 sparse vectors (fastembed Qdrant/bm25) ...")
    print("      Downloading model on first run (~50MB, cached after) ...")
    bm25_model    = SparseTextEmbedding(model_name="Qdrant/bm25")
    texts         = [item["search_text"] for item in catalog]
    sparse_embeds = list(bm25_model.embed(texts))
    print(f"      ✓ Built {len(sparse_embeds)} sparse vectors")
    return sparse_embeds


# ══════════════════════════════════════════════════════════
# STEP 5 — DENSE EMBED + UPLOAD TO QDRANT
# ══════════════════════════════════════════════════════════
def _batched(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]


def embed_and_upload(catalog: list, sparse_embeds: list) -> None:
    print("\n[5/5] Dense embedding (Cohere) + Qdrant upload ...")

    # Use ClientV2 — current Cohere SDK style
    co     = cohere.ClientV2(api_key=COHERE_KEY)
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_KEY)

    # ── Delete + recreate collection ──────────────────────
    try:
        client.delete_collection(COLLECTION)
        print(f"      Deleted old '{COLLECTION}'.")
    except Exception:
        pass

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": VectorParams(
                size=DENSE_DIM,
                distance=Distance.COSINE,
            )
        },
        sparse_vectors_config={
            # Modifier.IDF tells Qdrant to compute IDF at query time
            # using corpus statistics from the uploaded TF sparse vectors.
            # This gives true BM25 = TF (client, fastembed) * IDF (server).
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
                modifier=Modifier.IDF,
            )
        },
    )
    print(f"      ✓ Collection '{COLLECTION}' created (dense + sparse).")

    # ── Payload indexes for metadata filtering ────────────
    # These allow the agent to filter by job_levels, keys, remote etc.
    # NOTE: PayloadSchemaType.TEXT is for payload text-search filtering,
    # NOT for sparse vector search — do not add search_text here.
    for field, schema in [
        ("keys",       PayloadSchemaType.KEYWORD),
        ("job_levels", PayloadSchemaType.KEYWORD),
        ("remote",     PayloadSchemaType.KEYWORD),
        ("adaptive",   PayloadSchemaType.KEYWORD),
        ("test_type",  PayloadSchemaType.KEYWORD),
        ("languages",  PayloadSchemaType.KEYWORD),
        ("entity_id",  PayloadSchemaType.KEYWORD),
    ]:
        client.create_payload_index(COLLECTION, field, schema)
    print("      ✓ Payload indexes created.")

    # ── Dense embeddings with disk-cache resume ───────────
    embed_cache: dict = {}
    if EMBED_CACHE_PATH.exists():
        embed_cache = json.loads(EMBED_CACHE_PATH.read_text())
        cached_batches = len(embed_cache)
        print(f"      Embed cache loaded: {cached_batches} batches already done.")

    texts        = [item["search_text"] for item in catalog]
    all_dense    = [None] * len(texts)
    total_batches = math.ceil(len(texts) / EMBED_BATCH_SIZE)

    for batch_idx, chunk in enumerate(_batched(texts, EMBED_BATCH_SIZE)):
        key     = str(batch_idx)
        start_i = batch_idx * EMBED_BATCH_SIZE

        if key in embed_cache:
            for j, vec in enumerate(embed_cache[key]):
                all_dense[start_i + j] = vec
            print(f"      Embed {batch_idx+1}/{total_batches} [cache] ✓")
            continue

        print(
            f"      Embed {batch_idx+1}/{total_batches} "
            f"({len(chunk)} texts) ...",
            end="", flush=True
        )

        try:
            resp = co.embed(
                texts=chunk,
                model=COHERE_MODEL,
                input_type="search_document",
            )
            # ClientV2 returns EmbedByTypeResponse; embeddings in .embeddings.float_
            vecs = resp.embeddings.float_

            for j, vec in enumerate(vecs):
                all_dense[start_i + j] = vec

            # Save immediately so a crash doesn't lose this batch
            embed_cache[key] = vecs
            EMBED_CACHE_PATH.write_text(json.dumps(embed_cache))
            print(" ✓")

            if batch_idx < total_batches - 1:
                time.sleep(EMBED_BATCH_SLEEP)

        except Exception as e:
            print(f"\n      ✗ FAILED: {e}")
            print("      Progress saved to cache. Re-run to resume.")
            raise

    # Sanity check — all embeddings present
    missing = sum(1 for v in all_dense if v is None)
    if missing:
        raise RuntimeError(f"{missing} embeddings are None — something went wrong.")
    print(f"      ✓ All {len(all_dense)} dense embeddings ready.")

    # ── Build points ──────────────────────────────────────
    points = []
    for i, (item, dense, sparse) in enumerate(
        zip(catalog, all_dense, sparse_embeds)
    ):
        points.append(PointStruct(
            id=i,
            vector={
                "dense": dense,
                # TF values from fastembed — Qdrant applies IDF at query time
                "sparse": SparseVector(
                    indices=sparse.indices.tolist(),
                    values=sparse.values.tolist(),
                ),
            },
            payload={
                "entity_id":          str(item.get("entity_id", i)),
                "name":               item.get("name", ""),
                "url":                item.get("url", ""),
                "description":        item.get("description", "")[:3000],
                "search_text":        item.get("search_text", "")[:5000],
                "generated_keywords": item.get("generated_keywords", ""),
                "keys":               item.get("keys", []),
                "job_levels":         item.get("job_levels", []),
                "languages":          item.get("languages", []),
                "duration":           item.get("duration", ""),
                "duration_minutes":   item.get("duration_minutes"),
                "remote":             item.get("remote", "no"),
                "adaptive":           item.get("adaptive", "no"),
                "test_type":          item.get("test_type", "K"),
            },
        ))

    # ── Upload ────────────────────────────────────────────
    UPLOAD_BATCH = 100
    total_up     = math.ceil(len(points) / UPLOAD_BATCH)
    for i, chunk in enumerate(_batched(points, UPLOAD_BATCH), 1):
        client.upsert(collection_name=COLLECTION, points=chunk)
        print(f"      Uploaded batch {i}/{total_up}")

    info = client.get_collection(COLLECTION)
    print(f"\n      ✅ Collection '{COLLECTION}': {info.points_count} points indexed.")


# ══════════════════════════════════════════════════════════
# RUN  (no __main__ guard — works in both Colab and terminal)
# ══════════════════════════════════════════════════════════
def run_pipeline():
    print("=" * 60)
    print("  SHL Pipeline — FINAL")
    print("  Groq keywords + Cohere dense + fastembed BM25 sparse")
    print("=" * 60)

    missing = [k for k, v in {
        "COHERE_API_KEY": COHERE_KEY,
        "GROQ_API_KEY":   GROQ_KEY_1,
        "QDRANT_URL":     QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_KEY,
    }.items() if not v]
    if missing:
        raise EnvironmentError(f"Missing secrets: {', '.join(missing)}")

    print(f"\n  Collection : {COLLECTION}")
    print(f"  Groq keys  : {'2 (dual failover)' if GROQ_KEY_2 else '1'}")
    print(f"  Caches     : {KEYWORD_CACHE_PATH}, {EMBED_CACHE_PATH}\n")

    generator   = DualGroqGenerator(GROQ_KEY_1, GROQ_KEY_2)
    raw_data    = download_catalog()
    run_eda(raw_data)
    clean_data  = clean_catalog(raw_data, generator)
    sparse_vecs = build_sparse_vectors(clean_data)
    embed_and_upload(clean_data, sparse_vecs)

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print(f"  Collection '{COLLECTION}' ready for hybrid RRF retrieval.")
    print("  Next: update COLLECTION name in eval script and agent.")
    print("=" * 60)


# Works in Colab cell AND terminal
run_pipeline()