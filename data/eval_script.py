# ==========================================================
# IMPORTS
# ==========================================================
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Prefetch,
    FusionQuery,
    Fusion,
    Document,   # Required for Qdrant native BM25 query generation
)
from tabulate import tabulate
import cohere
import time

# ==========================================================
# CONFIG
# ==========================================================
TOP_K = 20                 # Final results returned after reranking
PREFETCH_K = 150            # Candidates retrieved by Dense + Sparse + RRF
RERANK_TOP_N = TOP_K
RERANK_MODEL = "rerank-v3.5"

# IMPORTANT: Use your NEW collection created by the latest pipeline
COLLECTION = "shl_assessments_v4"

# Cohere model used during indexing
COHERE_MODEL = "embed-english-v3.0"

# ==========================================================
# CLIENTS
# ==========================================================
# Use ClientV2 because your pipeline uses ClientV2 and embed-v3.0
co = cohere.ClientV2(api_key=COHERE_KEY)

# cloud_inference=True is REQUIRED so Qdrant Cloud generates
# sparse BM25 query vectors server-side from Document(text=..., model="Qdrant/bm25")
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_KEY,
    cloud_inference=True,
)

# ==========================================================
# GROUND TRUTH TRACES
# ==========================================================
TRACES = {
    "C1 — Senior Leadership / CXO Selection": {
        "query": (
            "senior leadership CXO director executive selection "
            "personality leadership benchmark OPQ"
        ),
        "expected": [
            "Occupational Personality Questionnaire OPQ32r",
            "OPQ Universal Competency Report 2.0",
            "OPQ Leadership Report",
        ],
    },
    "C2 — Senior Rust / Systems Engineer": {
        "query": (
            "senior Rust engineer high-performance networking infrastructure "
            "systems programming live coding cognitive ability personality"
        ),
        "expected": [
            "Smart Interview Live Coding",
            "Linux Programming (General)",
            "Networking and Implementation (New)",
            "SHL Verify Interactive G+",
            "Occupational Personality Questionnaire OPQ32r",
        ],
    },
    "C3 — Contact Centre Agents US English": {
        "query": (
            "entry level contact centre agents inbound calls customer service "
            "English US volume screening spoken language simulation"
        ),
        "expected": [
            "SVAR Spoken English (US) (New)",
            "Contact Center Call Simulation (New)",
            "Entry Level Customer Serv - Retail & Contact Center",
            "Customer Service Phone Simulation",
        ],
    },
    "C4 — Graduate Financial Analysts": {
        "query": (
            "graduate financial analysts numerical reasoning finance knowledge "
            "situational judgement entry level statistics"
        ),
        "expected": [
            "SHL Verify Interactive – Numerical Reasoning",
            "Financial Accounting (New)",
            "Basic Statistics (New)",
            "Graduate Scenarios",
            "Occupational Personality Questionnaire OPQ32r",
        ],
    },
    "C5 — Sales Org Reskilling / Talent Audit": {
        "query": (
            "sales organization reskilling talent audit personality skills "
            "assessment sales transformation GSA development"
        ),
        "expected": [
            "Global Skills Assessment",
            "Global Skills Development Report",
            "Occupational Personality Questionnaire OPQ32r",
            "OPQ MQ Sales Report",
            "Sales Transformation 2.0 - Individual Contributor",
        ],
    },
    "C6 — Plant Operators Chemical Safety": {
        "query": (
            "plant operators chemical facility safety reliability procedure "
            "compliance industrial manufacturing dependability"
        ),
        "expected": [
            "Dependability and Safety Instrument (DSI)",
            "Manufac. & Indust. - Safety & Dependability 8.0",
            "Workplace Health and Safety (New)",
        ],
    },
    "C7 — Bilingual Healthcare Admin / HIPAA": {
        "query": (
            "bilingual healthcare admin staff patient records HIPAA compliance "
            "Spanish Latin American medical terminology Microsoft Word dependability"
        ),
        "expected": [
            "HIPAA (Security)",
            "Medical Terminology (New)",
            "Microsoft Word 365 - Essentials (New)",
            "Dependability and Safety Instrument (DSI)",
            "Occupational Personality Questionnaire OPQ32r",
        ],
    },
    "C8 — Admin Assistants Excel & Word": {
        "query": (
            "admin assistants Excel Word daily simulation knowledge skills "
            "office productivity quick screen"
        ),
        "expected": [
            "Microsoft Excel 365 (New)",
            "Microsoft Word 365 (New)",
            "MS Excel (New)",
            "MS Word (New)",
            "Occupational Personality Questionnaire OPQ32r",
        ],
    },
    "C9 — Senior Full-Stack / Backend Engineer": {
        "query": (
            "senior full stack backend engineer Java Spring REST API "
            "Angular SQL AWS Docker microservice IC architecture"
        ),
        "expected": [
            "Core Java (Advanced Level) (New)",
            "Spring (New)",
            "SQL (New)",
            "Amazon Web Services (AWS) Development (New)",
            "Docker (New)",
            "SHL Verify Interactive G+",
            "Occupational Personality Questionnaire OPQ32r",
        ],
    },
    "C10 — Graduate Management Trainee Battery": {
        "query": (
            "graduate management trainee cognitive ability personality "
            "situational judgement full battery recent graduates"
        ),
        "expected": [
            "SHL Verify Interactive G+",
            "Occupational Personality Questionnaire OPQ32r",
            "Graduate Scenarios",
        ],
    },
}

# ==========================================================
# DENSE EMBEDDING
# ==========================================================
def embed_dense(text: str) -> list[float]:
    """
    Generate query embedding using the same model used during indexing.
    """
    resp = co.embed(
        texts=[text],
        model=COHERE_MODEL,
        input_type="search_query",
    )
    return resp.embeddings.float_[0]


# ==========================================================
# HYBRID RETRIEVAL: Dense + Sparse + RRF
# ==========================================================
def rrf_prefetch(query: str, prefetch_k: int = PREFETCH_K) -> list[dict]:
    """
    Retrieve candidates using:
      1. Dense semantic search (Cohere embeddings)
      2. Sparse BM25 search (Qdrant native BM25)
      3. Reciprocal Rank Fusion (RRF)
    """

    # Dense query vector
    dense = embed_dense(query)

    # Sparse BM25 query.
    # Qdrant Cloud generates sparse vector automatically using the same
    # Qdrant/bm25 tokenizer used during indexing.
    sparse_query = Document(
        text=query,
        model="Qdrant/bm25",
    )

    # Hybrid retrieval
    results = client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(
                query=dense,
                using="dense",
                limit=prefetch_k,
            ),
            Prefetch(
                query=sparse_query,
                using="sparse",
                limit=prefetch_k,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=prefetch_k,
        with_payload=True,
    )

    candidates = []
    for p in results.points:
        candidates.append(
            {
                "name": p.payload.get("name", ""),
                "url": p.payload.get("url", ""),
                "test_type": p.payload.get("test_type", ""),
                "keys": p.payload.get("keys", []),
                "job_levels": p.payload.get("job_levels", []),
                "duration": p.payload.get("duration", "—"),
                "languages": p.payload.get("languages", []),
                "description": p.payload.get("description", ""),
                "search_text": p.payload.get("search_text", ""),
                "generated_keywords": p.payload.get("generated_keywords", ""),
                "rrf_score": (
                    round(p.score, 4)
                    if getattr(p, "score", None) is not None
                    else None
                ),
            }
        )

    return candidates


# ==========================================================
# COHERE RERANK
# ==========================================================
def rerank_candidates(
    query: str,
    candidates: list[dict],
    top_n: int = RERANK_TOP_N,
) -> list[dict]:
    """
    Rerank retrieved candidates using Cohere Rerank.
    """
    if not candidates:
        return []

    documents = []
    for c in candidates:
        doc = (
            f"Assessment: {c['name']}\n"
            f"Description: {c['description']}\n"
            f"Categories: {', '.join(c['keys'])}\n"
            f"Keywords: {c['generated_keywords']}\n"
            f"Job Levels: {', '.join(c['job_levels'])}\n"
            f"Full Search Text: {c['search_text']}"
        )
        documents.append(doc)

    response = co.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=min(top_n, len(documents)),
    )

    reranked = []
    for result in response.results:
        candidate = candidates[result.index].copy()
        candidate["rerank_score"] = round(result.relevance_score, 4)
        reranked.append(candidate)

    return reranked


# ==========================================================
# FULL SEARCH PIPELINE
# ==========================================================
def hybrid_search(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    1. Dense + Sparse retrieval with RRF
    2. Cohere reranking
    3. Return top K
    """
    candidates = rrf_prefetch(query, prefetch_k=PREFETCH_K)
    reranked = rerank_candidates(query, candidates, top_n=top_k)
    return reranked

# ==========================================================
# METRICS
# ==========================================================
def recall_at_k(retrieved: list[dict], expected: list[str], k: int) -> float:
    retrieved_names = {r["name"].strip().lower() for r in retrieved[:k]}
    hits = sum(
        1 for e in expected
        if e.strip().lower() in retrieved_names
    )
    return hits / len(expected) if expected else 0.0


# ==========================================================
# TABLE FORMAT
# ==========================================================
def format_table(results: list[dict], expected: list[str]) -> str:
    expected_lower = {e.strip().lower() for e in expected}

    rows = []
    for i, r in enumerate(results, 1):
        hit = "✅" if r["name"].strip().lower() in expected_lower else "❌"

        langs = r["languages"][:2]
        lang_s = ", ".join(langs)
        if len(r["languages"]) > 2:
            lang_s += f" (+{len(r['languages'])-2} more)"
        if not lang_s:
            lang_s = "—"

        rows.append([
            i,
            hit,
            r["name"],
            r["test_type"],
            ", ".join(r["keys"]),
            r["duration"],
            lang_s,
            r.get("rrf_score"),
            r.get("rerank_score"),
        ])

    return tabulate(
        rows,
        headers=[
            "#",
            "Hit",
            "Name",
            "Type",
            "Keys",
            "Duration",
            "Languages",
            "RRF",
            "Rerank",
        ],
        tablefmt="github",
    )


# ==========================================================
# MAIN EVALUATION
# ==========================================================
def run_evaluation():
    print("=" * 80)
    print(" SHL Retrieval Evaluation")
    print(" Dense + Sparse + RRF (50 candidates) + Cohere Rerank")
    print(f" Final Recall@{TOP_K}")
    print("=" * 80)

    all_recalls = []

    for trace_name, trace in TRACES.items():
        query = trace["query"]
        expected = trace["expected"]

        print(f"\n{'─' * 80}")
        print(f"📋  {trace_name}")
        print(f"🔍  Query: {query[:100]}{'...' if len(query) > 100 else ''}")
        print(f"🎯  Expected ({len(expected)}): {', '.join(expected)}")
        print()

        start = time.time()
        retrieved = hybrid_search(query, top_k=TOP_K)
        elapsed = time.time() - start

        recall = recall_at_k(retrieved, expected, TOP_K)
        all_recalls.append(recall)

        print(format_table(retrieved, expected))

        retrieved_names = {r["name"].strip().lower() for r in retrieved}
        missed = [
            e for e in expected
            if e.strip().lower() not in retrieved_names
        ]

        if missed:
            print(f"\n  ⚠️  MISSED: {', '.join(missed)}")
        else:
            print("\n  🎉  All expected assessments retrieved!")

        print(
            f"\n  Recall@{TOP_K}: {recall:.2f}  "
            f"({int(recall * len(expected))}/{len(expected)})"
        )
        print(f"  Latency: {elapsed:.2f}s")

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------
    mean_recall = sum(all_recalls) / len(all_recalls)

    print(f"\n{'=' * 80}")
    print(" SUMMARY")
    print(f"{'=' * 80}")

    for (name, _), score in zip(TRACES.items(), all_recalls):
        bar = "█" * int(score * 20)
        print(f"{name[:45]:<45} {score:>5.2f}  {bar}")

    print("-" * 80)
    print(f"{'Mean Recall@10':<45} {mean_recall:>5.2f}")
    print("=" * 80)

    if mean_recall >= 0.85:
        print("\n✅ Excellent retrieval quality.")
    elif mean_recall >= 0.75:
        print("\n⚠️ Good retrieval, but some important items are still missed.")
    else:
        print("\n❌ Retrieval quality needs improvement.")

    return all_recalls, mean_recall


# ==========================================================
# RUN
# ==========================================================
if __name__ == "__main__":
    recalls, mean = run_evaluation()