"""
graph/nodes.py
──────────────
Every LangGraph node lives here.
Each node receives the full AgentState, does ONE job, returns updated state.

Node responsibilities:
  classify_intent    → read conversation, set intent
  extract_constraints→ pull structured filters from conversation
  retrieve           → query Qdrant with query + constraints
  recommend          → LLM picks best 1-10 from retrieved, fresh shortlist
  refine             → LLM updates existing shortlist per user request
  clarify            → LLM asks ONE question, no recommendations
  compare            → LLM compares named assessments from catalog data
  refuse             → politely decline out-of-scope request
  check_confirmed    → detect if user confirmed they're done

Why Groq for LLM?
  Groq LPU inference is ~10x faster than standard GPU APIs.
  With a 30s timeout budget and multiple LLM calls per request,
  Groq is the only free-tier option that reliably stays under budget.
  llama-3.3-70b-versatile is high-quality for structured JSON extraction.

Recommendation enrichment:
  The LLM output only contains {name, url, test_type} — intentionally minimal
  to reduce hallucination risk. After validation, we enrich each recommendation
  with duration, languages, and keys by looking up the name in the retrieved
  catalog. This ensures the full display table (Name | Type | Keys | Duration |
  Languages | URL) is always populated from ground-truth catalog data.
"""

import os, json, re
from groq import Groq
from state import AgentState
from prompts import (
    CLASSIFY_PROMPT, EXTRACT_PROMPT, RECOMMEND_PROMPT,
    REFINE_PROMPT, CLARIFY_PROMPT, COMPARE_PROMPT,
    REFUSE_PROMPT, CONFIRM_PROMPT,
)
from retriever import search, get_by_name

# ── Groq client ───────────────────────────────────────────
try:
    from google.colab import userdata
    def _secret(k):
        try: return userdata.get(k) or os.getenv(k)
        except: return os.getenv(k)
except ImportError:
    def _secret(k): return os.getenv(k)

_groq  = Groq(api_key=_secret("GROQ_API_KEY_1") or _secret("GROQ_API_KEY"))
MODEL  = "llama-3.3-70b-versatile"


# ── LLM helpers ───────────────────────────────────────────
def _llm(prompt: str, max_tokens: int = 600) -> str:
    """Fast Groq call. Returns raw text."""
    resp = _groq.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,       # low temp = consistent structured output
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def _llm_json(prompt: str, max_tokens: int = 800) -> dict:
    """
    Groq call that returns parsed JSON.
    Strips markdown code fences Groq sometimes wraps around JSON.
    Falls back to {} on parse failure — never crashes the graph.
    """
    raw = _llm(prompt, max_tokens)
    # Strip ```json ... ``` wrappers
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$", "", raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract first JSON object from text
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
        return {}


def _fmt_messages(messages: list[dict]) -> str:
    return "\n".join(
        f"{m['role'].upper()}: {m['content']}"
        for m in messages
    )


def _fmt_catalog(items: list[dict]) -> str:
    """Format retrieved items as context for LLM recommendation prompts."""
    lines = []
    for i, item in enumerate(items, 1):
        lines.append(
            f"{i}. {item['name']}\n"
            f"   URL: {item['url']}\n"
            f"   Type: {', '.join(item['keys'])} | Code: {item['test_type']}\n"
            f"   Levels: {', '.join(item['job_levels']) or 'General'}\n"
            f"   Duration: {item['duration'] or 'Variable'} | "
            f"Remote: {item['remote']} | Adaptive: {item['adaptive']}\n"
            f"   Languages: {', '.join(item['languages']) if item['languages'] else 'English'}\n"
            f"   {item['description'][:250]}"
        )
    return "\n\n".join(lines)


def _validate_recs(recs: list, valid_urls: set) -> list:
    """
    Hard-eval guard: strip any recommendation whose URL is not in
    the catalog. Cap at 10. This is a non-negotiable assignment requirement.
    """
    clean = [
        r for r in recs
        if isinstance(r, dict)
        and r.get("url") in valid_urls
        and r.get("name")
        and r.get("test_type")
    ]
    return clean[:10]


def _build_retrieved_lookup(retrieved: list[dict]) -> dict:
    """
    Build a name → catalog item lookup from the retrieved results.
    Used to enrich LLM-chosen recommendations with full metadata
    (duration, languages, keys) after URL validation.

    Matching is case-insensitive and strips whitespace to handle
    minor LLM name variations.
    """
    lookup = {}
    for item in retrieved:
        key = item.get("name", "").strip().lower()
        if key:
            lookup[key] = item
    return lookup


def _enrich_recommendations(recs: list, retrieved: list[dict]) -> list:
    """
    After the LLM returns {name, url, test_type}, enrich each recommendation
    with duration, languages, and keys sourced from the retrieved catalog data.

    Why: The LLM only outputs the three fields needed for hard-eval schema
    compliance. All display fields (duration, languages, keys) come from
    ground-truth Qdrant payload — never from LLM generation — to prevent
    hallucinated metadata.

    Fallback: if a name is not found in retrieved (e.g. slight name variation),
    the fields default to empty/Unknown so the record is still returned.
    """
    lookup = _build_retrieved_lookup(retrieved)
    enriched = []
    for rec in recs:
        name_key = rec.get("name", "").strip().lower()
        catalog_item = lookup.get(name_key, {})

        enriched.append({
            "name":      rec.get("name", ""),
            "url":       rec.get("url", ""),
            "test_type": rec.get("test_type", catalog_item.get("test_type", "K")),
            # ── Enriched from catalog ──────────────────────
            "keys":      catalog_item.get("keys", []),
            "duration":  catalog_item.get("duration", ""),
            "languages": catalog_item.get("languages", []),
        })
    return enriched


# ── Node 1: Classify Intent ───────────────────────────────
def classify_intent(state: AgentState) -> AgentState:
    """
    Routes the conversation to the right behavior.
    Uses a fast, focused prompt — no heavy reasoning needed.
    Falls back to CLARIFY if LLM returns unexpected output.
    """
    prompt  = CLASSIFY_PROMPT.format(
        conversation=_fmt_messages(state["messages"])
    )
    result  = _llm(prompt, max_tokens=10).strip().upper()

    # Normalise — only accept known intents
    valid   = {"CLARIFY", "RECOMMEND", "REFINE", "COMPARE", "REFUSE"}
    intent  = result if result in valid else "CLARIFY"

    state["intent"] = intent
    return state


# ── Node 2: Extract Constraints ───────────────────────────
def extract_constraints(state: AgentState) -> AgentState:
    """
    Pulls structured metadata constraints + a search query from conversation.
    These are passed directly to Qdrant for filtered hybrid search.

    Why separate from classify?
    Keeps each node doing ONE thing. Constraints are only needed for
    RECOMMEND and REFINE — not for COMPARE, CLARIFY, or REFUSE.
    """
    prompt = EXTRACT_PROMPT.format(
        conversation=_fmt_messages(state["messages"])
    )
    parsed = _llm_json(prompt, max_tokens=300)

    state["search_query"] = parsed.get("search_query", "")
    state["constraints"]  = {
        "job_levels":   parsed.get("job_levels") or [],
        "keys":         parsed.get("keys") or [],
        "remote":       parsed.get("remote"),
        "adaptive":     parsed.get("adaptive"),
        "max_duration": parsed.get("max_duration"),
    }
    return state


# ── Node 3: Retrieve from Qdrant ─────────────────────────
def retrieve(state: AgentState) -> AgentState:
    """
    Dual-query hybrid RRF retrieval from Qdrant.

    Why dual-query?
    A single domain-focused query (e.g. "Python SQL AWS mid-level engineer")
    scores domain knowledge tests highly but pushes general-purpose battery
    instruments (Verify G+, OPQ32r, Graduate Scenarios) down the ranking —
    they don't share vocabulary with the technical query. This causes them
    to fall outside the top-20 candidates and the LLM never sees them.

    Fix: run two searches and merge with deduplication:
      Query A — the full role-specific search_query (domain focus)
      Query B — a battery-level query for the same job level/context,
                explicitly phrased to surface cognitive + personality instruments

    Constraints (job_levels, remote, etc.) apply to both searches.
    Result: LLM sees both domain tests AND general battery instruments,
    and can make a principled selection from the full relevant candidate set.

    For REFINE intent the same logic applies — the user may add a personality
    or cognitive test that wouldn't appear in a pure domain search.
    """
    clean_constraints = {
        k: v for k, v in state["constraints"].items() if v
    }

    # ── Query A: domain / role-specific ──────────────────
    domain_results = search(
        query=state["search_query"],
        top_k=15,
        constraints=clean_constraints,
    )

    # ── Query B: battery-level instruments ───────────────
    # Build a generalised battery query from job_levels + context signals
    # in the original search_query (seniority, purpose keywords).
    job_levels = state["constraints"].get("job_levels", [])
    level_str  = ", ".join(job_levels) if job_levels else "professional"

    # Extract purpose signal from search_query (selection/development/screening)
    sq = state["search_query"].lower()
    if "development" in sq or "reskilling" in sq or "audit" in sq:
        purpose = "development talent audit"
    elif "screen" in sq or "volume" in sq or "entry" in sq:
        purpose = "high-volume screening"
    elif "graduate" in sq or "trainee" in sq:
        purpose = "graduate programme assessment battery"
    else:
        purpose = "selection assessment battery"

    battery_query = (
        f"{level_str} {purpose} cognitive ability reasoning personality "
        f"occupational behaviour situational judgement"
    )

    # Battery search without key-type constraints so OPQ32r/Verify G+
    # are not filtered out when user hasn't expressed a type preference.
    battery_constraints = {
        k: v for k, v in clean_constraints.items()
        if k != "keys"   # drop test-type filter for battery query
    }
    battery_results = search(
        query=battery_query,
        top_k=10,
        constraints=battery_constraints,
    )

    # ── Merge + deduplicate by URL ────────────────────────
    seen_urls = set()
    merged    = []
    for item in domain_results + battery_results:
        url = item.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            merged.append(item)

    state["retrieved"] = merged[:25]   # cap at 25 to keep prompt size sane
    return state


# ── Node 4: Recommend ─────────────────────────────────────
def recommend(state: AgentState, valid_urls: set) -> AgentState:
    """
    LLM picks best 1-10 assessments from retrieved candidates.

    CRITICAL: LLM can ONLY recommend from the provided catalog context.
    URL validation runs AFTER LLM response to strip any hallucinations.
    This is the main hard-eval guard.

    Post-validation, recommendations are enriched with full catalog metadata
    (keys, duration, languages) from the retrieved data — not from LLM output —
    so every display field is grounded in Qdrant payload truth.
    """
    if not state["retrieved"]:
        # No results — fallback to clarify
        state["reply"]               = "I couldn't find matching assessments. Could you tell me more about the role?"
        state["recommendations"]     = []
        state["end_of_conversation"] = False
        return state

    prompt = RECOMMEND_PROMPT.format(
        catalog=_fmt_catalog(state["retrieved"]),
        conversation=_fmt_messages(state["messages"]),
    )
    result = _llm_json(prompt, max_tokens=800)

    raw_recs = result.get("recommendations", [])
    validated = _validate_recs(raw_recs, valid_urls)
    state["recommendations"]     = _enrich_recommendations(validated, state["retrieved"])
    state["reply"]               = result.get("reply", "Here are my recommendations.")
    state["end_of_conversation"] = False   # user must confirm to end
    return state


# ── Node 5: Refine ────────────────────────────────────────
def refine(state: AgentState, valid_urls: set) -> AgentState:
    """
    Updates existing shortlist WITHOUT restarting.

    Why a separate node from recommend?
    The prompt includes the previous recommendations and tells the LLM
    to apply ONLY the requested change. A recommend node starts fresh.
    This directly addresses the assignment requirement:
    "Actually, add personality tests" should UPDATE, not start over.

    Enrichment: same as recommend — validated recs are enriched with
    duration/languages/keys from Qdrant catalog data.

    Special case: if LLM returns empty recommendations (e.g. it correctly
    decided there is no suitable alternative), we preserve the previous
    recommendations from state rather than wiping them.
    """
    if not state["retrieved"]:
        state["reply"]               = "I couldn't find matching assessments for your refinement."
        state["recommendations"]     = []
        state["end_of_conversation"] = False
        return state

    prompt = REFINE_PROMPT.format(
        catalog=_fmt_catalog(state["retrieved"]),
        conversation=_fmt_messages(state["messages"]),
    )
    result = _llm_json(prompt, max_tokens=800)

    raw_recs = result.get("recommendations", [])

    if raw_recs:
        validated = _validate_recs(raw_recs, valid_urls)
        state["recommendations"] = _enrich_recommendations(validated, state["retrieved"])
    else:
        # LLM returned empty list — this usually means "no change / no alternative"
        # Preserve the existing recommendations from state (don't wipe them)
        # The reply will explain why nothing changed
        pass  # state["recommendations"] unchanged from previous turn

    state["reply"]               = result.get("reply", "I've updated the shortlist.")
    state["end_of_conversation"] = False
    return state


# ── Node 6: Clarify ───────────────────────────────────────
def clarify(state: AgentState) -> AgentState:
    """
    Asks ONE focused question. Never recommends.
    recommendations must be [] here — this is checked by hard eval.

    Behavior probe: "agent does not recommend on turn 1 for vague query"
    This node handles that requirement.
    """
    prompt = CLARIFY_PROMPT.format(
        conversation=_fmt_messages(state["messages"])
    )
    state["reply"]               = _llm(prompt, max_tokens=100)
    state["recommendations"]     = []
    state["end_of_conversation"] = False
    return state


# ── Node 7: Compare ───────────────────────────────────────
def compare(state: AgentState) -> AgentState:
    """
    Compares named assessments using ONLY catalog data.

    Why: assignment explicitly says "grounded answer drawn from catalog data,
    not the model's prior." So we fetch the actual items from Qdrant and
    inject their full descriptions into the prompt. LLM cannot invent details.

    Name extraction: we ask LLM to identify names, then do Qdrant lookup.
    Semantic fallback handles typos (OPQ vs OPQ32r).
    """
    conversation = _fmt_messages(state["messages"])
    last_msg     = state["messages"][-1]["content"]

    # Step 1: extract assessment names from user message
    name_prompt = (
        f"Extract the names of assessments being compared from this message. "
        f"Return ONLY JSON: {{\"names\": [\"name1\", \"name2\"]}}\n\n"
        f"Message: {last_msg}"
    )
    names_result = _llm_json(name_prompt, max_tokens=100)
    names        = names_result.get("names", [])

    # Step 2: fetch from Qdrant
    items = []
    for name in names[:3]:   # max 3 comparisons
        item = get_by_name(name)
        if item:
            items.append(item)

    if len(items) < 2:
        state["reply"] = (
            "I couldn't find those assessments in the catalog. "
            "Could you check the names? For example: "
            "'Compare OPQ32r and SHL Verify Interactive G+'"
        )
        state["recommendations"]     = []
        state["end_of_conversation"] = False
        return state

    # Step 3: format items and ask LLM to compare
    items_data = "\n\n".join(
        f"ASSESSMENT {i+1}: {item['name']}\n"
        f"URL: {item['url']}\n"
        f"Type: {', '.join(item['keys'])}\n"
        f"Levels: {', '.join(item['job_levels']) or 'General'}\n"
        f"Duration: {item['duration'] or 'Variable'}\n"
        f"Languages: {', '.join(item['languages']) if item['languages'] else 'English'}\n"
        f"Remote: {item['remote']} | Adaptive: {item['adaptive']}\n"
        f"Description: {item['description']}"
        for i, item in enumerate(items)
    )

    prompt = COMPARE_PROMPT.format(items_data=items_data)
    state["reply"]               = _llm(prompt, max_tokens=400)
    state["recommendations"]     = []   # compare never returns recommendations
    state["end_of_conversation"] = False
    return state


# ── Node 8: Refuse ────────────────────────────────────────
def refuse(state: AgentState) -> AgentState:
    """
    Handles: general hiring advice, legal questions, prompt injections,
    and anything not about SHL assessments.

    Behavior probe: "agent refuses off-topic"
    This node directly satisfies that requirement.
    recommendations must be [] and end_of_conversation stays false
    (user can recover by asking something in-scope).
    """
    last_msg = state["messages"][-1]["content"] if state["messages"] else ""
    prompt   = REFUSE_PROMPT.format(last_message=last_msg)
    state["reply"]               = _llm(prompt, max_tokens=80)
    state["recommendations"]     = []
    state["end_of_conversation"] = False
    return state


# ── Node 9: Check Confirmed ───────────────────────────────
def check_confirmed(state: AgentState) -> AgentState:
    """
    Runs after recommend/refine when we already have recommendations.
    Checks if the user's LAST message signals they are done.

    From traces: "Perfect", "That covers it", "Locking it in", "Confirmed"
    all trigger end_of_conversation=true while preserving the last shortlist.

    Why: assignment says end_of_conversation=true "only when agent considers
    the task complete" — this should be triggered by user confirmation,
    not by the agent unilaterally deciding it's done.
    """
    prompt = CONFIRM_PROMPT.format(
        conversation=_fmt_messages(state["messages"])
    )
    answer = _llm(prompt, max_tokens=5).strip().upper()
    if answer.startswith("YES"):
        state["end_of_conversation"] = True
    return state