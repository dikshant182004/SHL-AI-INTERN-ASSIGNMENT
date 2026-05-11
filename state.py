"""
graph/state.py
──────────────
LangGraph state definition.
Everything the agent needs between nodes lives here.
Stateless per request — rebuilt fresh from the incoming messages on every /chat call.
"""

from typing import TypedDict, Optional


class AgentState(TypedDict):
    # ── Input ─────────────────────────────────────────────
    messages:            list[dict]      # full conversation history [{role, content}]

    # ── Routing ───────────────────────────────────────────
    intent:              Optional[str]   # CLARIFY | RECOMMEND | REFINE | COMPARE | REFUSE

    # ── Retrieval ─────────────────────────────────────────
    search_query:        str             # built from conversation for vector search
    constraints:         dict            # {job_levels, keys, remote, adaptive, max_duration}
    retrieved:           list[dict]      # top-N candidates from Qdrant

    # ── Output ────────────────────────────────────────────
    recommendations:     list[dict]      # [{name, url, test_type}] — 1-10 or []
    reply:               str             # agent's natural language reply
    end_of_conversation: bool            # true only when task is fully complete