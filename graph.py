"""
graph/graph.py
──────────────
Assembles the LangGraph agent graph.

Flow:
                        ┌─────────────┐
                        │  START      │
                        └──────┬──────┘
                               │
                    ┌──────────▼──────────┐
                    │  classify_intent    │
                    └──────────┬──────────┘
                               │
          ┌────────────────────┼──────────────────────┐
          │                    │                       │
     CLARIFY              RECOMMEND/REFINE         COMPARE/REFUSE
          │                    │                       │
    ┌─────▼──────┐   ┌─────────▼──────────┐    ┌──────▼──────┐
    │  clarify   │   │ extract_constraints │    │compare/refuse│
    └─────┬──────┘   └─────────┬──────────┘    └──────┬───────┘
          │                    │                        │
         END          ┌────────▼────────┐              END
                      │    retrieve     │
                      └────────┬────────┘
                               │
                    ┌──────────┴───────────┐
                    │                      │
              ┌─────▼──────┐       ┌───────▼────┐
              │  recommend │       │   refine   │
              └─────┬──────┘       └───────┬────┘
                    └──────────┬───────────┘
                               │
                   ┌───────────▼──────────┐
                   │   check_confirmed    │
                   └───────────┬──────────┘
                               │
                              END

Why this structure:
  - extract_constraints + retrieve are SHARED by both recommend and refine
    (DRY — no duplicated retrieval logic)
  - check_confirmed runs after EVERY recommend/refine so end_of_conversation
    is always evaluated, not just on explicit "done" turns
  - compare/refuse go directly to END — they never retrieve
  - clarify goes directly to END — it never retrieves or recommends
"""

from functools import partial
from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import (
    classify_intent, extract_constraints, retrieve,
    recommend, refine, clarify, compare, refuse, check_confirmed,
)
from retriever import get_valid_urls


def build_graph():
    """
    Build and compile the LangGraph agent graph.
    Called once at FastAPI startup — compilation is cached.
    valid_urls loaded at build time so validation is instant at runtime.
    """
    valid_urls = get_valid_urls()

    # Bind valid_urls into recommend/refine via partial
    # LangGraph nodes must have signature (state) -> state
    _recommend = partial(recommend, valid_urls=valid_urls)
    _refine    = partial(refine,    valid_urls=valid_urls)

    g = StateGraph(AgentState)

    # ── Register nodes ────────────────────────────────────
    g.add_node("classify_intent",     classify_intent)
    g.add_node("extract_constraints", extract_constraints)
    g.add_node("retrieve",            retrieve)
    g.add_node("recommend",           _recommend)
    g.add_node("refine",              _refine)
    g.add_node("clarify",             clarify)
    g.add_node("compare",             compare)
    g.add_node("refuse",              refuse)
    g.add_node("check_confirmed",     check_confirmed)

    # ── Entry point ───────────────────────────────────────
    g.set_entry_point("classify_intent")

    # ── Conditional routing after classify ───────────────
    def route_from_classify(state: AgentState) -> str:
        intent = state.get("intent", "CLARIFY")
        return {
            "CLARIFY":   "clarify",
            "RECOMMEND": "extract_constraints",
            "REFINE":    "extract_constraints",
            "COMPARE":   "compare",
            "REFUSE":    "refuse",
        }.get(intent, "clarify")

    g.add_conditional_edges(
        "classify_intent",
        route_from_classify,
        {
            "clarify":             "clarify",
            "extract_constraints": "extract_constraints",
            "compare":             "compare",
            "refuse":              "refuse",
        },
    )

    # ── After extract_constraints, always retrieve ────────
    g.add_edge("extract_constraints", "retrieve")

    # ── After retrieve, route to recommend or refine ──────
    def route_from_retrieve(state: AgentState) -> str:
        return "recommend" if state.get("intent") == "RECOMMEND" else "refine"

    g.add_conditional_edges(
        "retrieve",
        route_from_retrieve,
        {
            "recommend": "recommend",
            "refine":    "refine",
        },
    )

    # ── After recommend/refine → check_confirmed ──────────
    g.add_edge("recommend",    "check_confirmed")
    g.add_edge("refine",       "check_confirmed")

    # ── Terminal nodes → END ──────────────────────────────
    g.add_edge("check_confirmed", END)
    g.add_edge("clarify",         END)
    g.add_edge("compare",         END)
    g.add_edge("refuse",          END)

    return g.compile()


# Compile once at module import — cached for all requests
agent_graph = build_graph()