"""LangGraph StateGraph wiring.

                   ┌──────────── smalltalk / clarify ───────────┐
START → router ────┼── tool → tool_executor (interrupt: confirm) ┼──→ finalize → END
                   └── docs → retrieve → grade_documents ─┬─ ok ──→ generate → hallucination_check ─┐
                              ↑                           ├─ weak → rewrite_query (once)            │
                              └───────────────────────────┘└─ still weak → refuse → finalize        │
                                                        generate ← not grounded (once) ←────────────┤
                                                                      grounded → finalize ←─────────┘
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import AgentNodes
from agent.state import AgentState
from core.config import Settings
from core.llm import LLMClient
from retrieval.pipeline import HybridRetriever


def build_graph(
    llm: LLMClient,
    retriever: HybridRetriever,
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
):
    n = AgentNodes(llm, retriever, settings)
    g = StateGraph(AgentState)

    g.add_node("router", n.router)
    g.add_node("retrieve", n.retrieve)
    g.add_node("grade_documents", n.grade_documents)
    g.add_node("rewrite_query", n.rewrite_query)
    g.add_node("generate", n.generate)
    g.add_node("hallucination_check", n.hallucination_check)
    g.add_node("refuse", n.refuse)
    g.add_node("tool_executor", n.tool_executor)
    g.add_node("respond_direct", n.respond_direct)
    g.add_node("finalize", n.finalize)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        lambda s: {"docs": "retrieve", "tool": "tool_executor"}.get(s["route"], "respond_direct"),
        ["retrieve", "tool_executor", "respond_direct"],
    )
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents", n.route_after_grading, ["generate", "rewrite_query", "refuse"]
    )
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", "hallucination_check")
    g.add_conditional_edges(
        "hallucination_check", n.route_after_check, ["finalize", "generate", "refuse"]
    )
    g.add_edge("refuse", "finalize")
    g.add_edge("tool_executor", "finalize")
    g.add_edge("respond_direct", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path):
    """Durable checkpointer so threads survive API restarts."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn)
