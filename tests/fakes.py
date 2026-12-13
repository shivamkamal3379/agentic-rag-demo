"""Test doubles: a scripted LLM and a tiny in-memory corpus."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from langchain_core.messages import BaseMessage

from agent.state import GradeResult, GroundingResult, RouteDecision
from core.types import Chunk
from retrieval.bm25 import BM25Index
from retrieval.pipeline import HybridRetriever, RetrievalConfig
from retrieval.rewrite import RetryQuery

CHUNKS = [
    Chunk(
        id="langgraph/interrupts::000",
        doc_id="langgraph/interrupts",
        title="Interrupts",
        section_path="Interrupts > Pause using interrupt",
        url="https://docs.example/interrupts",
        text="Call interrupt() inside a node to pause the graph. You need a checkpointer and a "
        "thread_id. Resume with Command(resume=value).",
    ),
    Chunk(
        id="langgraph/persistence::000",
        doc_id="langgraph/persistence",
        title="Persistence",
        section_path="Persistence > Checkpointers",
        url="https://docs.example/persistence",
        text="Checkpointers save graph state at every super-step. SqliteSaver persists threads "
        "to a SQLite file so they survive restarts.",
    ),
    Chunk(
        id="langchain/models::000",
        doc_id="langchain/models",
        title="Models",
        section_path="Models > Structured output",
        url="https://docs.example/models",
        text="Use with_structured_output to make a chat model return a Pydantic object.",
    ),
]


def fake_retriever(top_k: int = 3) -> HybridRetriever:
    return HybridRetriever(
        BM25Index(CHUNKS),
        None,
        None,
        RetrievalConfig(use_dense=False, use_rerank=False, top_k=top_k),
    )


def _last_human(messages: list[BaseMessage]) -> str:
    return str(messages[-1].content)


class ScriptedLLM:
    """Deterministic LLMClient. Each behaviour can be overridden per test."""

    model_name = "fake-model"

    def __init__(
        self,
        route: Callable[[str], RouteDecision] | None = None,
        grade: Callable[[str], list[int]] | None = None,
        answer: Callable[[str], str] | None = None,
        grounded: Callable[[str], bool] | None = None,
    ):
        self.route = route or default_route
        self.grade = grade or (lambda prompt: [1])
        self.answer = answer or (lambda prompt: "Use interrupt() with a checkpointer [1].")
        self.grounded = grounded or (lambda prompt: True)
        self.calls: list[str] = []

    def structured(self, schema: type, messages: list[BaseMessage]) -> Any:
        prompt = _last_human(messages)
        self.calls.append(schema.__name__)
        if schema is RouteDecision:
            return self.route(prompt)
        if schema is GradeResult:
            return GradeResult(relevant=self.grade(prompt))
        if schema is GroundingResult:
            ok = self.grounded(prompt)
            return GroundingResult(grounded=ok, unsupported_claims=[] if ok else ["made-up claim"])
        if schema is RetryQuery:
            return RetryQuery(query="checkpointer thread persistence")
        raise AssertionError(f"unexpected schema {schema}")

    def complete(self, messages: list[BaseMessage]) -> str:
        self.calls.append("complete")
        return self.answer(_last_human(messages))


def default_route(prompt: str) -> RouteDecision:
    latest = prompt.split("Latest message:")[-1].lower()
    if re.search(r"\b(hi|hello|thanks)\b", latest) and "?" not in latest:
        return RouteDecision(route="smalltalk", reason="greeting", direct_reply="Hello!")
    if "ticket" in latest:
        return RouteDecision(
            route="tool",
            reason="ticket request",
            tool_name="create_ticket",
            ticket_title="Docs search is slow",
            ticket_description="User reports slow search",
            ticket_priority="high",
        )
    if latest.strip() in ("it broke", "help"):
        return RouteDecision(route="clarify", reason="vague", direct_reply="What broke exactly?")
    return RouteDecision(route="docs", reason="question", search_query=latest.strip())
