from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Route = Literal["docs", "tool", "smalltalk", "clarify"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # persisted conversation
    # --- per-turn scratch (reset by the router every turn) ---
    question: str
    route: Route
    queries: list[str]
    documents: list[dict[str, Any]]  # ScoredChunk.model_dump()
    retries: int
    gen_attempts: int
    answer: str
    grounded: bool | None
    feedback: str
    pending_tool: dict[str, Any] | None
    tool_result: dict[str, Any] | None
    citations: list[dict[str, Any]]


class RouteDecision(BaseModel):
    """Router output. One LLM call decides the route AND rewrites the query."""

    route: Route = Field(
        description="docs: a question the LangChain/LangGraph docs could answer. "
        "tool: the user asks to create/file/open a ticket or issue, or explicitly to search/list "
        "doc pages. smalltalk: greetings, thanks, chit-chat. clarify: too vague to search, "
        "with several very different readings."
    )
    reason: str = Field(description="One short sentence")
    search_query: str = Field(
        default="",
        description="For docs: a standalone, specific search query (resolve pronouns from the "
        "conversation, use the technical terms the docs would use).",
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="For docs questions with several distinct parts only: up to 2 extra queries.",
    )
    direct_reply: str = Field(
        default="",
        description="For smalltalk: a brief friendly reply. For clarify: one clarifying question.",
    )
    tool_name: Literal["create_ticket", "search_docs", ""] = ""
    ticket_title: str = ""
    ticket_description: str = ""
    ticket_priority: Literal["low", "medium", "high"] = "medium"


class GradeResult(BaseModel):
    relevant: list[int] = Field(
        description="Numbers of the passages that contain information useful for answering"
    )


class GroundingResult(BaseModel):
    grounded: bool = Field(description="True if every factual claim is supported by the sources")
    unsupported_claims: list[str] = Field(default_factory=list)
