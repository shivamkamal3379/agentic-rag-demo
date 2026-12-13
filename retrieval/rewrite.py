"""LLM query rewriting.

`QueryPlan` turns a (possibly vague, possibly context-dependent) user message into a standalone
search query plus up to two sub-queries for multi-part questions. In the agent this is produced
by the router in the same LLM call that picks the route, so rewriting costs no extra round trip.
`rewrite_for_retry` is the corrective rewrite used when grading finds the first results weak.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from core.llm import LLMClient


class QueryPlan(BaseModel):
    search_query: str = Field(
        description="Standalone, specific search query for the docs. Resolve pronouns using the "
        "conversation. Expand vague wording into the technical terms the docs would use."
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Only for questions with several distinct parts: up to 2 extra queries, one per "
        "part. Empty for single-part questions.",
    )


REWRITE_SYSTEM = """You rewrite user questions into search queries for the LangChain / LangGraph \
documentation. Keep library names and API identifiers exactly. Output a standalone search_query \
and, only for multi-part questions, up to 2 sub_queries."""

RETRY_SYSTEM = """A documentation search returned weak results. Write ONE different search query \
that is more likely to find the answer: use other technical terms, the likely API name, or the \
concept the docs would file this under. Return only the query."""


def plan_queries(llm: LLMClient, question: str, history: str = "") -> QueryPlan:
    content = f"Conversation so far:\n{history}\n\nQuestion: {question}" if history else question
    plan = llm.structured(QueryPlan, [SystemMessage(REWRITE_SYSTEM), HumanMessage(content)])
    plan.sub_queries = plan.sub_queries[:2]
    return plan


class RetryQuery(BaseModel):
    query: str


def rewrite_for_retry(llm: LLMClient, question: str, failed_queries: list[str]) -> str:
    msg = f"Question: {question}\nQueries that found nothing useful: {failed_queries}"
    return llm.structured(RetryQuery, [SystemMessage(RETRY_SYSTEM), HumanMessage(msg)]).query
