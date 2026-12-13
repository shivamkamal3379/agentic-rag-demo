"""Graph nodes. Each node is a method on `AgentNodes`, which holds the LLM client and retriever,
so tests can inject fakes without patching globals."""

from __future__ import annotations

import re
import uuid
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from agent.prompts import (
    GENERATOR_SYSTEM,
    GRADER_SYSTEM,
    GROUNDING_SYSTEM,
    IDK,
    ROUTER_SYSTEM,
)
from agent.state import AgentState, GradeResult, GroundingResult, RouteDecision
from agent.tools import REQUIRES_CONFIRMATION, TicketArgs, ToolResult, create_ticket, search_docs
from core.config import Settings, get_settings
from core.llm import LLMClient
from core.types import ScoredChunk
from retrieval.pipeline import HybridRetriever
from retrieval.rewrite import rewrite_for_retry

MAX_GEN_ATTEMPTS = 2
MAX_RETRIEVAL_RETRIES = 1
HISTORY_TURNS = 6


def _text(m: AnyMessage) -> str:
    c = m.content
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if isinstance(b, dict))
    return str(c)


def format_history(messages: list[AnyMessage], limit: int = HISTORY_TURNS) -> str:
    lines = []
    for m in messages[-limit:]:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        lines.append(f"{role}: {_text(m)[:600]}")
    return "\n".join(lines)


def format_sources(docs: list[dict[str, Any]]) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        c = d["chunk"]
        parts.append(f"[{i}] {c['section_path']}\n{c['text']}")
    return "\n\n".join(parts)


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})


class AgentNodes:
    def __init__(
        self, llm: LLMClient, retriever: HybridRetriever, settings: Settings | None = None
    ):
        self.llm = llm
        self.retriever = retriever
        self.s = settings or get_settings()

    # ------------------------------------------------------------------ router
    def router(self, state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        question = _text(messages[-1])
        history = format_history(messages[:-1])
        prompt = (
            f"Conversation so far:\n{history}\n\nLatest message: {question}"
            if history
            else question
        )
        d = self.llm.structured(RouteDecision, [SystemMessage(ROUTER_SYSTEM), HumanMessage(prompt)])

        update: dict[str, Any] = {
            # reset per-turn scratch so nothing leaks from the previous turn
            "question": question,
            "route": d.route,
            "queries": [],
            "documents": [],
            "retries": 0,
            "gen_attempts": 0,
            "answer": "",
            "grounded": None,
            "feedback": "",
            "pending_tool": None,
            "tool_result": None,
            "citations": [],
        }
        if d.route == "docs":
            if self.s.use_query_rewrite and d.search_query.strip():
                rewritten = [d.search_query, *d.sub_queries[:2]]
                keep = [question] if self.s.rewrite_keep_original else []
                update["queries"] = list(dict.fromkeys(keep + rewritten))
            else:
                update["queries"] = [question]
        elif d.route == "tool":
            name = d.tool_name or "create_ticket"
            if name == "search_docs":
                args: dict[str, Any] = {"query": d.search_query or question}
            else:
                args = TicketArgs(
                    title=(d.ticket_title or question)[:80],
                    description=d.ticket_description or question,
                    priority=d.ticket_priority,
                ).model_dump()
            update["pending_tool"] = {
                "name": name,
                "args": args,
                "idempotency_key": uuid.uuid4().hex,
            }
        else:  # smalltalk / clarify
            update["answer"] = d.direct_reply or (
                "Could you tell me a bit more about what you're trying to do?"
                if d.route == "clarify"
                else "Hi! Ask me anything about LangChain or LangGraph."
            )
        return update

    # --------------------------------------------------------------- retrieval
    def retrieve(self, state: AgentState) -> dict[str, Any]:
        res = self.retriever.search(state["queries"])
        new = [c.model_dump() for c in res.chunks]
        # on a retry keep the passages already judged relevant, then add new ones
        seen = {d["chunk"]["id"] for d in state.get("documents", [])}
        docs = list(state.get("documents", [])) + [d for d in new if d["chunk"]["id"] not in seen]
        return {"documents": docs}

    def grade_documents(self, state: AgentState) -> dict[str, Any]:
        docs = state.get("documents", [])
        if not docs:
            return {"documents": []}
        msg = f"Question: {state['question']}\n\nPassages:\n\n{format_sources(docs)}"
        g = self.llm.structured(GradeResult, [SystemMessage(GRADER_SYSTEM), HumanMessage(msg)])
        keep = [docs[i - 1] for i in sorted(set(g.relevant)) if 1 <= i <= len(docs)]
        return {"documents": keep}

    def route_after_grading(self, state: AgentState) -> str:
        if len(state.get("documents", [])) >= self.s.min_relevant_docs:
            return "generate"
        if state.get("retries", 0) < MAX_RETRIEVAL_RETRIES:
            return "rewrite_query"
        return "refuse"

    def rewrite_query(self, state: AgentState) -> dict[str, Any]:
        q = rewrite_for_retry(self.llm, state["question"], state.get("queries", []))
        return {"queries": [q], "retries": state.get("retries", 0) + 1}

    # -------------------------------------------------------------- generation
    def generate(self, state: AgentState) -> dict[str, Any]:
        docs = state["documents"]
        system = GENERATOR_SYSTEM
        if state.get("feedback"):
            system += f"\n\nA previous draft contained unsupported claims; do not repeat them: {state['feedback']}"
        user = (
            f"Sources:\n\n{format_sources(docs)}\n\n"
            f"Question: {state['question']}\n(Search queries used: {'; '.join(state['queries'])})"
        )
        answer = self.llm.complete([SystemMessage(system), HumanMessage(user)]).strip()
        return {"answer": answer, "gen_attempts": state.get("gen_attempts", 0) + 1}

    def hallucination_check(self, state: AgentState) -> dict[str, Any]:
        answer = state["answer"]
        if answer.startswith(IDK[:20]):
            return {"grounded": True}
        msg = f"Sources:\n\n{format_sources(state['documents'])}\n\nAnswer:\n{answer}"
        g = self.llm.structured(
            GroundingResult, [SystemMessage(GROUNDING_SYSTEM), HumanMessage(msg)]
        )
        return {"grounded": g.grounded, "feedback": "; ".join(g.unsupported_claims)}

    def route_after_check(self, state: AgentState) -> str:
        if state.get("grounded"):
            return "finalize"
        if state.get("gen_attempts", 0) < MAX_GEN_ATTEMPTS:
            return "generate"
        return "refuse"

    def refuse(self, state: AgentState) -> dict[str, Any]:
        return {"answer": IDK, "documents": [], "grounded": True}

    # ------------------------------------------------------------------- tools
    def tool_executor(self, state: AgentState) -> dict[str, Any]:
        tool = state["pending_tool"] or {}
        name, args = tool.get("name"), tool.get("args", {})

        if name in REQUIRES_CONFIRMATION:
            # Pauses the graph; the API returns this payload and resumes with Command(resume=...).
            decision = interrupt(
                {
                    "type": "confirm_tool",
                    "tool": name,
                    "args": args,
                    "message": f"I'm about to run `{name}` with these details. Confirm?",
                }
            )
            approved = decision.get("approved") if isinstance(decision, dict) else bool(decision)
            if not approved:
                result = ToolResult(ok=False, tool=name, error="cancelled by user")
            else:
                result = create_ticket(
                    TicketArgs(**args), idempotency_key=tool.get("idempotency_key")
                )
        elif name == "search_docs":
            result = search_docs(self.retriever, args.get("query", state["question"]))
        else:
            result = ToolResult(ok=False, tool=str(name), error="unknown tool")

        return {"tool_result": result.model_dump(), "answer": describe_tool_result(result)}

    def respond_direct(self, state: AgentState) -> dict[str, Any]:
        return {}

    # ---------------------------------------------------------------- finalize
    def finalize(self, state: AgentState) -> dict[str, Any]:
        answer = state.get("answer") or IDK
        citations = []
        docs = state.get("documents", [])
        if state.get("route") == "docs" and docs:
            for n in cited_numbers(answer):
                if 1 <= n <= len(docs):
                    c = ScoredChunk.model_validate(docs[n - 1]).chunk
                    citations.append(
                        {"n": n, "title": c.title, "section": c.section_path, "url": c.url}
                    )
        return {"citations": citations, "messages": [AIMessage(content=answer)]}


def describe_tool_result(r: ToolResult) -> str:
    """Deterministic, never LLM-written: the agent can't claim success the tool didn't report."""
    if r.tool == "create_ticket":
        if r.ok:
            t = r.data
            dup = " (already existed; not created twice)" if t.get("duplicate") else ""
            return (
                f"Ticket **{t['id']}** was created{dup}: \"{t['title']}\" "
                f"(priority: {t['priority']})."
            )
        if r.error == "cancelled by user":
            return "Okay, I did not create the ticket."
        return f"I couldn't create the ticket ({r.error}). Nothing was saved."
    if r.tool == "search_docs" and r.ok:
        rows = [f"- [{h['section']}]({h['url']})" for h in r.data.get("results", [])]
        return "Here are the most relevant doc sections:\n" + "\n".join(rows) if rows else IDK
    return f"The tool failed: {r.error}"
