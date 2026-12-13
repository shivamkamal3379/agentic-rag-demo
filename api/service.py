"""Runs the graph for one request and turns LangGraph's stream into API events."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.types import Command

from api.schemas import ChatResponse, Citation, PendingAction, Usage
from core.log import get_logger
from core.usage import UsageTracker

log = get_logger("api")

STREAMED_NODES = {"generate"}  # only the answer generator's tokens go to the client


class ChatService:
    def __init__(self, graph, model_name: str):
        self.graph = graph
        self.model_name = model_name

    @staticmethod
    def _config(thread_id: str, tracker: UsageTracker) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": [tracker],
            "run_name": "chat",
            "metadata": {"thread_id": thread_id},
        }

    def pending_interrupt(self, thread_id: str) -> dict[str, Any] | None:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        for intr in getattr(snap, "interrupts", ()) or ():
            return intr.value
        return None

    def history(self, thread_id: str) -> list[dict[str, str]]:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        msgs = (snap.values or {}).get("messages", [])
        return [
            {"role": "user" if m.type == "human" else "assistant", "content": m.content}
            for m in msgs
        ]

    def events(self, thread_id: str, graph_input: Any) -> Iterator[tuple[str, Any]]:
        """Yields ("token", str), ("step", node_name) and finally ("result", ChatResponse)."""
        tracker = UsageTracker()
        cfg = self._config(thread_id, tracker)
        t0 = time.perf_counter()
        for mode, payload in self.graph.stream(
            graph_input, cfg, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                chunk, meta = payload
                if (
                    isinstance(chunk, AIMessageChunk)
                    and meta.get("langgraph_node") in STREAMED_NODES
                    and isinstance(chunk.content, str)
                    and chunk.content
                ):
                    yield "token", chunk.content
            elif mode == "updates":
                for node in payload:
                    if not node.startswith("__"):
                        yield "step", node
        latency = (time.perf_counter() - t0) * 1000
        yield "result", self._result(thread_id, tracker, latency)

    def _result(self, thread_id: str, tracker: UsageTracker, latency_ms: float) -> ChatResponse:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        values = snap.values or {}
        usage = Usage(**tracker.summary(self.model_name))
        pending = None
        for intr in getattr(snap, "interrupts", ()) or ():
            pending = PendingAction(**intr.value)
            break
        resp = ChatResponse(
            thread_id=thread_id,
            status="awaiting_confirmation" if pending else "completed",
            route=values.get("route"),
            answer=None if pending else values.get("answer"),
            citations=[] if pending else [Citation(**c) for c in values.get("citations", [])],
            pending_action=pending,
            usage=usage,
            latency_ms=round(latency_ms, 1),
        )
        log.info(
            "chat.completed",
            thread_id=thread_id,
            status=resp.status,
            route=resp.route,
            latency_ms=resp.latency_ms,
            llm_calls=usage.llm_calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
        )
        return resp

    # convenience wrappers ---------------------------------------------------
    def chat_events(self, thread_id: str, message: str) -> Iterator[tuple[str, Any]]:
        return self.events(thread_id, {"messages": [HumanMessage(content=message)]})

    def confirm_events(self, thread_id: str, approved: bool) -> Iterator[tuple[str, Any]]:
        return self.events(thread_id, Command(resume={"approved": approved}))

    @staticmethod
    def collect(events: Iterator[tuple[str, Any]]) -> ChatResponse:
        result = None
        for kind, payload in events:
            if kind == "result":
                result = payload
        assert result is not None
        return result
