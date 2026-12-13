"""FastAPI app.

POST /chat          {thread_id, message, stream}   -> SSE (token/step/result events) or JSON
POST /chat/confirm  {thread_id, approved, stream}  -> resumes a graph paused for confirmation
GET  /threads/{id}  conversation history
GET  /health
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from api.schemas import ChatRequest, ChatResponse, ConfirmRequest, HealthResponse
from api.service import ChatService
from core.config import get_settings
from core.log import configure_logging, get_logger

log = get_logger("api")


def _sse(events: Iterator[tuple[str, Any]]) -> Iterator[dict[str, str]]:
    for kind, payload in events:
        data = payload.model_dump_json() if kind == "result" else json.dumps(payload)
        yield {"event": kind, "data": data}


def create_app(service: ChatService | None = None, health: dict | None = None) -> FastAPI:
    """`service`/`health` can be injected (tests). Otherwise real components load at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        if service is not None:
            app.state.service = service
            app.state.health = health or {"chunks": 0, "points": None}
            yield
            return
        from agent.graph import build_graph, sqlite_checkpointer
        from core.llm import get_llm
        from retrieval.pipeline import build_retriever

        s = get_settings()
        retriever = build_retriever(s)
        llm = get_llm(s)
        graph = build_graph(llm, retriever, sqlite_checkpointer(s.checkpoint_db), s)
        app.state.service = ChatService(graph, llm.model_name)
        points = None
        try:
            points = retriever.dense.store.count() if retriever.dense else None
        except Exception as e:  # pragma: no cover - surfaced by /health
            log.warning("health.qdrant_unavailable", error=str(e))
        app.state.health = {
            "chunks": len(retriever.bm25.chunks) if retriever.bm25 else 0,
            "points": points,
        }
        log.info(
            "api.ready",
            chunks=app.state.health["chunks"],
            provider=s.llm_provider,
            model=s.llm_model,
        )
        yield

    app = FastAPI(title="agentic-rag-demo", version="0.1.0", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health_check(request: Request) -> HealthResponse:
        s = get_settings()
        h = request.app.state.health
        ok = h["chunks"] > 0 and (h["points"] is None or h["points"] > 0)
        return HealthResponse(
            status="ok" if ok else "degraded",
            chunks_indexed=h["chunks"],
            vector_points=h["points"],
            llm_provider=s.llm_provider,
            llm_model=s.llm_model,
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request):
        svc: ChatService = request.app.state.service
        if svc.pending_interrupt(req.thread_id) is not None:
            raise HTTPException(
                409, "This thread is waiting for /chat/confirm before new messages."
            )
        events = svc.chat_events(req.thread_id, req.message)
        if req.stream:
            return EventSourceResponse(_sse(events))
        return svc.collect(events)

    @app.post("/chat/confirm", response_model=ChatResponse)
    def confirm(req: ConfirmRequest, request: Request):
        svc: ChatService = request.app.state.service
        if svc.pending_interrupt(req.thread_id) is None:
            raise HTTPException(409, "Nothing to confirm on this thread.")
        events = svc.confirm_events(req.thread_id, req.approved)
        if req.stream:
            return EventSourceResponse(_sse(events))
        return svc.collect(events)

    @app.get("/threads/{thread_id}")
    def thread(thread_id: str, request: Request) -> dict[str, Any]:
        svc: ChatService = request.app.state.service
        return {
            "thread_id": thread_id,
            "messages": svc.history(thread_id),
            "pending_action": svc.pending_interrupt(thread_id),
        }

    return app


app = create_app()
