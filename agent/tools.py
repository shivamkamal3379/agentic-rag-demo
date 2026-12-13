"""Agent tools.

- search_docs: read-only, runs the hybrid retriever.
- create_ticket: side-effecting (appends a JSON ticket to a local file). The graph only calls it
  after a human approves via a LangGraph interrupt; see agent/nodes.py::tool_executor.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.config import get_settings

_lock = threading.Lock()


class TicketArgs(BaseModel):
    title: str = Field(description="Short summary of the issue, under 80 characters")
    description: str = Field(description="What the user needs, with any relevant details")
    priority: Literal["low", "medium", "high"] = "medium"


class ToolResult(BaseModel):
    ok: bool
    tool: str
    data: dict = Field(default_factory=dict)
    error: str | None = None


def _find_by_key(path: Path, key: str) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        for line in f:
            if key in line:
                t = json.loads(line)
                if t.get("idempotency_key") == key:
                    return t
    return None


def create_ticket(
    args: TicketArgs, idempotency_key: str | None = None, path: Path | None = None
) -> ToolResult:
    """Append a ticket to a JSONL file. Returns ok=True only after the write is flushed.

    A LangGraph node re-runs from the top when resumed, so the idempotency key (minted once by
    the router and stored in graph state) guarantees a resumed/retried run never writes twice.
    """
    path = path or get_settings().tickets_path
    key = idempotency_key or uuid.uuid4().hex
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock:
            existing = _find_by_key(path, key)
            if existing:
                return ToolResult(
                    ok=True, tool="create_ticket", data={**existing, "duplicate": True}
                )
            ticket = {
                "id": f"TCK-{uuid.uuid4().hex[:8].upper()}",
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "idempotency_key": key,
                **args.model_dump(),
            }
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ticket) + "\n")
                f.flush()
    except OSError as e:
        return ToolResult(ok=False, tool="create_ticket", error=str(e))
    return ToolResult(ok=True, tool="create_ticket", data=ticket)


def search_docs(retriever, query: str, k: int = 5) -> ToolResult:
    res = retriever.search([query], retriever.config.with_(top_k=k))
    hits = [
        {"title": c.chunk.title, "section": c.chunk.section_path, "url": c.chunk.url}
        for c in res.chunks
    ]
    return ToolResult(ok=True, tool="search_docs", data={"query": query, "results": hits})


# Tools that change the outside world and therefore need human confirmation.
REQUIRES_CONFIRMATION = {"create_ticket"}
