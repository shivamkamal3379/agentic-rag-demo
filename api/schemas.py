from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128, examples=["demo-1"])
    message: str = Field(min_length=1, max_length=4000)
    stream: bool = True


class ConfirmRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    approved: bool
    stream: bool = False


class Citation(BaseModel):
    n: int
    title: str
    section: str
    url: str


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class PendingAction(BaseModel):
    type: Literal["confirm_tool"] = "confirm_tool"
    tool: str
    args: dict[str, Any]
    message: str


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "awaiting_confirmation"]
    route: str | None = None
    answer: str | None = None
    citations: list[Citation] = []
    pending_action: PendingAction | None = None
    usage: Usage = Usage()
    latency_ms: float = 0.0


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    chunks_indexed: int
    vector_points: int | None
    llm_provider: str
    llm_model: str
