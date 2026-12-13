from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrievable unit of text with enough metadata to cite it."""

    id: str
    doc_id: str  # e.g. "langgraph/interrupts"
    title: str
    section_path: str  # e.g. "Interrupts > Pause using interrupt"
    headings: list[str] = Field(default_factory=list)  # every heading the chunk covers
    url: str
    text: str
    n_tokens: int = 0


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)  # per-stage scores for debugging
