"""Cross-encoder reranking (default BAAI/bge-reranker-base, runs on CPU)."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from core.types import ScoredChunk


class Reranker(Protocol):
    def rerank(
        self, queries: list[str], candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length, device="cpu")

    def rerank(
        self, queries: list[str], candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        """Score every candidate against every query; a chunk's score is its best match.

        Taking the max over (rewritten query + sub-queries) lets a chunk that answers only one
        part of a multi-part question still rank highly.
        """
        if not candidates:
            return []
        pairs = [
            (q, f"{c.chunk.section_path}\n{c.chunk.text}") for q in queries for c in candidates
        ]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        n = len(candidates)
        best = [max(float(scores[qi * n + ci]) for qi in range(len(queries))) for ci in range(n)]
        out = []
        for c, s in zip(candidates, best, strict=True):
            c = c.model_copy(deep=True)
            c.score = s
            c.scores["rerank"] = s
            out.append(c)
        out.sort(key=lambda c: -c.score)
        return out[:top_k]


@lru_cache(maxsize=1)
def get_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name)
