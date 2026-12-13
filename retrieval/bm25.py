"""BM25 keyword index over chunks. Rebuilt in memory from chunks.jsonl at load (fast, no pickle)."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from core.types import Chunk, ScoredChunk

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "a an and are as at be by can do does for from how i if in into is it its of on or that the "
    "this to was what when where which who why will with you your use using".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word/identifier tokens. Identifiers like `add_conditional_edges` are kept whole
    and also split into parts, so both `add_conditional_edges` and `conditional` match."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        if "_" in tok:
            out.extend(p for p in tok.split("_") if p and p not in _STOP)
    return out


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        corpus = [tokenize(f"{c.title} {c.section_path} {c.text}") for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 30) -> list[ScoredChunk]:
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            ScoredChunk(
                chunk=self.chunks[i], score=float(scores[i]), scores={"bm25": float(scores[i])}
            )
            for i in top
            if scores[i] > 0
        ]
