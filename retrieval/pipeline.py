"""Hybrid retrieval pipeline: (BM25 ‖ dense) per query -> RRF -> cross-encoder rerank -> top-k.

Every stage can be switched off, which is how the eval ablations are produced.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from core.config import Settings, get_settings
from core.types import Chunk, ScoredChunk
from retrieval.bm25 import BM25Index
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.rerank import Reranker


@dataclass(frozen=True)
class RetrievalConfig:
    use_bm25: bool = True
    use_dense: bool = True
    use_rerank: bool = True
    candidates: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 10
    rerank_fusion: bool = True
    top_k: int = 5

    @classmethod
    def from_settings(cls, s: Settings | None = None) -> RetrievalConfig:
        s = s or get_settings()
        return cls(
            use_bm25=s.use_bm25,
            use_dense=s.use_dense,
            use_rerank=s.use_rerank,
            candidates=s.retrieval_candidates,
            rrf_k=s.rrf_k,
            rerank_top_n=s.rerank_top_n,
            rerank_fusion=s.rerank_fusion,
            top_k=s.final_top_k,
        )

    def with_(self, **kw) -> RetrievalConfig:
        return replace(self, **kw)


@dataclass
class RetrievalResult:
    queries: list[str]
    chunks: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


class DenseSearcher:
    """Embeds the query and searches Qdrant."""

    def __init__(self, embedder, store):
        self.embedder = embedder
        self.store = store

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return self.store.search(self.embedder.embed_query(query), k)


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Index | None,
        dense: DenseSearcher | None,
        reranker: Reranker | None,
        config: RetrievalConfig | None = None,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.config = config or RetrievalConfig()

    def search(self, queries: list[str], config: RetrievalConfig | None = None) -> RetrievalResult:
        cfg = config or self.config
        queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
        t: dict[str, float] = {}
        lists: list[list[ScoredChunk]] = []

        t0 = time.perf_counter()
        if cfg.use_bm25 and self.bm25 is not None:
            lists += [self.bm25.search(q, cfg.candidates) for q in queries]
        t["bm25"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if cfg.use_dense and self.dense is not None:
            lists += [self.dense.search(q, cfg.candidates) for q in queries]
        t["dense"] = (time.perf_counter() - t0) * 1000

        if not lists:
            raise ValueError("No retriever enabled (both BM25 and dense are off)")

        # A single list keeps its native order; several are fused with RRF.
        fused = lists[0] if len(lists) == 1 else reciprocal_rank_fusion(lists, k=cfg.rrf_k)

        t0 = time.perf_counter()
        if cfg.use_rerank and self.reranker is not None:
            head = fused[: cfg.rerank_top_n]
            reranked = self.reranker.rerank(queries, head, len(head))
            if cfg.rerank_fusion:
                reranked = reciprocal_rank_fusion([reranked, head], k=cfg.rrf_k)
            final = (reranked + fused[cfg.rerank_top_n :])[: cfg.top_k]
        else:
            final = fused[: cfg.top_k]
        t["rerank"] = (time.perf_counter() - t0) * 1000
        return RetrievalResult(queries=queries, chunks=final, timings_ms=t)


def build_retriever(
    settings: Settings | None = None, chunks: list[Chunk] | None = None
) -> HybridRetriever:
    """Wire up the real retriever from built indexes (run `make ingest` first)."""
    from ingest.embed import get_embedder
    from ingest.pipeline import load_chunks
    from retrieval.rerank import get_reranker
    from retrieval.vectorstore import QdrantStore, get_client

    s = settings or get_settings()
    chunks = chunks if chunks is not None else load_chunks(s.index_dir)
    bm25 = BM25Index(chunks)
    dense = DenseSearcher(get_embedder(s), QdrantStore(get_client(s), s.qdrant_collection))
    reranker = get_reranker(s.reranker_model) if s.use_rerank else None
    return HybridRetriever(bm25, dense, reranker, RetrievalConfig.from_settings(s))
