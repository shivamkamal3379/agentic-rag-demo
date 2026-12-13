"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over ranked lists L of 1 / (k + rank_L(d)), rank starting at 1.
Rank-based, so BM25 scores and cosine similarities never need to be calibrated against each other.
"""

from __future__ import annotations

from core.types import ScoredChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]], k: int = 60, limit: int | None = None
) -> list[ScoredChunk]:
    fused: dict[str, float] = {}
    best: dict[str, ScoredChunk] = {}
    for results in ranked_lists:
        for rank, sc in enumerate(results, start=1):
            cid = sc.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best:
                best[cid] = sc.model_copy(deep=True)
            else:
                best[cid].scores.update(sc.scores)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    out = []
    for cid in order[:limit] if limit else order:
        sc = best[cid]
        sc.score = fused[cid]
        sc.scores["rrf"] = fused[cid]
        out.append(sc)
    return out
