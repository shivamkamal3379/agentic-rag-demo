import pytest

from core.types import Chunk, ScoredChunk
from retrieval.bm25 import tokenize
from retrieval.fusion import reciprocal_rank_fusion
from tests.fakes import fake_retriever


def sc(cid: str, score: float = 1.0) -> ScoredChunk:
    c = Chunk(id=cid, doc_id=cid, title=cid, section_path=cid, url="u", text=cid)
    return ScoredChunk(chunk=c, score=score)


def test_rrf_scores_match_formula():
    a = [sc("x"), sc("y"), sc("z")]
    b = [sc("y"), sc("w")]
    fused = reciprocal_rank_fusion([a, b], k=60)
    scores = {f.chunk.id: f.score for f in fused}
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["x"] == pytest.approx(1 / 61)
    assert scores["w"] == pytest.approx(1 / 62)
    assert fused[0].chunk.id == "y"  # found by both retrievers -> first


def test_rrf_is_deterministic_on_ties_and_respects_limit():
    fused = reciprocal_rank_fusion([[sc("b")], [sc("a")]], k=60, limit=1)
    assert [f.chunk.id for f in fused] == ["a"]


def test_rrf_ignores_raw_score_scale():
    # BM25 scores of 30 vs cosine of 0.3 must not matter, only ranks
    fused = reciprocal_rank_fusion([[sc("a", 30.0), sc("b", 29.0)], [sc("b", 0.3), sc("a", 0.2)]])
    assert fused[0].score == pytest.approx(fused[1].score)


def test_tokenize_keeps_identifiers_and_parts():
    toks = tokenize("How do I use add_conditional_edges?")
    assert "add_conditional_edges" in toks and "conditional" in toks
    assert "how" not in toks


def test_hybrid_pipeline_bm25_only_returns_cited_chunks():
    r = fake_retriever(top_k=2)
    res = r.search(["sqlite checkpointer restarts"])
    assert res.chunks[0].chunk.doc_id == "langgraph/persistence"
    assert len(res.chunks) <= 2


def test_pipeline_requires_a_retriever():
    r = fake_retriever()
    with pytest.raises(ValueError):
        r.search(["x"], r.config.with_(use_bm25=False, use_dense=False))


class StubBM25:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k):
        return [sc(i) for i in self.ids][:k]


class LastFirstReranker:
    """Moves the hybrid's last candidate to the top."""

    def rerank(self, queries, candidates, top_k):
        return ([candidates[-1]] + candidates[:-1])[:top_k]


def test_rerank_replace_vs_fused_with_hybrid_order():
    from retrieval.pipeline import HybridRetriever, RetrievalConfig

    cfg = RetrievalConfig(use_dense=False, rerank_top_n=4, top_k=4)
    r = HybridRetriever(StubBM25(["a", "b", "c", "d"]), None, LastFirstReranker(), cfg)
    replaced = [c.chunk.id for c in r.search(["q"], cfg.with_(rerank_fusion=False)).chunks]
    fused = [c.chunk.id for c in r.search(["q"], cfg.with_(rerank_fusion=True)).chunks]
    assert replaced == ["d", "a", "b", "c"]  # cross-encoder order wins outright
    assert fused[0] == "a"  # hybrid's #1 (cross-encoder's #2) stays on top
    assert sorted(fused) == ["a", "b", "c", "d"]


def test_rerank_only_touches_top_n():
    from retrieval.pipeline import HybridRetriever, RetrievalConfig

    cfg = RetrievalConfig(use_dense=False, rerank_top_n=2, rerank_fusion=False, top_k=4)
    r = HybridRetriever(StubBM25(["a", "b", "c", "d"]), None, LastFirstReranker(), cfg)
    assert [c.chunk.id for c in r.search(["q"]).chunks] == ["b", "a", "c", "d"]
