import pytest

from core.types import Chunk
from eval import metrics as M


def ch(doc: str, path: str, headings=None) -> Chunk:
    return Chunk(
        id=doc, doc_id=doc, title="T", section_path=path, headings=headings or [], url="u", text=""
    )


def test_rank_hit_and_mrr():
    chunks = [ch("a", "A"), ch("b", "B"), ch("c", "C")]
    rank = M.first_relevant_rank(chunks, ["b", "z"])
    assert rank == 2
    assert M.hit_at_k(rank, 1) == 0 and M.hit_at_k(rank, 3) == 1
    assert M.reciprocal_rank(rank) == pytest.approx(0.5)
    assert M.reciprocal_rank(M.first_relevant_rank(chunks, ["z"])) == 0


def test_section_match_uses_headings_and_ancestors():
    c = ch("doc", "Title > Parent > Child", headings=["Child", "Sibling"])
    assert M.chunk_matches_section(c, "doc", "Parent")  # ancestor in path
    assert M.chunk_matches_section(c, "doc", "Sibling")  # packed into the same chunk
    assert M.chunk_matches_section(c, "doc", "`Child`")  # markdown formatting ignored
    assert not M.chunk_matches_section(c, "other", "Child")


def test_full_recall_and_targets():
    chunks = [ch("a", "A"), ch("x", "X")]
    assert M.full_recall_at_k(chunks, ["a", "b"], 5) == 0.5
    row = {"expected_doc_ids": ["a"], "expected_sections": ["s1", "s2"]}
    assert M.section_targets(row) == [("a", "s1"), ("a", "s2")]


def test_percentile():
    assert M.percentile([1, 2, 3, 4], 50) == 2.5
    assert M.percentile(list(range(1, 101)), 95) == 95
