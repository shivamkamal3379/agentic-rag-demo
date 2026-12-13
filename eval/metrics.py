"""Pure metric functions (unit-tested)."""

from __future__ import annotations

import re
from statistics import median

from core.types import Chunk


def _norm(s: str) -> str:
    return re.sub(r"[`*_]", "", s).strip().lower()


def chunk_matches_doc(chunk: Chunk, expected_docs: list[str]) -> bool:
    return chunk.doc_id in expected_docs


def chunk_matches_section(chunk: Chunk, doc_id: str, section: str) -> bool:
    """A chunk covers a section if it is from that doc and the heading is one it contains
    or one of its ancestors (sub-headings like #### are chunked under their parent)."""
    if chunk.doc_id != doc_id:
        return False
    target = _norm(section)
    names = [_norm(h) for h in chunk.headings] + [_norm(p) for p in chunk.section_path.split(" > ")]
    return target in names


def first_relevant_rank(chunks: list[Chunk], expected_docs: list[str]) -> int | None:
    for i, c in enumerate(chunks, start=1):
        if chunk_matches_doc(c, expected_docs):
            return i
    return None


def hit_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def section_hit_at_k(chunks: list[Chunk], targets: list[tuple[str, str]], k: int) -> float:
    """1 if any expected (doc, section) is covered in the top k."""
    return float(any(chunk_matches_section(c, d, s) for c in chunks[:k] for d, s in targets))


def full_recall_at_k(chunks: list[Chunk], expected_docs: list[str], k: int) -> float:
    """For multi-hop: fraction of expected docs present in the top k."""
    if not expected_docs:
        return 0.0
    found = {c.doc_id for c in chunks[:k]} & set(expected_docs)
    return len(found) / len(set(expected_docs))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if p == 50:
        return float(median(values))
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return float(s[idx])


def section_targets(row: dict) -> list[tuple[str, str]]:
    """Pair each expected section with the doc(s) it may come from.

    The golden file lists sections and docs separately; when counts match they are paired by
    position, otherwise every section is tried against every doc.
    """
    docs, secs = row["expected_doc_ids"], row["expected_sections"]
    if len(docs) == len(secs):
        return list(zip(docs, secs, strict=True))
    return [(d, s) for d in docs for s in secs]
