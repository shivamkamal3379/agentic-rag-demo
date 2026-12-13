"""Ingestion: raw MDX -> clean -> dedupe -> chunk -> embed -> Qdrant + chunks.jsonl (BM25 source).

python -m ingest.pipeline            # expects data/raw from `python -m ingest.download`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from core.config import get_settings
from core.log import get_logger
from core.types import Chunk
from ingest.chunking import chunk_markdown
from ingest.clean import clean_mdx, content_hash
from ingest.embed import get_embedder
from retrieval.vectorstore import QdrantStore, get_client

log = get_logger("ingest")

CHUNKS_FILE = "chunks.jsonl"


def build_chunks(raw_dir: Path) -> list[Chunk]:
    s = get_settings()
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    seen_docs: set[str] = set()
    seen_chunks: set[str] = set()
    chunks: list[Chunk] = []
    dup_docs = dup_chunks = 0

    for entry in manifest["docs"]:
        raw = (raw_dir / entry["file"]).read_text(encoding="utf-8")
        title, text = clean_mdx(raw)
        title = title or entry["doc_id"].rsplit("/", 1)[-1].replace("-", " ").title()
        if len(text) < 80:
            continue
        h = content_hash(text)
        if h in seen_docs:
            dup_docs += 1
            continue
        seen_docs.add(h)

        for i, rc in enumerate(
            chunk_markdown(
                text,
                title,
                min_tokens=s.chunk_min_tokens,
                max_tokens=s.chunk_max_tokens,
                overlap_tokens=s.chunk_overlap_tokens,
            )
        ):
            ch = content_hash(rc.text)
            if ch in seen_chunks or rc.n_tokens < 15:
                dup_chunks += 1
                continue
            seen_chunks.add(ch)
            chunks.append(
                Chunk(
                    id=f"{entry['doc_id']}::{i:03d}",
                    doc_id=entry["doc_id"],
                    title=title,
                    section_path=rc.section_path,
                    headings=rc.headings,
                    url=entry["url"],
                    text=rc.text,
                    n_tokens=rc.n_tokens,
                )
            )
    log.info(
        "ingest.chunked",
        docs=len(seen_docs),
        chunks=len(chunks),
        duplicate_docs=dup_docs,
        dropped_chunks=dup_chunks,
    )
    return chunks


def embedding_text(c: Chunk) -> str:
    # Prefix the heading path so the vector carries the section's context.
    return f"{c.section_path}\n\n{c.text}"


def save_chunks(chunks: list[Chunk], index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")


def load_chunks(index_dir: Path | None = None) -> list[Chunk]:
    path = (index_dir or get_settings().index_dir) / CHUNKS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make ingest` first.")
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def run(raw_dir: Path, index_dir: Path) -> None:
    s = get_settings()
    t0 = time.perf_counter()
    chunks = build_chunks(raw_dir)
    save_chunks(chunks, index_dir)

    embedder = get_embedder(s)
    vectors = embedder.embed_documents([embedding_text(c) for c in chunks])
    store = QdrantStore(get_client(s), s.qdrant_collection)
    store.recreate(embedder.dim)
    store.upsert(chunks, vectors)
    toks = sorted(c.n_tokens for c in chunks)
    log.info(
        "ingest.done",
        chunks=len(chunks),
        qdrant_points=store.count(),
        embedder=embedder.name,
        tokens_p50=toks[len(toks) // 2],
        tokens_p95=toks[int(len(toks) * 0.95)],
        seconds=round(time.perf_counter() - t0, 1),
    )


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=s.raw_dir)
    ap.add_argument("--index", type=Path, default=s.index_dir)
    args = ap.parse_args()
    run(args.raw, args.index)


if __name__ == "__main__":
    main()
