"""Container entrypoint helper: download + ingest only if the index is missing."""

from __future__ import annotations

import time

from core.config import get_settings
from core.log import get_logger
from ingest import download, pipeline
from retrieval.vectorstore import QdrantStore, get_client

log = get_logger("bootstrap")


def _wait_for_qdrant(timeout_s: int = 90) -> QdrantStore:
    s = get_settings()
    deadline = time.time() + timeout_s
    while True:
        try:
            store = QdrantStore(get_client(s), s.qdrant_collection)
            store.client.get_collections()
            return store
        except Exception as e:  # connection refused while the container starts
            if time.time() > deadline:
                raise
            log.info("bootstrap.waiting_for_qdrant", error=str(e)[:80])
            time.sleep(2)


def main() -> None:
    s = get_settings()
    store = _wait_for_qdrant()
    has_points = store.client.collection_exists(s.qdrant_collection) and store.count() > 0
    has_chunks = (s.index_dir / pipeline.CHUNKS_FILE).exists()
    if has_points and has_chunks:
        log.info("bootstrap.index_present", points=store.count())
        return
    store.client.close()
    if not (s.raw_dir / "manifest.json").exists():
        download.download(s.raw_dir)
    pipeline.run(s.raw_dir, s.index_dir)


if __name__ == "__main__":
    main()
