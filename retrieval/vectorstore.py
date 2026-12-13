"""Qdrant wrapper. Server mode when QDRANT_URL is set (docker-compose), embedded on-disk otherwise."""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from core.config import Settings, get_settings
from core.types import Chunk, ScoredChunk


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def get_client(settings: Settings | None = None) -> QdrantClient:
    s = settings or get_settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url, timeout=30)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.qdrant_path))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    def recreate(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 128) -> None:
        for i in range(0, len(chunks), batch):
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=point_id(c.id), vector=v, payload=c.model_dump())
                    for c, v in zip(chunks[i : i + batch], vectors[i : i + batch], strict=True)
                ],
            )

    def search(self, vector: list[float], k: int = 30) -> list[ScoredChunk]:
        res = self.client.query_points(self.collection, query=vector, limit=k, with_payload=True)
        return [
            ScoredChunk(
                chunk=Chunk(**p.payload), score=float(p.score), scores={"dense": float(p.score)}
            )
            for p in res.points
        ]

    def count(self) -> int:
        return self.client.count(self.collection).count
