"""Embedding backends. Local sentence-transformers by default; OpenAI behind EMBEDDING_PROVIDER."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from core.config import Settings, get_settings

# bge-*-en-v1.5 models are trained with this instruction on the query side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=len(texts) > 64
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(self.query_prefix + text, normalize_embeddings=True).tolist()


class OpenAIEmbedder:
    def __init__(self, model_name: str):
        from langchain_openai import OpenAIEmbeddings

        self.name = model_name
        self.client = OpenAIEmbeddings(model=model_name)
        self.dim = 1536 if "small" in model_name else 3072

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed_query(text)


@lru_cache(maxsize=2)
def _cached(provider: str, model: str) -> Embedder:
    return OpenAIEmbedder(model) if provider == "openai" else LocalEmbedder(model)


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedding_provider == "openai":
        return _cached("openai", s.openai_embedding_model)
    return _cached("local", s.embedding_model)
