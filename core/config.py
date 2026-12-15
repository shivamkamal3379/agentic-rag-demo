"""Central configuration. Everything is overridable through environment variables or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # --- LLM -----------------------------------------------------------------
    llm_provider: Literal["openai", "anthropic", "ollama", "custom"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    # Reasoning effort for the agent's calls on models that support it. Router/grader/generator
    # are short, well-specified tasks, so "low" keeps latency down. Empty = provider default.
    llm_effort: str = "low"
    judge_model: str | None = None  # defaults to llm_model
    ollama_base_url: str = "http://localhost:11434"
    # provider=custom: "package.module:factory", factory(settings, model) -> LLMClient.
    # Hook for in-house gateways / proxies without touching the core code.
    llm_custom_factory: str = ""

    # --- Embeddings / reranker ----------------------------------------------
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    openai_embedding_model: str = "text-embedding-3-small"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Vector store ---------------------------------------------------------
    # If qdrant_url is empty, an embedded on-disk Qdrant is used (no Docker needed).
    qdrant_url: str = ""
    qdrant_path: Path = ROOT / "data" / "qdrant"
    qdrant_collection: str = "langchain_docs"

    # --- Data -----------------------------------------------------------------
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = ROOT / "data" / "index"
    tickets_path: Path = ROOT / "data" / "tickets.jsonl"
    checkpoint_db: Path = ROOT / "data" / "checkpoints.sqlite"

    # --- Chunking -------------------------------------------------------------
    chunk_min_tokens: int = 400
    chunk_max_tokens: int = 800
    chunk_overlap_tokens: int = 60

    # --- Retrieval ------------------------------------------------------------
    retrieval_candidates: int = 30  # per retriever, before fusion
    rrf_k: int = 60
    rerank_top_n: int = 10  # how many fused candidates go to the cross-encoder
    # Fuse the cross-encoder order with the hybrid order (RRF) instead of replacing it.
    # On the golden set, replacing it lowered hit@1 for every reranker tried (eval/results).
    rerank_fusion: bool = True
    final_top_k: int = 5
    use_bm25: bool = True
    use_dense: bool = True
    use_rerank: bool = True
    use_query_rewrite: bool = True
    # Search with the user's own wording as well as the rewrite: on the golden set hit@1 was
    # 0.750 with it and 0.650 without it (rewrites drift from the docs' exact terms).
    rewrite_keep_original: bool = True
    min_relevant_docs: int = 1  # grade_documents threshold before a retry

    # --- Observability --------------------------------------------------------
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    log_level: str = "INFO"
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
