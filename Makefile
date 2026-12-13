PY ?= uv run python

.PHONY: install data ingest serve eval eval-retrieval eval-e2e test lint format ui up down

install:          ## install deps (uv)
	uv sync --group dev

data:             ## download the corpus (pinned commit of langchain-ai/docs)
	$(PY) -m ingest.download

ingest: data      ## clean, chunk, embed, index into Qdrant + BM25
	$(PY) -m ingest.pipeline

serve:            ## run the API on :8000
	uv run uvicorn api.main:app --host 0.0.0.0 --port 8000

eval: eval-retrieval eval-rerank eval-e2e

eval-rerank:      ## reranker sweep (no LLM, ~20 min on CPU)
	$(PY) -m eval.run_eval rerank-sweep

eval-retrieval:   ## retrieval ablations (rewrite row needs an LLM key)
	$(PY) -m eval.run_eval retrieval

eval-e2e:         ## full agent + LLM judge on the golden set
	$(PY) -m eval.run_eval e2e

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run black --check .

format:
	uv run ruff check --fix .
	uv run black .

ui:               ## optional Streamlit chat page (needs `make serve` running)
	uv run --extra ui streamlit run ui/app.py

up:               ## Qdrant + API in Docker (run `make data` first; ingest runs inside)
	docker compose up --build

down:
	docker compose down
