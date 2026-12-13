FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/models
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# CPU-only torch (configured in pyproject) keeps the image ~1.5 GB instead of ~6 GB
RUN uv sync --frozen --no-dev --no-install-project
COPY core core
COPY ingest ingest
COPY retrieval retrieval
COPY agent agent
COPY api api
COPY eval eval
RUN uv sync --frozen --no-dev

ENV PATH="/opt/venv/bin:$PATH"
EXPOSE 8000
# Build the index on first start (idempotent: skipped when Qdrant already has points)
CMD ["sh", "-c", "python -m ingest.bootstrap && uvicorn api.main:app --host 0.0.0.0 --port 8000"]
