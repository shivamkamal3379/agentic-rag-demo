# agentic-rag-demo

A LangGraph agent that answers questions about the LangChain / LangGraph / Deep Agents docs
(309 pages, 1,615 chunks) with a production-style RAG pipeline: structure-aware chunking, hybrid
BM25 + dense retrieval fused with RRF, cross-encoder reranking, LLM query rewriting, relevance
grading with one corrective retry, a grounding check that turns unsupported answers into
"I don't know", and a ticket tool that **never runs without human confirmation**. It ships with
an eval harness (50-question golden set, retrieval ablations, LLM-as-judge) whose numbers below
come from real runs. This is the pattern most client RAG builds need: answers you can trace to a
source, an agent that refuses instead of guessing, side effects behind an approval step, and a
way to measure whether a change made things better.

<!-- RESULTS -->

## Architecture

### Agent (LangGraph `StateGraph`)

```mermaid
flowchart LR
    S([user message]) --> R{router<br/>1 LLM call:<br/>route + query rewrite}
    R -- smalltalk / clarify --> D[respond_direct]
    R -- tool --> T[tool_executor]
    T -- create_ticket --> I[[interrupt:<br/>human confirms]]
    I -- approved --> W[(write ticket<br/>idempotent)]
    I -- rejected --> X[cancelled]
    R -- docs --> RT[retrieve<br/>hybrid + rerank]
    RT --> G{grade_documents}
    G -- relevant --> GEN[generate<br/>inline citations]
    G -- weak, first time --> RW[rewrite_query] --> RT
    G -- still weak --> REF[refuse:<br/>I don't know]
    GEN --> H{hallucination_check}
    H -- grounded --> F([finalize])
    H -- unsupported, first time --> GEN
    H -- unsupported again --> REF
    D --> F
    W --> F
    X --> F
    REF --> F
```

- **Router** picks `docs` / `tool` / `smalltalk` / `clarify` *and* rewrites the query (standalone
  query + up to 2 sub-queries) in the same structured call, so rewriting adds no round trip.
  Small talk ends after that single call: no retrieval, no generation.
- **Tool results are reported deterministically.** "Ticket TCK-… was created" is built from the
  tool's return value, not written by the LLM, so the agent cannot claim an action that did not
  happen. A failed write says so.
- **Human in the loop:** `create_ticket` calls LangGraph `interrupt()`. The API returns
  `awaiting_confirmation` with the ticket draft; `POST /chat/confirm` resumes the graph. The
  router mints an idempotency key that lives in graph state, so a resumed or retried node never
  writes the ticket twice.
- **Memory:** `SqliteSaver` checkpointer keyed by `thread_id`; conversations and *pending
  confirmations* survive an API restart (covered by a test).

### Retrieval pipeline

```mermaid
flowchart LR
    Q[query + sub-queries] --> B[BM25<br/>top 30 per query]
    Q --> E[bge-small-en-v1.5<br/>Qdrant top 30 per query]
    B --> F[Reciprocal Rank Fusion<br/>k = 60]
    E --> F
    F --> C[bge-reranker-base<br/>cross-encoder, top 30 → 5<br/>score = max over queries]
    C --> O[chunks + section path + URL<br/>→ numbered citations]
```

Ingestion (`ingest/`): download the pinned docs commit → strip MDX (JS-only blocks, JSX,
imports) → dedupe pages and chunks by content hash → split on headings outside code fences,
keeping the heading path → pack sections into 400–800-token chunks (oversized sections split on
paragraphs with ~60 tokens of overlap) → embed `heading path + text` → Qdrant + BM25.

## Quickstart

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). No Docker or GPU required: Qdrant runs
embedded on disk unless `QDRANT_URL` is set.

```bash
uv sync --group dev                 # 1. install
cp .env.example .env                # 2. add OPENAI_API_KEY or ANTHROPIC_API_KEY (or point at Ollama)
make ingest                         # 3. download docs + build indexes (~5 min on a laptop CPU)
make serve                          # 4. API on http://localhost:8000
make eval                           # 5. reproduce the numbers below
```

Or with Docker: `docker compose up --build` (Qdrant server + API; the index builds on first start).

```bash
curl -N localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"demo","message":"How do I resume a graph after interrupt()?"}'   # SSE stream
curl localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t1","message":"Open a ticket: search results are stale","stream":false}'
curl localhost:8000/chat/confirm -H 'content-type: application/json' \
  -d '{"thread_id":"t1","approved":true}'
```

`make test` runs 35 tests (chunking, cleaning, RRF, routing, confirm flow, restart persistence,
API end to end with a scripted LLM) in about 3 s with no network or model downloads.
`make ui` starts an optional Streamlit page with citations and Confirm / Cancel buttons.

## API

| Endpoint | Purpose |
|---|---|
| `POST /chat` `{thread_id, message, stream=true}` | SSE events: `step` (node finished), `token` (answer tokens), `result` (final answer, citations, usage). `stream=false` returns JSON. |
| `POST /chat/confirm` `{thread_id, approved}` | Resume a thread paused for confirmation. `409` if nothing is pending. |
| `GET /threads/{id}` | Conversation history + any pending action. |
| `GET /health` | Index size, vector count, configured LLM. |

Every response carries `latency_ms` and `usage` (LLM calls, tokens, cost estimate); the same
fields go to structured logs (`LOG_JSON=true` for JSON). LangSmith tracing turns on with
`LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`.

<!-- EXAMPLES -->

<!-- DESIGN -->

## Repo layout

```
core/       settings, provider-agnostic LLM client, usage/cost tracking, logging
ingest/     download (pinned commit), MDX cleaning, structure-aware chunking, embeddings, indexing
retrieval/  BM25, Qdrant, RRF fusion, cross-encoder rerank, query rewrite, pipeline with switches
agent/      LangGraph state, nodes, graph wiring, tools, prompts
api/        FastAPI app, SSE streaming, schemas
eval/       golden.jsonl, metrics, LLM judge, harness, results/ (raw JSON per question)
ui/         optional Streamlit page
tests/      unit + end-to-end tests with a scripted LLM
```

## Corpus and license

The corpus is the OSS docs from [langchain-ai/docs](https://github.com/langchain-ai/docs) (MIT),
pinned to commit `efc95a2`, downloaded by `make data`; none of it is committed here. The golden
set questions were written against that commit.
