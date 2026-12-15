# agentic-rag-demo

A LangGraph agent that answers questions about the LangChain / LangGraph / Deep Agents docs
(296 indexed pages, 1,619 chunks) with a production-style RAG pipeline: structure-aware chunking, hybrid
BM25 + dense retrieval fused with RRF, cross-encoder reranking, LLM query rewriting, relevance
grading with one corrective retry, a grounding check that turns unsupported answers into
"I don't know", and a ticket tool that **never runs without human confirmation**. It ships with
an eval harness (50-question golden set, retrieval ablations, LLM-as-judge) whose numbers below
come from real runs. This is the pattern most client RAG builds need: answers you can trace to a
source, an agent that refuses instead of guessing, side effects behind an approval step, and a
way to measure whether a change made things better.

## Results

50-question golden set over the pinned docs: 22 factual, 12 multi-hop, 10 unanswerable,
6 ambiguous. Raw per-question output is in [`eval/results/`](eval/results).

### End to end (full agent)

Agent: `claude-haiku-5-5` at low effort. Judge: `claude-sonnet-5-5`, a stronger model at medium
effort, so the agent does not grade itself.

| Metric | Value |
|---|---|
| Questions run / agent errors / judge errors | 50 / 0 / 0 |
| Faithfulness (judged answers, n=40) | 0.963 |
| Answer relevance, answered questions | 0.900 |
| Answer relevance, all factual + multi-hop (refusal = 0) | 0.912 |
|   factual / multi-hop | 0.955 / 0.833 |
| Citation hit rate (cites an expected page) | 97.1% |
| Refusal accuracy on unanswerable (n=10) | 90.0% |
| False refusals on answerable (n=34) | 0.0% |
| Ambiguous questions answered with a clarifying question (n=6) | 0.0% |
| Latency p50 / p95 (end to end, excl. local client overhead) | 12.8 s / 19.4 s |
| Avg LLM calls / tokens in / tokens out per query | 4.1 / 17209 / 1290 |
| Wall-clock latency p50 / p95 (incl. local client overhead) | 21.0 s / 33.7 s |
| Avg cost per query (claude-haiku-5-5) | $0.00356 |

How to read this:

- **One refusal miss.** Refusals are counted only when the agent gives its exact "I don't know"
  reply. On one question (Semantic Kernel plugins) it said the sources don't cover the topic, then
  added what they say about tools in general. It still counts as a miss.
- **Expect these scores to move by a few points between runs.** An earlier full run scored
  faithfulness 0.962, relevance 0.910, multi-hop relevance 0.917 (0.833 here) and one false refusal.
  I discarded it because the laptop went to sleep mid-run, which distorted its latency.
- **It never asks for clarification on ambiguous questions (0 of 6).** It picks or covers one or
  more readings instead. This is the clearest behaviour to fix next.
- **Latency is not interactive yet.** A docs answer makes four or more sequential LLM calls. Calls
  went through a local client wrapper (`LLM_PROVIDER=custom`), not a direct API connection: the
  first latency row subtracts that client's measured overhead, the second includes it. Questions
  ran four at a time in the Docker image on a 6-core laptop CPU.
- **Cost** is the list-price cost reported per call and includes roughly 900 tokens per call added
  by that client. Judge calls are not included.

### Retrieval ablations

40 answerable questions. A hit means a chunk from an expected page is in the top k.

| Config | hit@1 | hit@3 | hit@5 | MRR@10 | section hit@5 | multi-hop doc recall@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense only | 0.750 | 0.875 | 0.900 | 0.823 | 0.750 | 0.667 | 34 | 44 |
| BM25 only | 0.675 | 0.825 | 0.875 | 0.771 | 0.850 | 0.750 | 6 | 10 |
| hybrid (RRF) | 0.825 | 0.900 | 0.975 | 0.873 | 0.875 | 0.792 | 46 | 58 |
| hybrid + rerank (bge-reranker-base, top 30, replaces order) | 0.750 | 0.900 | 0.925 | 0.827 | 0.875 | 0.792 | 14487 | 17344 |
| hybrid + rerank (default: MiniLM-L6, top 10, fused) | 0.825 | 0.925 | 0.950 | 0.877 | 0.850 | 0.792 | 832 | 934 |
| hybrid + rerank + query rewrite, rewrite replaces question | 0.650 | 0.950 | 0.975 | 0.798 | 0.850 | 0.750 | 872 | 2459 |
| hybrid + rerank + question + rewrite + sub-queries (default pipeline) | 0.750 | 0.950 | 0.950 | 0.854 | 0.850 | 0.792 | 1721 | 3579 |

- **Hybrid is the clearest win:** hit@5 goes from 0.900 (dense) and 0.875 (BM25) to 0.975, which is
  3 and 4 more questions out of 40.
- **Reranking did not measurably help.** The usual setup, `bge-reranker-base` reordering the top
  30, made ranking *worse* and took about 14 s per query on CPU. Fusing a small cross-encoder's
  order with the hybrid order ties plain hybrid.
- **Query rewriting costs precision on this set.** Replacing the question with its rewrite dropped
  hit@1 to 0.650; searching with both recovers it to 0.750, still below plain hybrid. These
  questions are all self-contained, so the case rewriting exists for, follow-ups such as "how do I
  persist *that*?", is not measured here.
- One question is 0.025, so gaps of one or two questions are noise. The rewrite rows also move
  between runs: the same "replaces question" setup scored MRR 0.745 in an earlier run.
- Latency excludes the rewrite LLM call (p50 3.5 s).

<details><summary>Reranker sweep: 3 models × candidate count × fusion mode</summary>

| Reranker setup | hit@1 | hit@5 | MRR@10 | rerank p50 ms (CPU) |
|---|---|---|---|---|
| hybrid, no rerank | 0.825 | 0.975 | 0.873 | 0 |
| ms-marco-MiniLM-L-6-v2, top 10, replaces order | 0.750 | 0.950 | 0.832 | 916 |
| ms-marco-MiniLM-L-6-v2, top 10, fused with hybrid (RRF) | 0.825 | 0.950 | 0.877 | 916 |
| ms-marco-MiniLM-L-6-v2, top 20, replaces order | 0.750 | 0.900 | 0.825 | 1744 |
| ms-marco-MiniLM-L-6-v2, top 20, fused with hybrid (RRF) | 0.825 | 0.950 | 0.875 | 1744 |
| ms-marco-MiniLM-L-6-v2, top 30, replaces order | 0.750 | 0.925 | 0.826 | 2323 |
| ms-marco-MiniLM-L-6-v2, top 30, fused with hybrid (RRF) | 0.825 | 0.950 | 0.871 | 2323 |
| ms-marco-MiniLM-L-12-v2, top 10, replaces order | 0.775 | 0.950 | 0.841 | 1539 |
| ms-marco-MiniLM-L-12-v2, top 10, fused with hybrid (RRF) | 0.800 | 0.950 | 0.864 | 1539 |
| ms-marco-MiniLM-L-12-v2, top 20, replaces order | 0.775 | 0.900 | 0.829 | 3113 |
| ms-marco-MiniLM-L-12-v2, top 20, fused with hybrid (RRF) | 0.800 | 0.950 | 0.863 | 3113 |
| bge-reranker-base, top 10, replaces order | 0.800 | 0.950 | 0.863 | 4574 |
| bge-reranker-base, top 10, fused with hybrid (RRF) | 0.825 | 0.950 | 0.883 | 4574 |
| bge-reranker-base, top 20, replaces order | 0.775 | 0.925 | 0.842 | 9093 |
| bge-reranker-base, top 20, fused with hybrid (RRF) | 0.825 | 0.950 | 0.882 | 9093 |
| bge-reranker-base, top 30, replaces order | 0.750 | 0.925 | 0.827 | 14273 |
| bge-reranker-base, top 30, fused with hybrid (RRF) | 0.825 | 0.950 | 0.882 | 14273 |

n = 40 answerable questions; candidates = top 30 from hybrid (RRF).

</details>

**Limits.** Defaults were chosen on this same set, with no held-out split. The golden set was
checked by script (every expected section exists; terms in unanswerable questions were searched for
in the corpus) but has not had a line-by-line human review.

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
    Q[question + rewrite<br/>+ up to 2 sub-queries] --> B[BM25<br/>top 30 per query]
    Q --> E[bge-small-en-v1.5<br/>Qdrant top 30 per query]
    B --> F[Reciprocal Rank Fusion<br/>k = 60]
    E --> F
    F --> C[MiniLM-L6 cross-encoder on top 10<br/>fused with hybrid order via RRF]
    C --> O[chunks + section path + URL<br/>→ numbered citations]
```

Ingestion (`ingest/`): download the pinned docs commit → strip MDX (JS-only blocks, JSX,
imports) → dedupe pages and chunks by content hash → split on headings outside code fences,
keeping the heading path → pack sections into 400–800-token chunks (oversized sections split on
paragraphs with ~60 tokens of overlap) → embed `heading path + text` → Qdrant + BM25.

## Quickstart

Needs Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). No Docker or GPU required: Qdrant runs
embedded on disk unless `QDRANT_URL` is set. No `make` (Windows)? Run the commands behind each
target in the [Makefile](Makefile) directly.

```bash
uv sync --group dev                 # 1. install
cp .env.example .env                # 2. add OPENAI_API_KEY or ANTHROPIC_API_KEY (or point at Ollama)
make ingest                         # 3. download docs + build indexes (~5 min on a laptop CPU)
make serve                          # 4. API on http://localhost:8000
make eval                           # 5. run the evals (your numbers will vary with the LLM)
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

`make test` runs 38 tests (chunking, cleaning, RRF, routing, confirm flow, restart persistence,
API end to end) in a few seconds with a scripted LLM and no model downloads.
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

## Example conversations

Real responses from the running API, unedited (ticket description shortened). Times are wall-clock,
including the local client overhead described above.

**1. Answer with citations** (4 LLM calls, 16.1 s, $0.0033)

> **User:** Can I put a per-node timeout on a regular synchronous node function in LangGraph?
>
> **Agent:** No. Node timeouts apply only to async nodes. Setting `timeout` on a sync node fails at compile time, because sync Python execution cannot be safely canceled in-process [1]. To wrap blocking I/O, use `asyncio.to_thread` inside an async node [3].
>
> [1] [Configure nodes > Set node timeouts](https://docs.langchain.com/oss/python/langgraph/graph-api-nodes)<br/>
> [3] [Fault tolerance > Timeouts](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

**2. Refusal** (4 LLM calls, 17.7 s, $0.0018). The docs never mention Kafka topics, so retrieval is retried once and the agent
declines.

> **User:** Which config option sets the Kafka topic that LangGraph publishes stream events to?
>
> **Agent:** I don't know based on the documentation I have.

**3. Human-in-the-loop ticket**

> **User:** Please open a high priority ticket: the docs search returns stale results after re-ingestion
>
> **API:** `"status": "awaiting_confirmation"`
> ```json
> {"tool": "create_ticket",
>  "args": {"title": "Docs search returns stale results after re-ingestion",
>           "description": "The docs search returns stale results after re-ingestion. …", "priority": "high"}}
> ```
> **User:** `POST /chat/confirm {"approved": true}`
>
> **Agent:** Ticket **TCK-5704D757** was created: "Docs search returns stale results after re-ingestion" (priority: high).

Nothing is written before the confirmation, and the last message is built from the tool's return value
(0 LLM calls).

## Design decisions and trade-offs

**Chunking: split on headings, then pack to 400–800 tokens.** Headings are the cheapest strong
signal of a topic change, and fixed-size windows cut through code examples. Small neighbouring
sections are packed together, and a new chunk starts at the next H2 once a chunk passes 400 tokens.
Each chunk keeps its heading path, which is embedded with the text and shown in citations. Median
chunk: 509 tokens. Short pages and page endings still produce chunks under 400.

*Known cost:* `bge-small-en-v1.5` reads 512 word-pieces, and two thirds of chunks are longer, so the
dense vectors see about 73% of the text. The cross-encoder truncates at 512 too. BM25 indexes
everything, which partly covers the gap. Smaller chunks or a longer-context embedder is the first
retrieval experiment to run next.

**Why hybrid.** The docs are full of exact identifiers (`add_conditional_edges`,
`durability="exit"`) that suit keyword search, while paraphrased questions need embeddings. RRF
fuses by rank, so the two score scales never need calibrating.

**Why a reranker at all?** On this corpus the evidence doesn't justify one: the default adds about
0.8 s and ties plain hybrid. It stays on so the stage is wired in and measurable, because rerankers
tend to earn their cost on larger, noisier corpora. For this corpus in production I would set
`USE_RERANK=false`.

**Rewriting inside the router call.** The router already reads the conversation, so it also emits
the standalone query and sub-queries. That saves one LLM round trip per question.

**Refuse rather than guess.** The grader drops irrelevant passages, with one corrective retry, and
the agent skips generation if nothing is left. The grounding check allows one regeneration, then
falls back to "I don't know". The price is two extra LLM calls per answer and an occasional
false refusal (none in the reported run, one in the earlier one).

**Where cost and latency go.** The LLM calls dominate, not retrieval. The first things to try are
skipping the grader when retrieval scores are high, running the grounding check after streaming the
answer, and prompt caching.

### Next steps for production

- **Caching:** embeddings and answers for repeated questions, keyed by docs version; provider prompt
  caching for system prompts.
- **Eval in CI:** gate PRs on hit@5 and MRR for the LLM-free rows; run the judged eval nightly.
- **Guardrails:** treat retrieved text as untrusted input (prompt injection), redact PII in logs, add
  auth and rate limits to the API.
- **Multi-tenant indexes:** a `tenant_id` filter in Qdrant, or a collection per tenant for hard
  isolation, with BM25, threads and tickets scoped the same way.
- **Scale:** Postgres checkpointer, async graph, re-ingestion keyed on the docs commit.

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
