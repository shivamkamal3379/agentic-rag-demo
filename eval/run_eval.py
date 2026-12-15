"""Evaluation harness.

    python -m eval.run_eval retrieval            # ablation table (rewrite row needs an LLM key)
    python -m eval.run_eval rerank-sweep         # reranker model x candidates x fusion (no LLM)
    python -m eval.run_eval e2e [--limit N]      # full agent + LLM judge

Writes JSON (per-question rows + summary) and a Markdown table to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from langchain_core.messages import HumanMessage

from core.config import get_settings
from core.log import get_logger
from core.types import ScoredChunk
from eval import metrics as M

log = get_logger("eval")
HERE = Path(__file__).parent
RESULTS = HERE / "results"
GOLDEN = HERE / "golden.jsonl"
RETRIEVAL_K = 10
BGE_RERANKER = "BAAI/bge-reranker-base"
SWEEP_MODELS = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": [10, 20, 30],
    "cross-encoder/ms-marco-MiniLM-L-12-v2": [10, 20],
    BGE_RERANKER: [10, 20, 30],
}


def load_golden(path: Path = GOLDEN) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def _save(name: str, payload: dict, table_md: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    (RESULTS / f"{name}.md").write_text(table_md, encoding="utf-8")
    log.info("eval.saved", file=str(RESULTS / f"{name}.json"))


# --------------------------------------------------------------------------- retrieval
def retrieval_ablation(with_rewrite: bool = True) -> dict:
    from agent.nodes import AgentNodes
    from retrieval.pipeline import HybridRetriever, build_retriever
    from retrieval.rerank import get_reranker

    s = get_settings().model_copy(update={"use_rerank": True})
    retriever = build_retriever(s)
    base = retriever.config.with_(top_k=RETRIEVAL_K)
    # the textbook setup: a larger cross-encoder replaces the hybrid order on the top 30
    bge = HybridRetriever(retriever.bm25, retriever.dense, get_reranker(BGE_RERANKER), base)
    configs = {
        "dense only": base.with_(use_bm25=False, use_rerank=False),
        "BM25 only": base.with_(use_dense=False, use_rerank=False),
        "hybrid (RRF)": base.with_(use_rerank=False),
        "hybrid + rerank (bge-reranker-base, top 30, replaces order)": base.with_(
            rerank_top_n=30, rerank_fusion=False
        ),
        "hybrid + rerank (default: MiniLM-L6, top 10, fused)": base,
    }
    searcher = {name: retriever for name in configs}
    searcher["hybrid + rerank (bge-reranker-base, top 30, replaces order)"] = bge
    rows = [r for r in load_golden() if r["expected_doc_ids"]]
    queries: dict[str, list[list[str]]] = {
        name: [[r["question"]] for r in rows] for name in configs
    }

    rewrite_meta = {}
    if with_rewrite:
        from core.llm import get_llm

        llm = get_llm(s)
        nodes = AgentNodes(
            llm,
            retriever,
            s.model_copy(update={"use_query_rewrite": True, "rewrite_keep_original": False}),
        )
        planned, lat = [], []
        for r in rows:
            t0 = time.perf_counter()
            out = nodes.router({"messages": [HumanMessage(r["question"])]})
            lat.append((time.perf_counter() - t0) * 1000)
            planned.append(out["queries"] or [r["question"]])  # non-docs route -> raw question
        name = "hybrid + rerank + query rewrite, rewrite replaces question"
        configs[name], queries[name], searcher[name] = base, planned, retriever
        name = "hybrid + rerank + question + rewrite + sub-queries (default pipeline)"
        with_original = [
            list(dict.fromkeys([r["question"], *qs])) for r, qs in zip(rows, planned, strict=True)
        ]
        configs[name], queries[name], searcher[name] = base, with_original, retriever
        rewrite_meta = {"llm": s.llm_model, "rewrite_latency_ms_p50": M.percentile(lat, 50)}

    summary, per_q = {}, {}
    for name, cfg in configs.items():
        hits1, hits3, hits5, rrs, sec5, full5, lat = [], [], [], [], [], [], []
        per_q[name] = []
        for r, qs in zip(rows, queries[name], strict=True):
            t0 = time.perf_counter()
            res = searcher[name].search(qs, cfg)
            lat.append((time.perf_counter() - t0) * 1000)
            chunks = [c.chunk for c in res.chunks]
            rank = M.first_relevant_rank(chunks, r["expected_doc_ids"])
            hits1.append(M.hit_at_k(rank, 1))
            hits3.append(M.hit_at_k(rank, 3))
            hits5.append(M.hit_at_k(rank, 5))
            rrs.append(M.reciprocal_rank(rank))
            sec5.append(M.section_hit_at_k(chunks, M.section_targets(r), 5))
            if r["type"] == "multi_hop":
                full5.append(M.full_recall_at_k(chunks, r["expected_doc_ids"], 5))
            per_q[name].append(
                {"id": r["id"], "queries": qs, "rank": rank, "top5": [c.id for c in chunks[:5]]}
            )
        summary[name] = {
            "hit@1": mean(hits1),
            "hit@3": mean(hits3),
            "hit@5": mean(hits5),
            "MRR@10": mean(rrs),
            "section_hit@5": mean(sec5),
            "multi_hop_doc_recall@5": mean(full5) if full5 else None,
            "latency_ms_p50": M.percentile(lat, 50),
            "latency_ms_p95": M.percentile(lat, 95),
        }
        log.info(
            "eval.retrieval",
            config=name,
            **{k: round(v, 3) for k, v in summary[name].items() if v is not None},
        )

    header = "| Config | hit@1 | hit@3 | hit@5 | MRR@10 | section hit@5 | multi-hop doc recall@5 | p50 ms | p95 ms |\n"
    header += "|---|---|---|---|---|---|---|---|---|\n"
    lines = [
        f"| {n} | {v['hit@1']:.3f} | {v['hit@3']:.3f} | {v['hit@5']:.3f} | {v['MRR@10']:.3f} | "
        f"{v['section_hit@5']:.3f} | {v['multi_hop_doc_recall@5']:.3f} | {v['latency_ms_p50']:.0f} | "
        f"{v['latency_ms_p95']:.0f} |"
        for n, v in summary.items()
    ]
    note = (
        f"\nn = {len(rows)} answerable questions (factual, multi-hop, ambiguous). Retrieval latency "
        "excludes the LLM rewrite call"
        + (
            f" (rewrite p50 {rewrite_meta['rewrite_latency_ms_p50']:.0f} ms, {rewrite_meta['llm']})."
            if rewrite_meta
            else "."
        )
        + "\n"
    )
    payload = {
        "kind": "retrieval",
        "timestamp": _stamp(),
        "n": len(rows),
        "settings": {
            "embedding_model": s.embedding_model,
            "reranker_model": s.reranker_model,
            "candidates": base.candidates,
            "rerank_top_n": base.rerank_top_n,
            "rerank_fusion": base.rerank_fusion,
            "rrf_k": base.rrf_k,
            **rewrite_meta,
        },
        "summary": summary,
        "per_question": per_q,
    }
    _save("retrieval_latest", payload, header + "\n".join(lines) + "\n" + note)
    return payload


# --------------------------------------------------------------------------- rerank sweep
def rerank_sweep() -> dict:
    """Which reranker / candidate count / fusion mode helps? Each rerank is computed once and
    scored both ways: cross-encoder order alone, and fused with the hybrid order via RRF."""
    from retrieval.fusion import reciprocal_rank_fusion
    from retrieval.pipeline import build_retriever
    from retrieval.rerank import get_reranker

    s = get_settings().model_copy(update={"use_rerank": False})
    retriever = build_retriever(s)
    rows = [r for r in load_golden() if r["expected_doc_ids"]]
    cand_cfg = retriever.config.with_(top_k=30, use_rerank=False)
    cands = {r["id"]: retriever.search([r["question"]], cand_cfg).chunks for r in rows}

    results: dict[str, dict] = {}

    def record(name: str, ranked: dict[str, list], lat: list[float]) -> None:
        ranks = [
            M.first_relevant_rank(
                [c.chunk for c in ranked[r["id"]][:RETRIEVAL_K]], r["expected_doc_ids"]
            )
            for r in rows
        ]
        results[name] = {
            "hit@1": mean(M.hit_at_k(x, 1) for x in ranks),
            "hit@5": mean(M.hit_at_k(x, 5) for x in ranks),
            "MRR@10": mean(M.reciprocal_rank(x) for x in ranks),
            "rerank_ms_p50": M.percentile(lat, 50) if lat else 0.0,
        }
        log.info("eval.sweep", config=name, **{k: round(v, 3) for k, v in results[name].items()})

    record("hybrid, no rerank", cands, [])
    for model, sizes in SWEEP_MODELS.items():
        ce = get_reranker(model)
        short = model.split("/")[-1]
        for n in sizes:
            alone, fused, lat = {}, {}, []
            for r in rows:
                c = cands[r["id"]]
                t0 = time.perf_counter()
                rr = ce.rerank([r["question"]], c[:n], n)
                lat.append((time.perf_counter() - t0) * 1000)
                alone[r["id"]] = rr + c[n:]
                fused[r["id"]] = reciprocal_rank_fusion([rr, c[:n]], k=60) + c[n:]
            record(f"{short}, top {n}, replaces order", alone, lat)
            record(f"{short}, top {n}, fused with hybrid (RRF)", fused, lat)

    table = (
        "| Reranker setup | hit@1 | hit@5 | MRR@10 | rerank p50 ms (CPU) |\n|---|---|---|---|---|\n"
    )
    table += "\n".join(
        f"| {n} | {v['hit@1']:.3f} | {v['hit@5']:.3f} | {v['MRR@10']:.3f} | {v['rerank_ms_p50']:.0f} |"
        for n, v in results.items()
    )
    table += f"\n\nn = {len(rows)} answerable questions; candidates = top 30 from hybrid (RRF).\n"
    payload = {"kind": "rerank_sweep", "timestamp": _stamp(), "n": len(rows), "summary": results}
    _save("rerank_sweep", payload, table)
    return payload


# --------------------------------------------------------------------------- end to end
def is_refusal(answer: str) -> bool:
    return answer.strip().lower().startswith("i don't know")


def e2e(limit: int | None = None, workers: int = 1) -> dict:
    from langgraph.checkpoint.memory import InMemorySaver

    from agent.graph import build_graph
    from agent.nodes import format_sources
    from core.llm import get_llm
    from core.usage import UsageTracker
    from eval.judge import judge
    from retrieval.pipeline import build_retriever

    s = get_settings()
    retriever = build_retriever(s)
    llm = get_llm(s)
    judge_llm = get_llm(s, model=s.judge_model) if s.judge_model else llm
    graph = build_graph(llm, retriever, InMemorySaver(), s)
    rows = load_golden()[:limit] if limit else load_golden()

    def run_one(r: dict) -> dict:
        tracker = UsageTracker()
        cfg = {
            "configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"},
            "callbacks": [tracker],
        }
        t0 = time.perf_counter()
        try:
            graph.invoke({"messages": [HumanMessage(r["question"])]}, cfg)
        except Exception as e:  # report, don't hide: counted in the summary as agent_errors
            log.warning("eval.agent_failed", id=r["id"], error=str(e)[:300])
            return {"id": r["id"], "error": str(e)[:300]}
        latency = (time.perf_counter() - t0) * 1000
        st = graph.get_state(cfg).values
        answer, route = st.get("answer", ""), st.get("route")
        docs = st.get("documents", [])
        cited_docs = {
            ScoredChunk.model_validate(docs[c["n"] - 1]).chunk.doc_id
            for c in st.get("citations", [])
        }
        rec = {
            "id": r["id"],
            "type": r["type"],
            "question": r["question"],
            "route": route,
            "answer": answer,
            "refused": is_refusal(answer),
            "citations": st.get("citations", []),
            "citation_hit": bool(cited_docs & set(r["expected_doc_ids"])),
            "latency_ms": latency,
            **tracker.summary(llm.model_name),
        }
        rec["latency_ms_excl_client"] = latency - rec["client_overhead_ms"]
        if r["type"] != "unanswerable" and route == "docs" and not rec["refused"]:
            try:
                v = judge(
                    judge_llm, r["question"], r["reference_answer"], format_sources(docs), answer
                )
                rec.update(
                    faithfulness=v.faithfulness, relevance=v.relevance, judge_rationale=v.rationale
                )
            except Exception as e:  # one judge failure must not sink the whole run
                rec["judge_error"] = str(e)[:300]
                log.warning("eval.judge_failed", id=r["id"], error=rec["judge_error"])
        log.info("eval.e2e", id=r["id"], route=route, refused=rec["refused"], ms=round(latency))
        return rec

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_one, rows))
    out = [x for x in results if "error" not in x]
    errors = [x for x in results if "error" in x]

    answerable = [x for x in out if x["type"] in ("factual", "multi_hop")]
    unanswerable = [x for x in out if x["type"] == "unanswerable"]
    ambiguous = [x for x in out if x["type"] == "ambiguous"]
    judged = [x for x in out if "faithfulness" in x]
    by_type = lambda t: [x for x in judged if x["type"] == t]  # noqa: E731

    def avg(xs, key):
        return mean(x[key] for x in xs) if xs else None

    summary = {
        "n": len(out),
        "agent_errors": len(errors),
        "judge_errors": sum("judge_error" in x for x in out),
        "faithfulness": avg(judged, "faithfulness"),
        "relevance_answered": avg(judged, "relevance"),
        # relevance where a refusal on an answerable question counts as 0
        "relevance_all_answerable": (
            mean([x.get("relevance", 0.0) for x in answerable if "judge_error" not in x])
            if answerable
            else None
        ),
        "relevance_factual": avg(by_type("factual"), "relevance"),
        "relevance_multi_hop": avg(by_type("multi_hop"), "relevance"),
        "citation_hit_rate": (
            mean(x["citation_hit"] for x in answerable if not x["refused"])
            if [x for x in answerable if not x["refused"]]
            else None
        ),
        "refusal_accuracy_unanswerable": (
            mean(x["refused"] for x in unanswerable) if unanswerable else None
        ),
        "false_refusal_rate_answerable": (
            mean(x["refused"] for x in answerable) if answerable else None
        ),
        "ambiguous_clarified": (
            mean(x["route"] == "clarify" for x in ambiguous) if ambiguous else None
        ),
        "latency_ms_p50": M.percentile([x["latency_ms_excl_client"] for x in out], 50),
        "latency_ms_p95": M.percentile([x["latency_ms_excl_client"] for x in out], 95),
        "wall_latency_ms_p50": M.percentile([x["latency_ms"] for x in out], 50),
        "wall_latency_ms_p95": M.percentile([x["latency_ms"] for x in out], 95),
        "latency_ms_p50_by_route": {
            r: M.percentile([x["latency_ms_excl_client"] for x in out if x["route"] == r], 50)
            for r in sorted({x["route"] for x in out if x["route"]})
        },
        "avg_llm_calls": mean(x["llm_calls"] for x in out),
        "avg_input_tokens": mean(x["input_tokens"] for x in out),
        "avg_output_tokens": mean(x["output_tokens"] for x in out),
        "avg_cost_usd": mean(x["cost_usd"] for x in out),
        "total_cost_usd": sum(x["cost_usd"] for x in out),
    }

    def f(v, pct=False):
        if v is None:
            return "n/a"
        return f"{v:.1%}" if pct else f"{v:.3f}"

    table = (
        "| Metric | Value |\n|---|---|\n"
        f"| Questions run / agent errors / judge errors | {len(out) + len(errors)} / {len(errors)} / {summary['judge_errors']} |\n"
        f"| Faithfulness (judged answers, n={len(judged)}) | {f(summary['faithfulness'])} |\n"
        f"| Answer relevance, answered questions | {f(summary['relevance_answered'])} |\n"
        f"| Answer relevance, all factual + multi-hop (refusal = 0) | {f(summary['relevance_all_answerable'])} |\n"
        f"|   factual / multi-hop | {f(summary['relevance_factual'])} / {f(summary['relevance_multi_hop'])} |\n"
        f"| Citation hit rate (cites an expected page) | {f(summary['citation_hit_rate'], True)} |\n"
        f"| Refusal accuracy on unanswerable (n={len(unanswerable)}) | {f(summary['refusal_accuracy_unanswerable'], True)} |\n"
        f"| False refusals on answerable (n={len(answerable)}) | {f(summary['false_refusal_rate_answerable'], True)} |\n"
        f"| Ambiguous questions answered with a clarifying question (n={len(ambiguous)}) | {f(summary['ambiguous_clarified'], True)} |\n"
        f"| Latency p50 / p95 (end to end, excl. local client overhead) | {summary['latency_ms_p50'] / 1000:.1f} s / {summary['latency_ms_p95'] / 1000:.1f} s |\n"
        f"| Avg LLM calls / tokens in / tokens out per query | {summary['avg_llm_calls']:.1f} / {summary['avg_input_tokens']:.0f} / {summary['avg_output_tokens']:.0f} |\n"
        f"| Wall-clock latency p50 / p95 (incl. local client overhead) | {summary['wall_latency_ms_p50'] / 1000:.1f} s / {summary['wall_latency_ms_p95'] / 1000:.1f} s |\n"
        f"| Avg cost per query ({llm.model_name}) | ${summary['avg_cost_usd']:.5f} |\n"
    )
    payload = {
        "kind": "e2e",
        "timestamp": _stamp(),
        "settings": {
            "llm_provider": s.llm_provider,
            "llm_model": s.llm_model,
            "judge_model": judge_llm.model_name,
            "embedding_model": s.embedding_model,
            "reranker_model": s.reranker_model,
            "final_top_k": s.final_top_k,
            "concurrent_questions": workers,
        },
        "summary": summary,
        "per_question": out,
        "errors": errors,
    }
    _save("e2e_latest", payload, table)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--no-rewrite", action="store_true", help="skip the LLM query-rewrite row")
    sub.add_parser("rerank-sweep")
    e = sub.add_parser("e2e")
    e.add_argument("--limit", type=int)
    e.add_argument("--workers", type=int, default=1, help="questions run concurrently")
    args = ap.parse_args()
    if args.cmd == "retrieval":
        res = retrieval_ablation(with_rewrite=not args.no_rewrite)
    elif args.cmd == "rerank-sweep":
        res = rerank_sweep()
    else:
        res = e2e(args.limit, args.workers)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
