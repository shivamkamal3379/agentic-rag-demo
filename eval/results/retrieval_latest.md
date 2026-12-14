| Config | hit@1 | hit@3 | hit@5 | MRR@10 | section hit@5 | multi-hop doc recall@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense only | 0.750 | 0.875 | 0.900 | 0.823 | 0.750 | 0.667 | 34 | 44 |
| BM25 only | 0.675 | 0.825 | 0.875 | 0.771 | 0.850 | 0.750 | 6 | 10 |
| hybrid (RRF) | 0.825 | 0.900 | 0.975 | 0.873 | 0.875 | 0.792 | 46 | 58 |
| hybrid + rerank (bge-reranker-base, top 30, replaces order) | 0.750 | 0.900 | 0.925 | 0.827 | 0.875 | 0.792 | 14487 | 17344 |
| hybrid + rerank (default: MiniLM-L6, top 10, fused) | 0.825 | 0.925 | 0.950 | 0.877 | 0.850 | 0.792 | 832 | 934 |
| hybrid + rerank + query rewrite, rewrite replaces question | 0.650 | 0.950 | 0.975 | 0.798 | 0.850 | 0.750 | 872 | 2459 |
| hybrid + rerank + question + rewrite + sub-queries (default pipeline) | 0.750 | 0.950 | 0.950 | 0.854 | 0.850 | 0.792 | 1721 | 3579 |

n = 40 answerable questions (factual, multi-hop, ambiguous). Retrieval latency excludes the LLM rewrite call (rewrite p50 3507 ms, claude-haiku-5-5).
