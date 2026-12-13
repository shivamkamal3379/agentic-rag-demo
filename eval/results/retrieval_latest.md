| Config | hit@1 | hit@3 | hit@5 | MRR@10 | section hit@5 | multi-hop doc recall@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense only | 0.750 | 0.875 | 0.900 | 0.823 | 0.750 | 0.667 | 23 | 26 |
| BM25 only | 0.675 | 0.825 | 0.875 | 0.771 | 0.850 | 0.750 | 5 | 9 |
| hybrid (RRF) | 0.825 | 0.900 | 0.975 | 0.873 | 0.875 | 0.792 | 31 | 37 |
| hybrid + rerank (bge-reranker-base, top 30, replaces order) | 0.750 | 0.900 | 0.925 | 0.827 | 0.875 | 0.792 | 12672 | 12884 |
| hybrid + rerank (default: MiniLM-L6, top 10, fused) | 0.825 | 0.925 | 0.950 | 0.877 | 0.850 | 0.792 | 702 | 793 |
| hybrid + rerank + query rewrite (default pipeline) | 0.575 | 0.925 | 0.975 | 0.745 | 0.875 | 0.708 | 1273 | 2183 |

n = 40 answerable questions (factual, multi-hop, ambiguous). Retrieval latency excludes the LLM rewrite call (rewrite p50 3587 ms, claude-haiku-5-5).
