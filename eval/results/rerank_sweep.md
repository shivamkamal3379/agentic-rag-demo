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
