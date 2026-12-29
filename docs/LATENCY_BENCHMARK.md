# Production Latency Benchmark (`top_k=10`, Uncached) — CareTrace AI

Data: [phase4_latency_benchmark.csv](../reports/phase4_latency_benchmark.csv) · 30 random NFCorpus `dev` queries (`seed=42`), warmed up, `use_cache=False`, CPU (`torch 2.16.0+cpu`), target `P95 < 2,000 ms`.

| Config | Mean (ms) | P50 (ms) | P95 (ms) | `< 2s` P95? |
| --- | ---: | ---: | ---: | --- |
| `bm25_top10` | 8.7 | 7.8 | 15.6 | PASS |
| `dense_top10` | 28.1 | 26.1 | 40.2 | PASS |
| `hybrid_rrf_d100_top10` | 35.6 | 33.8 | 46.8 | PASS |
| `hybrid_rerank_pool10_cp_b16` | 452.1 | 443.9 | 575.0 | PASS |
| `hybrid_rerank_pool20_cp_b16` | 829.0 | 822.5 | 1,015.0 | PASS |
| `hybrid_rerank_pool20_cp_b32` | 867.0 | 843.0 | 1,091.8 | PASS |
| `hybrid_rerank_pool30_cp_b32` | 1,298.1 | 1,253.9 | 1,671.2 | PASS |
| `hybrid_rerank_pool50_cp_b32` | 2,160.7 | 2,137.6 | 2,565.9 | FAIL |

Phase 5 Mode A (`extractive`) end-to-end RAG latency on `rag_eval_v1_frozen.json` (62q, warm): mean `30.22 ms`, P50 `28.38 ms`, P95 `41.49 ms` (includes retrieval `23.99 ms`, context assembly, conflict detection, extraction, generation, and citation verification).
