# Final Independent Retrieval Evaluation — BEIR NFCorpus Held-Out Test Split

> **Research Prototype Notice:** Metrics below evaluate scientific-abstract document retrieval on the public BEIR NFCorpus benchmark (3,633 isolated PubMed/NutritionFacts abstracts). They are **not** medical diagnosis accuracy, clinical validation, or HIPAA compliance.

## 1. Frozen Configuration (Recorded Before Test Execution)

| Parameter | Frozen Value |
| --- | --- |
| Run ID | `run_20261229_143058_36f82e` |
| Executed (UTC) | `2026-12-29T14:30:53.227215+00:00` |
| Frozen Config SHA-256 | `9e60e7500a7e6deab9ad75af4ba17141d1813becb727183f8589452d918f0eb9` |
| Retrieval Strategy | Hybrid Reciprocal Rank Fusion (equal weight) |
| BM25 Tokenizer & Variant | `clinical_combined` / `okapi` (`k1=1.5`, `b=0.75`) |
| Dense Model | `sentence-transformers/all-MiniLM-L6-v2` (sliding window `256/192`, `7,358` vectors) |
| RRF Parameters | `rrf_k=30`, `bm25_depth=100`, `dense_depth=100`, `weights=(1.0, 1.0)` |
| Cross-Encoder Reranking | **Disabled** (approved after Phase 4 dev analysis) |
| Top-K Evaluated | `10` (`MRR = MRR@10`) |
| Test Split | `nfcorpus/test` (`323` queries, untouched prior to this run) |
| Test Queries SHA-256 | `7d38dff5d2eafd95c911e8070e699d1af4781ac96069e80e0274c46e5e2dd9aa` |
| Test Qrels SHA-256 | `fe63addc8639205ee0b6d495ca0a9ee34c02d9d392b30f1e039e58264b8ef827` |
| BM25 Index SHA-256 | `cd50b6cec341661ee2961513a4367bfc4573572d0b0cc2d0d292061e051a22a2` |
| FAISS Index SHA-256 | `843379c914b72c75407cfb782f2317c76f44c6bd49f08a1bff84fe747c0812d1` |

## 2. Held-Out Test Metrics (Single Shot, 323 Queries) vs Development (324 Queries)

| Metric | Dev (`324q`, `31cfa9`) | Held-Out Test (`323q`) | Abs Diff (Test − Dev) | Rel Change |
| --- | ---: | ---: | ---: | ---: |
| Precision@1 | 0.4691 | 0.4768 | +0.0076 | +1.63% |
| Precision@5 | 0.3241 | 0.3319 | +0.0078 | +2.41% |
| Precision@10 | 0.2617 | 0.2563 | -0.0054 | -2.06% |
| Recall@5 | 0.1046 | 0.1360 | +0.0314 | +30.00% |
| Recall@10 | 0.1485 | 0.1698 | +0.0213 | +14.35% |
| Hit Rate@5 | 0.6451 | 0.6625 | +0.0175 | +2.71% |
| Hit Rate@10 | 0.7191 | 0.7214 | +0.0022 | +0.31% |
| MRR@10 | 0.5507 | 0.5563 | +0.0056 | +1.01% |
| nDCG@5 | 0.3569 | 0.3860 | +0.0292 | +8.17% |
| nDCG@10 | 0.3328 | 0.3528 | +0.0200 | +6.00% |
| Grade-2 Micro Recall@10 | 0.3781 | 0.3333 | -0.0448 | -11.84% |
| Mean Latency (ms) | 35.09 | 31.74 | -3.36 | -9.56% |
| P50 Latency (ms) | 33.33 | 30.68 | -2.65 | -7.95% |
| P95 Latency (ms) | 53.44 | 42.28 | -11.16 | -20.88% |
| Throughput (queries/s) | 28.19 | 31.15 | +2.96 | +10.50% |

- **Top-5 failures (no relevant doc in top 5):** `109` / `323` (`33.7%`; dev: `115 / 324 = 35.5%`)
- **No relevant doc in top 10:** `90` / `323` (dev: `91 / 324`)
- **Relevant doc ranked 6–10:** `19` / `323` (dev: `24 / 324`)
- **Zero-hit queries:** `0` (dev: `0`)
- **Grade-2 hits@10:** `192` / `576` (`micro R@10 = 0.3333`, `macro R@10 = 0.4096` across `119` queries with grade-2 judgments)
- **Latency target (< 2000 ms P95):** `MET` (test P95 = `42.28 ms`, mean query encoding = `16.46 ms`, mean FAISS search = `6.04 ms`)
- **Note on Dev P95 reference:** In-run evaluator dev P95 was `53.44 ms` (`run_20261228_100705_31cfa9`); the separate Phase 4 steady-state online `top_k=10` latency benchmark recorded `46.8 ms`.

## 3. Split Characteristics Explaining Generalization

| Characteristic | Dev (`324q`) | Held-Out Test (`323q`) |
| --- | ---: | ---: |
| Avg relevant docs / query | 35.14 | 38.19 |
| Median relevant docs / query | 18.5 | 16.0 |
| Min / Max relevant docs | 1 / 919 | 1 / 475 |
| Total grade-2 pairs | 521 | 576 |
| Avg query length (words) | 3.39 | 3.29 |
| Oracle Recall@5 ceiling | 0.4351 | 0.4624 |
| Oracle Recall@10 ceiling | 0.6006 | 0.6146 |

## 4. Metric Cross-Validation (`ranx` Burges nDCG)

- Max absolute discrepancy across all 10 checked metrics: **`0.000000`**
- Gain convention: exponential Burges gain `(2^rel - 1) / log2(rank + 1)` matching BEIR / `trec_eval` / `ranx` `ndcg_burges@K`.

## 5. Runtime, Memory & Disk Footprint

- Hardware: `Windows 10`, `12` logical cores, `15.73 GB` RAM, Python `3.11.15`
- RSS before / after eval: `596.0 MB` / `608.6 MB` (peak RSS: `595.96 MB`)
- Combined isolated index disk size (BM25 pickle + FAISS dir): `41.18 MB`
- Wall runtime for 323 queries: `10.37 s` (`31.15` queries/s)

## 6. Governance Statement

- This test split was **never** read during Phases 1–9 hyperparameter selection, tokenizer design, RRF tuning, or model selection.
- Exactly one evaluation run was executed against the frozen configuration above.
- No parameter adjustments or alternative system evaluations were performed after observing these test scores.
