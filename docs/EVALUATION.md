# Evaluation Methodology — CareTrace AI

Implementation: [metrics.py](../backend/app/evaluation/metrics.py) and [runner.py](../backend/app/evaluation/runner.py).

## 1. Document Deduplication Rule
Before calculating any metric for a query, `retrieved_doc_ids` is deduplicated while preserving first-seen rank order. Duplicate chunks from the same document cannot artificially inflate Precision@K, Recall@K, or nDCG@K.

## 2. Implemented Retrieval Metrics

Let $R$ be the set of relevant document IDs with judgment `grade > 0`, and let $D_K$ be the top-$K$ unique retrieved document IDs.

- **Precision@K** ($K \in \{1,3,5,10\}$): $|D_K \cap R| / K$. Returns `0.0` if $K \le 0$ or $R = \emptyset$.
- **Recall@K** ($K \in \{1,3,5,10\}$): $|D_K \cap R| / |R|$. Returns `0.0` if $R = \emptyset$.
- **Hit Rate@K** ($K \in \{1,3,5,10\}$): `1.0` if $|D_K \cap R| \ge 1$ else `0.0`.
- **MRR / MRR@10:** Reciprocal rank $1 / r_1$ of the first relevant document ($r_1$ is 1-indexed), or `0.0` if none is retrieved.
- **nDCG@K** ($K \in \{5,10\}$) with **graded relevance** and exponential gain (matching BEIR / `trec_eval` / `ranx`):
  $$\mathrm{DCG@K} = \sum_{i=1}^{K} \frac{2^{\mathrm{rel}_i} - 1}{\log_2(i + 1)}, \qquad \mathrm{nDCG@K} = \frac{\mathrm{DCG@K}}{\mathrm{IDCG@K}}$$
  where $\mathrm{IDCG@K}$ is computed from all positive relevance grades sorted descending.
- **Latency & Throughput:** Mean, P50, P95 per-query retrieval latency in milliseconds (`time.perf_counter()`), indexing time in ms, and overall `queries_per_second`.

## 3. Factual Failure Categorization (Phase 2)
Phase 2 assigns only factual rank-based labels (without speculating on root causes):
- `no_relevant_in_top_10`: No document with `grade > 0` appears within ranks 1–10.
- `ranked_too_low_6_to_10`: First relevant document appears at ranks 6–10 (missed top-5).

## 4. Verification Status
- Hand-verified binary, graded nDCG, duplicate-ID, and edge-case unit tests in [test_metrics.py](../backend/tests/test_metrics.py) **PASS**.
- Cross-validation test against `ranx` **0.3.21** (`ndcg_burges@5`, `mrr`, `recall@5`, `precision@5`) **PASSES**.
- Note on gain conventions: `ranx`'s default `ndcg@k` uses **linear Järvelin gain** (`rel / log2(i + 1)`), while BEIR / `trec_eval` (and CareTrace's `metrics.py`) use **exponential Burges gain** (`(2^rel - 1) / log2(i + 1)`), exposed in `ranx` as `ndcg_burges@k`.
- Full-corpus ranking (`eval_depth = 3,633`) is enabled in benchmark evaluation runs so full-ranking `MRR` is measured accurately and separately from `MRR@10`.

## 5. Evaluation Hygiene
- All Phase 2–4 experimentation used NFCorpus **`dev`** (324 queries).
- NFCorpus **`test`** (323 queries) remained strictly locked through Phases 1–9 and was executed **once** on the frozen Hybrid RRF configuration (`run_20261229_143058_36f82e`, SHA-256 `9e60e750...`); see [final_test_evaluation.md](../reports/final_test_evaluation.md). Zero tuning occurred after viewing test scores.
- Retrieval metrics and RAG generation metrics are strictly separated; no generation metrics are reported until Phase 5 adds the RAG pipeline.
- **Truncated candidate pool MRR rule:** Hybrid RRF (`depth=100`) and Reranking (`pool=10..50`) evaluate over truncated candidate pools rather than all `3,633` documents; cross-system comparisons therefore use `MRR@10`, `nDCG@5/10`, `Recall@5/10`, `Precision@1/5/10`, `Hit Rate@5/10`, and `Grade-2 Micro Recall@10`.
- **Statistical testing:** Major deltas use **10,000-resample paired bootstrap 95% confidence intervals** (`paired_bootstrap_ci()` in `backend/app/retrieval/regression.py`). Significance is claimed only when the 95% CI excludes zero.
