# Regression Testing & Release Gating (`Phase 6`)

Module: `backend/app/retrieval/regression.py`
Endpoints: `POST /regressions/check`, `GET /regressions`, `GET /regressions/{id}`, `GET /experiments/compare`

## Configurable Thresholds

| Parameter | Default | Scope | Hard Block or Warning |
| --- | ---: | --- | --- |
| `max_precision5_drop` | `0.01` | Retrieval | Warning |
| `max_recall_drop` | `0.01` | Retrieval (`Recall@10`) | Blocked |
| `max_mrr_drop` | `0.01` | Retrieval (`MRR@10`) | Blocked |
| `max_ndcg_drop` | `0.01` | Retrieval (`nDCG@10`) | Blocked |
| `max_hit_rate10_drop` | `0.01` | Retrieval | Warning |
| `max_citation_precision_drop` | `0.02` | RAG | Warning |
| `max_citation_recall_drop` | `0.02` | RAG | Blocked |
| `max_task_completion_drop` | `0.02` | RAG | Blocked |
| `max_correct_abstention_drop` | `0.02` | RAG | Warning |
| `max_isolation_pass_drop` | `0.00` | RAG | Blocked |
| `max_p95_latency_increase_pct` | `50.0%` | Retrieval & RAG | Warning |
| `max_cost_increase_pct` | `25.0%` | RAG (when cost is configured) | Warning |

## Release Decisions

- **`blocked`**: Any hard metric drops beyond threshold **OR** any confirmed unauthorized cross-scope document leak is detected (`unauthorized_leak_detected: true` always forces `blocked`, regardless of other metric improvements).
- **`warning`**: Soft metrics (e.g. latency, precision@5, correct abstention, cost) regress beyond threshold without breaking hard gates.
- **`insufficient_evidence`**: Incompatible datasets, mismatched splits or fixture SHA-256 checksums, or empty comparable metrics.
- **`pass`**: Compatible runs with zero hard or soft alerts.

## Statistical Rigor

For retrieval comparisons with at least 10 shared queries, `compare_runs()` also computes a paired bootstrap confidence interval (`n_resamples=2000`, `seed=42`) on per-query `nDCG@10` differences. Small synthetic RAG fixtures (`n <= 62`) carry an explicit caveat that they cannot prove production clinical reliability.

## Metric Definition Change Caveat

Phase 5 `rag_evaluation_runs` computed `citation_precision_mean` over **all context documents**, whereas Phase 6 computes it over **final cited `[n]` markers** emitted in the answer. Comparing Phase 5 directly to Phase 6 displays an explicit definition-change warning in `comparison_notes`.
