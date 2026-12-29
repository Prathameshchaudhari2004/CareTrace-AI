# Evaluation Platform Architecture (`Phase 6`)

CareTrace AI unifies retrieval benchmarking (BEIR NFCorpus) and authored synthetic RAG evaluations inside a single versioned SQLite platform while keeping their corpora, fixtures, and metric definitions strictly separated.

## Key Tables (`backend/app/models/entities.py`)

- `dataset_versions` — tracks checksummed datasets (`nfcorpus`, `rag_abstention_dev`, `rag_eval_v1_frozen`, `rag_eval_v2_independent`, `synthetic_demo`, `synthetic_demo_v2`, `policy_demo`, `conflict_demo`) with SHA-256 checksums, split info, and `is_locked` flags.
- `evaluation_runs` & `evaluation_query_results` — preserved retrieval benchmark history (Phases 2–4). Indexed on `(dataset_name, created_at)` and `strategy_name`.
- `rag_evaluation_runs` — preserved RAG evaluation runs (Phases 5–6). Indexed on `(fixture_name, created_at)`.
- `failure_records` & `failure_review_history` — unified persistent failure-review workflow with immutable audit history separating machine-assigned `auto_category` from human-reviewed annotations (`human_reviewed=True`).
- `regression_reports` — saved comparison reports with configurable thresholds and release decisions (`pass`, `warning`, `blocked`, `insufficient_evidence`).
- `evaluation_jobs` — background evaluation job tracking (`queued`, `running`, `completed`, `failed`, `interrupted`) with automatic restart recovery marking orphaned `running` jobs as `interrupted`.

## Compatibility Rules

`GET /experiments/compare` and `POST /regressions/check` refuse misleading comparisons and return `compatible: false` with `release_decision: "insufficient_evidence"` when:

1. One run is a `retrieval` benchmark and the other is a `rag` evaluation.
2. Two retrieval runs use different `dataset_name` or `split_name`.
3. Two RAG runs use different `fixture_name` or different `fixture_sha256` checksums.

## Configuration Reproducibility

Every run exposed via `GET /experiments` and `GET /experiments/{id}` includes a deterministic 16-char SHA-256 `config_hash` computed over canonical sorted JSON of its retrieval/chunking/provider parameters alongside `dataset_version` and `dataset_checksum`.
