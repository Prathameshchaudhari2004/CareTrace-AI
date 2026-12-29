# Frontend API Contract (`docs/FRONTEND_API_CONTRACT.md`)

Prepared for **Phase 7 (React + TypeScript + Vite + Tailwind + TanStack Query + Recharts)**.
Canonical machine-readable OpenAPI 3.1 schema: [`docs/openapi.json`](openapi.json) (**48 paths**).

- **Local Base URL:** `http://127.0.0.1:8000`
- **CORS Allowed (default):** `http://localhost:5173`, `http://127.0.0.1:5173`
- **Auth Model:** Local educational research prototype (no JWT/OAuth yet). Deterministic scoping uses `owner_scope`, `collection_id`, and `patient_scope` parameters. **Never** treat client-provided scopes as production multi-tenant auth without server-side authentication.
- **Data Integrity Rule:** Every displayed dashboard metric comes directly from SQLite. Never invent fallback demo numbers — render empty states when counts are `0` or nullable metrics are `null`.

---

## 1. System & Health

| Method | Path | Purpose | Empty / Error States |
| --- | --- | --- | --- |
| `GET` | `/health` | Backend liveness, SQLite, Tesseract, RAM, indexed counts | `warnings[]` surfaces low RAM or missing OCR |
| `GET` | `/retrieval/health` | Index namespace versions & states (`nfcorpus`, `user_docs`) | `user_index_state: "missing"` before uploads |
| `GET` | `/retrieval/configurations` | Strategies, tokenizers, model IDs, defaults | Static config payload |
| `GET` | `/rag/health` | Approved RAG defaults (`hybrid_rrf`, `bm25_sentence`, `informative_idf`), prompt versions, provider status | Lists unavailable providers honestly |
| `GET` | `/rag/providers` | `extractive`, `ollama`, `gemini` (`configured`, `available_now`, `live_tested`, `requires_consent`) | `available_now: false` when unreachable / no key |

## 2. Dashboard Analytics (Page 1: Overview)

| Method | Path | Query Params | Response Highlights |
| --- | --- | --- | --- |
| `GET` | `/dashboard/summary` | — | `indexed_documents`, `total_chunks`, `nfcorpus_documents`, `synthetic_documents`, `uploaded_documents`, `benchmark_datasets`, `total_experiments`, `latest_retrieval_metrics`, `latest_rag_metrics`, `open_failures`, `critical_failures`, `resolved_failures`, `latest_release_decision`, `providers[]`, `indexing_status` |
| `GET` | `/dashboard/trends` | — | `retrieval_trends[]` (`ndcg_at_10`, `mrr_at_10`, `recall_at_10`, `p95_latency_ms`), `rag_trends[]` (`task_completion_rate`, `citation_precision_mean`, `correct_abstention_rate`, `isolation_pass_rate`, `p95_total_latency_ms`), `regression_history[]` |
| `GET` | `/dashboard/activity` | `limit=20` | `items[]` sorted newest-first across IR evals, RAG evals, regression checks, failure reviews |
| `GET` | `/dashboard/failure-distribution` | `experiment_kind?` | `by_category`, `by_severity`, `by_status`, `total`, `human_reviewed_count` |

## 3. Documents (Page 2: Document Library)

| Method | Path | Notes |
| --- | --- | --- |
| `POST` | `/documents/upload` | `multipart/form-data`: `file`, `collection_id`, `patient_scope?`, `document_type`, `chunking_strategy`, `chunk_size_tokens`, `chunk_overlap_tokens`. `400` on unsupported/oversized files. Returns `duplicate_detected`. |
| `GET` | `/documents` | Filters: `collection_id`, `source_type`, `status`, `q`, `limit` (1–500), `offset`. |
| `GET` | `/documents/{doc_id}` | Metadata, page previews (`extraction_method`), ingestion logs. `404` if missing. |
| `GET` | `/documents/{doc_id}/chunks` | Ordered chunk list with token estimates. |
| `DELETE` | `/documents/{doc_id}` | Deletes document and syncs BM25 + user FAISS index. |

## 4. Retrieval Playground (Page 3)

| Method | Path | Body Highlights |
| --- | --- | --- |
| `POST` | `/search` | `{ query, strategy: "bm25"|"dense"|"hybrid"|"hybrid_rerank", top_k, collection_id?, patient_scope?, rrf_k, bm25_depth, dense_depth, candidate_pool_size?, tokenizer_name? }`. Returns raw uncalibrated scores + `score_disclaimer` + per-stage latency breakdown. `503` if dense index missing; `422` on invalid strategy. |
| `POST` | `/search/compare` | Side-by-side comparison across `strategies[]` on identical query and scope. |

## 5. Ask CareTrace / RAG (Page 4)

| Method | Path | Notes |
| --- | --- | --- |
| `POST` | `/rag/query` | `{ query, collection_id?, patient_scope?, session_id?, owner_scope, provider_mode: "extractive"|"ollama"|"gemini", external_provider_consent, token_budget, top_k, use_reranking, evidence_strategy, sufficiency_mode, prompt_version }`. Returns `response_state` (`answered`, `evidence_only`, `insufficient_evidence`, `conflicting_evidence`, `clarification_required`, `provider_unavailable`, `access_denied`), final cited `citations[]`, `context_citations[]`, `evidence_spans[]`, `verification`, `sufficiency`, `conflicts`, `structured_extractions[]`, `context_summary`, `timings_ms`, `usage`. |
| `POST` | `/rag/query/stream` | `text/event-stream` emitting `meta` (`verified: false`) → `evidence` → `verification` → `final`. |
| `POST` | `/rag/compare` | Compare provider modes on identical question. |
| `POST` | `/sessions` | Create scoped session (`ttl_minutes`). `201`. |
| `GET` | `/sessions/{session_id}` | Scope-checked (`403` on wrong owner/collection/patient/expired, `404` missing). |
| `GET` | `/sessions/{session_id}/history` | Bounded history (`limit`). |
| `POST` | `/sessions/{session_id}/reset` | Clears turn history. |
| `DELETE` | `/sessions/{session_id}` | Deletes session & messages. |
| `GET` | `/context/{request_id}` | Selected/excluded chunks & exclusion reasons (`collection_id`, `patient_scope` checks). |
| `GET` | `/citations/{citation_id}` | Full source citation provenance (`collection_id`, `patient_scope` checks). |

## 6. Evaluation Lab, Experiments & Regressions (Pages 5 & 7)

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/datasets` | Versioned benchmark & synthetic fixtures with checksums and `is_locked`. |
| `GET` | `/datasets/{dataset_id}/versions` | Full version history, split metadata, license, limitations. |
| `GET` | `/experiments` | Unified retrieval + RAG list (`kind=all|retrieval|rag`, `dataset_name?`). Includes `config_hash`. |
| `GET` | `/experiments/compare` | `?baseline_run_id=...&candidate_run_id=...`. Returns `compatible`, `incompatibility_reasons`, `release_decision`, `metric_deltas`, query diffs. |
| `GET` | `/experiments/{exp_id}` | Full run detail (`404` missing). |
| `POST` | `/evaluations/run` | Starts background RAG eval job (`202` with `job_id`, `progress_url`). |
| `GET` | `/evaluations` | Legacy retrieval run list. |
| `GET` | `/evaluations/{run_id}` | Retrieval run detail. |
| `GET` | `/evaluations/{run_id}/results` | Per-query results (`only_failures`, `limit`, `offset`). |
| `GET` | `/evaluations/{target_id}/progress` | Poll job status (`queued|running|completed|failed|interrupted`) or completed `run_id`. |
| `POST` | `/regressions/check` | Persists regression check with all 12 configurable thresholds (`201`). |
| `GET` | `/regressions` | List persisted regression reports (`limit`). |
| `GET` | `/regressions/{report_id}` | Full regression report JSON. |

## 7. Failure Analysis (Page 6)

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/failures` | Paginated `{ total, limit, offset, items[] }`. Filters: `run_id`, `experiment_kind`, `category`, `severity`, `review_status`, `q`, `sort_by`, `sort_order`. |
| `GET` | `/failures/{failure_id}` | Full detail including `history[]`. |
| `POST` | `/failures/{failure_id}/review` | Appends immutable `failure_review_history` row and sets `human_reviewed: true`. |
| `GET` | `/failures/{failure_id}/history` | Immutable review audit trail. |

## 8. Exports

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/reports/export` | `?id=<run_or_reg_id>&format=json|csv|markdown&include_evidence=false`. Sets `Content-Disposition: attachment`. Raw document bodies omitted by default. |
| `GET` | `/reports/{report_id}` | Returns report JSON payload. |

## UI Empty / Loading / Error Conventions

- **Loading:** Show skeleton rows for tables and inline spinner on `/evaluations/run` progress polling (poll every 1–2s until `status` is terminal).
- **Empty states:** When `total === 0` or `latest_rag_metrics` is empty, show actionable instructions (e.g., "Run an evaluation in Evaluation Lab").
- **Errors:** Always surface FastAPI `detail` string clearly; `503` means index not built yet, `403` means authorization/scope mismatch, `422` means invalid filter/body value.
- **Unverified / Unavailable:** Render `null` metrics (e.g. `unsupported_answer_rate`, `estimated_cost_usd`) as `"Unavailable"` — never `0` or `0%`.
