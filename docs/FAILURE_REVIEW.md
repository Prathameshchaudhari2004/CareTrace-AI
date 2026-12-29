# Failure Review Workflow (`Phase 6`)

Service: `backend/app/services/platform.py`
Endpoints: `GET /failures`, `GET /failures/{id}`, `POST /failures/{id}/review`, `GET /failures/{id}/history`

## Auto-Classification vs Human Review

Every failure synced from `rag_evaluation_runs` or `evaluation_query_results` starts with:

- `auto_category` — deterministic machine classification (never overwritten)
- `failure_category` — starts equal to `auto_category`, editable by human reviewers
- `human_reviewed: false` — CareTrace AI **never** fabricates human reviews

Only an explicit `POST /failures/{id}/review` call sets `human_reviewed = true` and appends an immutable row to `failure_review_history` capturing `reviewer`, previous/new status, severity, category, notes, suspected root cause, proposed experiment, and resolution.

## Allowed Values

- **Severity:** `critical`, `high`, `medium`, `low`
- **Review Status:** `open`, `investigating`, `resolved`, `accepted_limitation`, `fixture_issue`
- **Failure Categories (12):** `retrieval_failure`, `ranking_failure`, `evidence_extraction_failure`, `citation_failure`, `missing_information`, `incorrect_abstention`, `contradiction_handling`, `document_trust_failure`, `isolation_failure`, `provider_failure`, `latency_regression`, `evaluation_issue`

## Querying & Pagination

`GET /failures` supports `run_id`, `experiment_kind` (`rag` | `retrieval`), `category`, `severity`, `review_status`, free-text search `q`, `sort_by` (`created_at`, `updated_at`, `severity`, `query_id`), `sort_order` (`asc` | `desc`), `limit` (1–500), and `offset`.
