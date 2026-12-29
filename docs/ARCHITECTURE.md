# Architecture — CareTrace AI (Phases 1–8 Complete)

CareTrace AI separates **document ingestion**, **isolated retrieval namespaces**, **RAG generation with deterministic citation verification**, **versioned evaluation & regression gating**, and the **React/TypeScript workbench**.

```mermaid
flowchart LR
    UI["React + TS Frontend (9 Pages)"] -->|"HTTP / SSE /api proxy"| API["FastAPI REST API (48 Paths)"]
    API --> ING["Ingestion Service (PyMuPDF / CSV / TXT / Tesseract OCR)"]
    ING --> DB[("SQLite WAL: docs, pages, chunks, evals, failures, sessions")]
    DB --> IDX["UnifiedIndexManager (nfcorpus read-only | user_docs incremental)"]
    IDX --> RET["BM25 clinical_combined + Dense MiniLM FAISS + RRF k=30"]
    RET --> CE["Optional Cross-Encoder (ms-marco-MiniLM-L-6-v2, pool=10)"]
    RET --> RAG["RAG Pipeline: Context Budget, Conflicts, Sufficiency, Guard"]
    RAG --> PROV["Mode A Extractive (Default) | Mode B Ollama | Mode C Gemini"]
    PROV --> VER["Deterministic Citation Verifier & Session Memory"]
    RET --> EVAL["Evaluation & Regression Platform (Pass / Warn / Blocked)"]
    VER --> EVAL
    EVAL --> DB
```

## Module Map

### Backend (`backend/app/`)
- `core/` — `pydantic-settings` config and structured logging.
- `database/` — SQLAlchemy 2.x SQLite engine (`WAL`, `foreign_keys=ON`) + safe idempotent `migrate.py` with backup utility.
- `models/entities.py` — `Document`, `DocumentPage`, `Chunk`, `IngestionLog`, `EvaluationRun`, `EvaluationQueryResult`, `FailureReview`, `RagSession`, `RagSessionMessage`, `RagContextRecord`, `RagCitationRecord`, `RagEvaluationRun`, `FailureRecord`, `FailureReviewHistory`, `DatasetVersion`, `RegressionReport`, `EvaluationJob`.
- `ingestion/` — file validation, SHA-256 deduplication per collection, PyMuPDF + Tesseract OCR v5.4.0 fallback, CSV/TXT extraction, NFC normalization, safe deletion cascade.
- `chunking/base.py` — `full_document`, `fixed`, `recursive` (no silent truncation).
- `retrieval/` — `tokenizers.py` (negation-safe stopwords, Snowball stemming, honorific stripping), `bm25.py` (`okapi` & `okapi_positive_idf`), `dense.py` (FAISS `IndexFlatIP`, sliding windows `256/192`), `hybrid.py` (RRF `k=30, d=100`), `reranker.py`, `index_manager.py`, `regression.py` (12 thresholds, leak hard-block, paired bootstrap CIs).
- `generation/` — `extraction.py`, `conflicts.py`, `context.py`, `citations.py`, `sessions.py`, `sufficiency.py` (`informative_idf` + query-override guard), `evidence_selector.py` (`bm25_sentence` default), `prompts.py` (SHA-256 versioned), `providers.py`, `pipeline.py`.
- `evaluation/` — `metrics.py` (`ranx`-validated Burges nDCG), `runner.py`, `rag_eval.py`.
- `services/platform.py` — failure review CRUD/history, dataset registry, unified experiment comparison, dashboard analytics, safe CSV/JSON/Markdown exports.
- `api/` — `routes.py`, `rag_routes.py`, `platform_routes.py` (**48 OpenAPI paths** incl. scope-checked `GET /documents/{doc_id}/file`).

### Frontend (`frontend/src/`)
- React 18, TypeScript (`strict`), Vite 6, Tailwind CSS 3, React Router 6 (lazy routes), TanStack Query 5, Recharts 2, Radix UI (`Dialog`, `Tabs`, `Tooltip`), React Hook Form + Zod, Sonner, Lucide React.
- See [FRONTEND_ARCHITECTURE.md](FRONTEND_ARCHITECTURE.md), [UI_DESIGN_SYSTEM.md](UI_DESIGN_SYSTEM.md), and [FRONTEND_API_CONTRACT.md](FRONTEND_API_CONTRACT.md).
