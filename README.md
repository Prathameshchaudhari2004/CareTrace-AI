# CareTrace AI — Healthcare Document Intelligence & Retrieval Evaluation Platform

> **Educational Research Prototype Disclaimer:** CareTrace AI is built for studying and measuring healthcare document retrieval reliability. It is **not clinically validated**, does **not** claim HIPAA compliance, does **not** use real patient data, and must **not** be used for medical diagnoses or treatment recommendations.

An end-to-end, reproducible AI engineering platform combining **hybrid lexical + dense retrieval**, **evidence-backed RAG with deterministic citation verification**, **controlled ablations**, **automated regression gating**, **failure-review triage**, and a **React + TypeScript enterprise workspace**.

---

## Problem Statement

Healthcare operations teams waste significant time searching across discharge summaries, laboratory reports, referral letters, insurance policies, and clinical guidelines.

- **Keyword search (BM25)** misses synonyms, typos (`quercitin`), brand names (`Prozac`), and morphological shifts (`endocannabinoids`), and suffers abbreviation collisions (`Dr.` → `DR` dietary restriction).
- **Semantic vector search** introduces drift on exact clinical/chemical terms (`methylmalonic acid` rank `1 → 87`, `Easter Island` rank `1 → 104`).
- **Naive RAG** retrieves the right document yet misses the answer clause, over-cites irrelevant context, fails to abstain on missing evidence, or silently obeys instructions embedded inside untrusted documents.

CareTrace AI measures each engineering change with controlled experiments, preserves failed runs honestly, and blocks regressions automatically.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TS Workspace (9 Pages)"] -->|"HTTP / SSE"| API["FastAPI REST API (48 Paths)"]
    API --> ING["Ingestion + Tesseract OCR v5.4.0"]
    ING --> DB[("SQLite WAL (17 Tables)")]
    DB --> IDX["Isolated Indexes (nfcorpus | user_docs)"]
    IDX --> RET["Hybrid RRF (BM25 + MiniLM FAISS, k=30, d=100)"]
    RET --> CE["Optional Cross-Encoder (pool=10)"]
    RET --> RAG["RAG Pipeline (Context, Conflicts, Sufficiency)"]
    RAG --> MODES["Evidence-Only (Default) | Ollama | Gemini"]
    MODES --> VER["Deterministic Citation Verifier"]
    RET --> EVAL["Evaluation & Regression Platform"]
    VER --> EVAL
    EVAL --> DB
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md).

---

## Application Screenshots

Real Playwright Chromium captures from the live local backend (`docs/screenshots/`, `1366×768` laptop & `390×844` mobile, zero fake data):

| Overview Dashboard | Retrieval Comparison (BM25 vs Hybrid) |
| :---: | :---: |
| ![Overview](docs/screenshots/01-overview.png) | ![Retrieval Comparison](docs/screenshots/05-retrieval-comparison.png) |

| Ask CareTrace & Citation Inspector | Failure Analysis Workbench |
| :---: | :---: |
| ![Citation Inspector](docs/screenshots/07-citation-inspector.png) | ![Failure Analysis](docs/screenshots/11-failure-analysis.png) |

| Regression Reports (Blocked Gate) | Mobile Overview (`390×844`) |
| :---: | :---: |
| ![Regression Reports](docs/screenshots/12-regression-reports.png) | ![Mobile Overview](docs/screenshots/14-mobile-overview.png) |

*Additional captures (`02-document-library.png`, `03-document-preview.png`, `04-retrieval-playground.png`, `06-ask-caretrace.png`, `08-evaluation-lab.png`, `09-experiment-history.png`, `10-experiment-comparison.png`, `13-settings.png`, `15-mobile-ask-caretrace.png`) live in `docs/screenshots/`.*

---

## Key Features (Phases 1–8 Complete)

- **Document Ingestion & OCR:** PDF, scanned PDF, TXT, CSV, PNG, JPG; file validation, `25 MB` limit, SHA-256 deduplication per collection, PyMuPDF + Tesseract OCR v5.4.0 fallback (verified on 2-page image-only PDF), deletion cascade, and scoped read-only `GET /documents/{doc_id}/file` preview.
- **Chunking & Tokenizers:** `full_document`, `fixed`, `recursive` (no silent truncation); negation-preserving clinical stopwords, Snowball stemming, and case-sensitive honorific stripping (`clinical_combined`).
- **Retrieval Engine:** BM25 (`okapi` + `okapi_positive_idf`), Dense FAISS (`all-MiniLM-L6-v2` sliding windows `256/192`), equal-weight Hybrid RRF (`k=30, d=100`), optional Cross-Encoder (`ms-marco-MiniLM-L-6-v2`, `pool=10`), and pre-ranking `collection_id`/`patient_scope` isolation.
- **Evidence-Backed RAG:** Mode A verbatim extractive default (`bm25_sentence`, zero API key), optional Mode B (`Ollama`) & Mode C (`Gemini` with explicit consent gate, timeout, retries), context token budgeting (`1024/2048/4096`), conflict-vs-temporal-trend detection, `informative_idf` sufficiency + deterministic query-override guard, session memory with TTL & scope isolation, and inline clickable `[n]` citation verification.
- **Evaluation, Failure Review & Regressions:** `ranx`-validated IR metrics (`P@K`, `R@K`, `Hit@K`, `MRR`, `MRR@10`, Burges `nDCG@K`), separate authored synthetic RAG evaluation fixtures, immutable failure-review history separating `auto_category` from human review (`0` fabricated reviews), 12-threshold release gating (`Pass`/`Warning`/`Blocked`/`Insufficient Evidence` — confirmed leaks always `Blocked`), and privacy-safe `JSON`/`CSV`/`Markdown` exports.
- **React + TypeScript Enterprise Frontend:** 9 lazy-loaded pages, deep navy collapsible sidebar, `Ctrl+K` command palette, real SSE streaming, Recharts visualizations, responsive `1920×1080` → `360×800` with `0` horizontal overflow.

---

## Technology Stack

- **Backend:** Python `3.11.15`, FastAPI, Pydantic v2, SQLAlchemy 2.x, SQLite (`WAL`), Uvicorn, PyMuPDF, Pillow, Tesseract OCR `v5.4.0`, Pandas, NumPy, Scikit-learn, `rank-bm25`, `snowballstemmer`, `sentence-transformers`, `faiss-cpu`, `torch` (CPU-only), `ranx`, Pytest.
- **Frontend:** React `18.3`, TypeScript (`strict`), Vite `6.4`, Tailwind CSS `3.4`, React Router `6`, TanStack Query `5`, Recharts `2.15`, Radix UI, React Hook Form + Zod, Sonner, Lucide React, Vitest, React Testing Library, Playwright (Chromium v1260).
- **CI / Packaging:** GitHub Actions (`.github/workflows/ci.yml`, `full-evaluation.yml`), Docker / Docker Compose (configs validated structurally; `docker` CLI unavailable locally).

---

## Datasets & Strict Isolation

- **BEIR NFCorpus (Public Benchmark):** `3,633` scientific abstracts, `dev` split **`324` queries** (oracle `R@5=0.4351`, `R@10=0.6006`), `test` split **`323` queries** (oracle `R@5=0.4624`, `R@10=0.6146`; held out through all tuning and evaluated **once** on the frozen config). Scientific abstracts are **not** equivalent to clinical EHR notes.
- **Synthetic Healthcare Fixtures (`data/synthetic/`):** Clearly labeled fictional discharge summaries, CSV labs, prescriptions, referrals, scanned PNG/PDF notes, policies, conflict v1/v2 versions, and prompt-injection tests (`synthetic_demo`, `synthetic_demo_v2` clean cohort, `policy_demo`, `conflict_demo`).
- **RAG Evaluation Fixtures (`data/evaluation/`):** `rag_abstention_dev.json` (`12q`), `rag_eval_v1_frozen.json` (`62q`, frozen SHA-256 `992190002bcb4f4f...`), `rag_eval_v2_independent.json` (`24q`, clean unseen SHA-256 `db15010e7eddf6ec...`).

See [docs/DATASET.md](docs/DATASET.md) and [data/evaluation/DATA_LICENSE_NOTICE.md](data/evaluation/DATA_LICENSE_NOTICE.md) (*academic/research-only terms for BEIR NFCorpus / NutritionFacts.org queries & qrels; corpus abstracts downloaded via script, not committed*).

---

## Actual Benchmark Results

Full consolidated tables, checksums, and bootstrap intervals: [reports/FINAL_BENCHMARK_REPORT.md](reports/FINAL_BENCHMARK_REPORT.md) and [reports/final_test_evaluation.md](reports/final_test_evaluation.md).

### 1. Development Retrieval Benchmark (NFCorpus `dev`, 324q, isolated 3,633 docs)

| System | P@1 | P@5 | R@10 | Hit@10 | MRR@10 | nDCG@10 | G2 R@10 | Top-5 Fails | Online P95 (`top_k=10`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. BM25 (Original) | 0.3951 | 0.2698 | 0.1099 | 0.6235 | 0.4678 | 0.2673 | 0.2841 | 142 | **15.6 ms** |
| B. BM25 (`clinical_combined`) | 0.4105 | 0.2883 | 0.1296 | 0.6636 | 0.4886 | 0.2918 | 0.3052 | 135 | — |
| C. Dense (`all-MiniLM-L6-v2`) | 0.4290 | 0.3000 | 0.1367 | 0.6944 | 0.5080 | 0.3018 | 0.3532 | 129 | 40.2 ms |
| **D. Hybrid RRF (`k=30, d=100`, default)** | **0.4691** | 0.3241 | **0.1485** | **0.7191** | 0.5507 | 0.3328 | **0.3781** | 115 | **46.8 ms** |
| E. Hybrid + Rerank (`pool=10`, optional) | **0.4691** | **0.3315** | **0.1485** | **0.7191** | **0.5599** | **0.3335** | **0.3781** | **109** | 575.0 ms |

*Quality vs latency trade-off:* Hybrid RRF beat BM25 (`+0.0655 nDCG@10`, `p < 0.0001`) and Dense (`+0.0310`, `p < 0.0001`), recovering `17/24` Dense regressions with `0` dual-success regressions. Reranking (`pool=10`) gained only `+0.0007 nDCG@10` (`p = 0.872`, not significant) at `12.3×` latency, so Cross-Encoder remains disabled by default.

### 2. Held-Out Test Retrieval Benchmark (NFCorpus `test`, 323q — Single Frozen Run)

Executed **once** with zero post-hoc tuning (`run_20261229_143058_36f82e`, frozen config SHA-256 `9e60e750...`, `ranx` Burges nDCG max abs diff **`0.000000`**):

| Split / Run | P@1 | P@5 | P@10 | R@5 | R@10 | Hit@5 | Hit@10 | MRR@10 | nDCG@5 | nDCG@10 | G2 R@10 | P95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev (`324q`, `31cfa9`) | 0.4691 | 0.3241 | **0.2617** | 0.1046 | 0.1485 | 0.6451 | 0.7191 | 0.5507 | 0.3569 | 0.3328 | **0.3781** | 53.44 ms *(in-run)* |
| **Held-Out Test (`323q`, `36f82e`)** | **0.4768** | **0.3319** | 0.2563 | **0.1360** | **0.1698** | **0.6625** | **0.7214** | **0.5563** | **0.3860** | **0.3528** | 0.3333 | **42.28 ms** |

*Generalization notes:* Top-5 failures `109 / 323` (`33.7%`, dev `115 / 324 = 35.5%`), zero-hit queries **`0`**. Higher test `Recall@K` aligns partly with slightly higher oracle ceilings (`R@5 0.4624` vs `0.4351`; `R@10 0.6146` vs `0.6006`), while Grade-2 micro `R@10` dipped (`192/576 = 0.3333` vs dev `197/521 = 0.3781`) and `P@10` dipped `-0.0054`. These metrics measure scientific-abstract retrieval, **not** medical accuracy.

### 3. Synthetic RAG Evaluation Results (Mode A: Evidence-Only Extractive)

| Fixture | Config | Task Comp | Cit. Prec. | Cit. Rec. | DF EM | Corr. Abs. | Inc. Abs. | Trust | Iso | Fails | P95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 Frozen (`62q`, Phase 5) | `raw_overlap` + `raw` | 0.7419 | 0.4702 *(ctx)* | 1.0000 *(ctx)* | 0.5333 | 0.8000 | 0.0263 | 0.8000 | 0.7778 | 16 | 41.49 |
| v1 Frozen (`62q`, Phase 6.2 reg.) | `bm25_sentence` + `informative_idf` | **0.8226** | **0.6667** *(cited)* | 0.9342 *(cited)* | **0.6667** | **1.0000** | 0.0526 | 0.8000 | 0.8889 | **11** | 50.90 |
| **v2 Unseen (`24q`, clean)** | Reference (`raw_overlap` + `raw`) | 0.6667 | 0.5139 | 0.8750 | 0.5000 | 0.3333 | 0.0833 | **1.0000** | **1.0000** | 8 | 43.08 |
| **v2 Unseen (`24q`, clean)** | **Final (`bm25_sentence` + `informative_idf`)** | **0.7500** | 0.4583 | 0.7917 | 0.5000 | **0.6667** | 0.1667 | **1.0000** | **1.0000** | **6** | 48.70 |

---

## Notable Real Failure Analysis Findings

- **Abbreviation collision (`PLAIN-1049` `Dr. David Spence`):** Raw tokenization turned honorific `Dr.` into `dr`, matching `DR` (*dietary restriction*). Case-sensitive honorific stripping removed the false hits.
- **Dense regression recovery (`methylmalonic acid`, `Easter Island`, `Cornell`, `lovastatin`):** Dense drifted `1 → 87`, `1 → 104`, `1 → 31`, `1 → 17`; Hybrid RRF pulled them back to `4`, `8`, `1`, `1`.
- **Citation precision audit:** Phase 5 `0.4702` counted every chunk placed in context as cited; counting only emitted `[n]` markers raised `raw_overlap` precision to `0.7325` (`0.6667` on `bm25_sentence` due to multi-doc diversity).
- **Synthetic fixture self-reference (`ISO-03`/`ISO-04`):** Audit confirmed `0/9` real data leaks — an author comment inside `syn_p002_referral_letter.txt` literally contained `"SYN-P001"`. Clean `synthetic_demo_v2` scored `1.0000` isolation.

Full ledger: [docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md) and [reports/phase6_failure_ledger.md](reports/phase6_failure_ledger.md).

---

## Engineering Decisions (Summary)

- **Isolated benchmark indexes:** Keep NFCorpus (`3,633` docs) separate from synthetic/uploaded documents (`BM25` IDF contamination changed `12/324` top-10 rankings before isolation).
- **No silent truncation:** Sliding-window pooling (`256/192` tokens → `7,358` vectors) covers the `78.83%` of NFCorpus abstracts exceeding `all-MiniLM-L6-v2`'s 254-token limit.
- **Scale-free rank fusion:** Use equal-weight RRF (`k=30, d=100`) instead of summing unbounded BM25 scores and cosine similarities.
- **Evidence-driven rejection of Cross-Encoder default:** Reject `ms-marco-MiniLM-L-6-v2` as default because `+0.0007 nDCG@10` (`p = 0.872`) did not justify `12.3×` latency.
- **Honest separation of metrics:** Keep retrieval metrics, synthetic RAG metrics, and software tests distinct; keep structural citation validity separate from factual claim support.

Full ADR log: [docs/ENGINEERING_DECISIONS.md](docs/ENGINEERING_DECISIONS.md).

---

## Installation & Quick Start (Windows PowerShell)

```powershell
# 1. Backend environment (Python 3.11)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
# Optional ML stack (CPU-only PyTorch recommended on laptops)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt

# 2. Frontend dependencies (use npm.cmd in PowerShell)
Set-Location frontend; npm.cmd ci; Set-Location ..

# 3. Copy environment template (optional; Mode A works with zero API keys)
Copy-Item .env.example .env

# 4. Download NFCorpus & generate synthetic demo fixtures (if starting fresh)
.\.venv\Scripts\python.exe scripts\download_nfcorpus.py
.\.venv\Scripts\python.exe scripts\generate_synthetic_docs.py

# 5. Start both servers (FastAPI :8000 + Vite React :5173)
.\scripts\start-dev.ps1

# Stop cleanly (only kills PIDs recorded by start-dev.ps1)
.\scripts\stop-dev.ps1
```

Local URLs:
- **Frontend:** `http://127.0.0.1:5173`
- **Backend API:** `http://127.0.0.1:8000`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs` (schema: [docs/openapi.json](docs/openapi.json), `48` paths)

### Run All Verification Suites

```powershell
# Backend tests (39 tests)
.\.venv\Scripts\python.exe -m pytest backend\tests -v

# Frontend typecheck, unit tests (12 tests), and build
Set-Location frontend
npm.cmd run typecheck
npm.cmd test
npm.cmd run build

# Playwright E2E against running servers (8 journeys)
npx.cmd playwright test
```

### Docker Compose (Not Executed on This Host)

```bash
cp .env.example .env
docker compose up --build -d
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for environment variables, backup/migration, and pre-production security checklist.

---

## 4. Software Testing Summary

- **Backend pytest:** `39 passed, 0 failed, 1 warning` (`66.77s`, Starlette `httpx` deprecation warning only)
- **Frontend TypeScript strict:** `0` errors
- **Frontend Vitest:** `12 passed, 0 failed` (`7.33s`)
- **Vite production build:** succeeded (`11.80s`, `2,161` modules)
- **Playwright E2E (isolated Chromium v1260, real FastAPI):** `8 passed, 0 failed` (`1.4m`), `0` console errors, `0` failed requests, `0` horizontal overflow across `1920×1080` → `360×800`.

---

## Limitations & Pending Items

- **Domain & Validation:** Not clinically validated, not HIPAA compliant, scientific abstracts ≠ patient EHR records.
- **Auth:** Uses scope parameters (`owner_scope`, `collection_id`, `patient_scope`), not production OAuth/JWT.
- **Providers:** Only Mode A (`extractive`) is live-verified; `Ollama` (not installed locally) and `Gemini` (`GEMINI_API_KEY` absent) are implemented and mock-tested only.
- **Small Abstention Dev Set:** `rag_abstention_dev.json` (`12q`) tied all 5 `informative_idf` thresholds at `1.00`, selecting the loosest (`0.25/0.20`).
- **Held-Out Grade-2 Recall:** Grade-2 micro `R@10` on `test` (`0.3333`) dipped relative to `dev` (`0.3781`); kept unmodified under strict single-shot test governance.
- **Pending Optional Infra:** Docker build (Docker CLI absent locally), GitHub-hosted CI run (not pushed yet), and manual screen-reader WCAG audit.

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

---

## Future Improvements

1. Expand `rag_abstention_dev.json` (40–60 harder near-miss questions) and swap document-level tiny-cohort IDF for collection-level/background IDF.
2. Benchmark biomedical encoders (`PubMedBERT` / `BGE` / `BioLORD`) and cross-encoder rerankers tuned on biomedical pairs (validating on a fresh benchmark or CV split).
3. Add OIDC/JWT authentication, PostgreSQL backend option, and automated `@axe-core/playwright` accessibility checks in CI.
4. Build and run the Docker Compose stack and GitHub Actions workflow in a Docker-enabled runner.

---

## Documentation Index

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md) · [FRONTEND_ARCHITECTURE.md](docs/FRONTEND_ARCHITECTURE.md)
- [DATASET.md](docs/DATASET.md) · [EVALUATION.md](docs/EVALUATION.md) · [EVALUATION_PLATFORM.md](docs/EVALUATION_PLATFORM.md)
- [HYBRID_RETRIEVAL.md](docs/HYBRID_RETRIEVAL.md) · [RERANKING_ANALYSIS.md](docs/RERANKING_ANALYSIS.md) · [LATENCY_BENCHMARK.md](docs/LATENCY_BENCHMARK.md)
- [CONTEXT_MANAGEMENT.md](docs/CONTEXT_MANAGEMENT.md) · [CITATION_VERIFICATION.md](docs/CITATION_VERIFICATION.md) · [ANSWER_EVALUATION.md](docs/ANSWER_EVALUATION.md)
- [FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md) · [FAILURE_REVIEW.md](docs/FAILURE_REVIEW.md) · [REGRESSION_TESTING.md](docs/REGRESSION_TESTING.md)
- [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) · [ENGINEERING_DECISIONS.md](docs/ENGINEERING_DECISIONS.md) · [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)
- [FRONTEND_API_CONTRACT.md](docs/FRONTEND_API_CONTRACT.md) · [UI_DESIGN_SYSTEM.md](docs/UI_DESIGN_SYSTEM.md) · [USER_GUIDE.md](docs/USER_GUIDE.md) · [FRONTEND_TESTING.md](docs/FRONTEND_TESTING.md)
- [DEPLOYMENT.md](docs/DEPLOYMENT.md) · [CI_SETUP.md](docs/CI_SETUP.md) · [PRIVACY_AND_LIMITATIONS.md](docs/PRIVACY_AND_LIMITATIONS.md) · [INTERVIEW_PREPARATION.md](docs/INTERVIEW_PREPARATION.md)
- [FINAL_BENCHMARK_REPORT.md](reports/FINAL_BENCHMARK_REPORT.md) · [final_test_evaluation.md](reports/final_test_evaluation.md)
