# User Guide (`CareTrace AI`)

## Starting Locally on Windows PowerShell

```powershell
.\scripts\start-dev.ps1
```

Stop the started backend/frontend processes cleanly:

```powershell
.\scripts\stop-dev.ps1
```

Default local URLs:
- **Frontend:** `http://127.0.0.1:5173`
- **Backend API:** `http://127.0.0.1:8000`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

> **PowerShell Tip:** Scripts invoke `npm.cmd` rather than `npm.ps1` so you never need to relax your Windows PowerShell execution policy.

## Core Workflows

1. **Overview (`/overview`):** Inspect live SQLite counts (benchmark vs synthetic vs uploaded docs), compare executed NFCorpus retrieval benchmarks (`nDCG@10`, `Recall@10`, `MRR@10`), click any Failure Breakdown bar to jump to filtered triage, and monitor release-blocking regressions.
2. **Documents (`/documents`):** Search, filter, sort, upload PDF/scanned PDF/TXT/CSV/PNG/JPG files (max 25 MB; SHA-256 duplicates detected automatically), inspect extracted pages/chunks/metadata, and delete documents with index synchronization.
3. **Retrieval Playground (`/playground`):** Experiment with BM25, Dense FAISS, Hybrid RRF (default `k=30`, depth `100`), and Cross-Encoder reranking (`pool=10`). Toggle **Compare side-by-side** to inspect rank deltas (`NEW`, `+N`, `-N`), dropped docs, and timing breakdowns.
4. **Ask CareTrace (`/ask`):** Ask natural-language questions over scoped synthetic collections (`synthetic_demo_v2`, `policy_demo`, `conflict_demo`). Evidence-Only mode is the default and requires no API key. Click inline `[n]` citations to inspect exact passages and expand context/timings.
5. **Evaluation Lab (`/evaluations`):** Queue async RAG evaluations (`rag_eval_v2_independent`, `rag_eval_v1_frozen`, `rag_abstention_dev`), poll real backend progress, view metrics & charts with denominators, and export JSON/CSV/Markdown reports. The 323-query NFCorpus `test` split remains locked.
6. **Experiments (`/experiments`):** Pick any 2 runs to inspect metric deltas, direction-aware coloring, paired bootstrap CIs (when available), and compatibility checks (IR vs RAG or mismatched checksums are blocked from misleading comparisons).
7. **Failure Analysis (`/failures`):** Triage all real synced failures, filter by category/severity/status/kind, compare expected vs actual side-by-side, and persist human review annotations into an immutable review history.
8. **Regression Reports (`/regressions`):** Review `Pass`, `Warning`, `Blocked`, and `Insufficient Evidence` release gates, run new checks, inspect metric-definition-change notices, and export reports.
9. **Settings (`/settings`):** Configure browser-local defaults (zero secrets in `localStorage`) and inspect live backend health, Tesseract OCR version, RAM, vector index state, and LLM provider availability.

Use **`Ctrl+K`** (or **`Cmd+K`**) anywhere to open the command palette.
