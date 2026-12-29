# Continuous Integration Setup (`Phase 6`)

CareTrace AI splits automated verification into two GitHub Actions workflows so routine pull requests stay fast and free of heavy neural model downloads:

## 1. Lightweight CI (`.github/workflows/ci.yml`)

- **Triggers:** `push` and `pull_request` on `main` / `master`
- **Runtime:** `ubuntu-latest`, Python `3.11`, 10 min timeout
- **Steps:**
  1. Installs `backend/requirements.txt`, `pytest`, `httpx`, `snowballstemmer` (no PyTorch/CUDA/FAISS downloads).
  2. Runs `python -m compileall -q backend/app scripts`.
  3. Runs `pytest backend/tests -v` skipping OCR binary and full benchmark tests (`-k "not test_multipage_scanned_pdf_real_tesseract_ocr and not test_real_nfcorpus"`).

## 2. Manual Full Model Evaluation (`.github/workflows/full-evaluation.yml`)

- **Trigger:** `workflow_dispatch` only (manual)
- **Inputs:**
  - `run_rag_v2` (default `true`) — installs CPU-only PyTorch, Sentence Transformers, FAISS, runs `build_phase6_fixtures.py` and `run_phase6_experiments.py`
  - `run_nfcorpus_dev` (default `false`) — downloads BEIR NFCorpus and runs `run_phase4_experiments.py`
- Uploads `reports/` as a GitHub Actions artifact.

## Local Validation Status

> **Honest Status:** Both YAML workflow files were created and validated locally for YAML syntax. **No GitHub-hosted Actions run has been executed yet**, because this repository has not been pushed to GitHub. Never report GitHub-hosted CI as passed until an actual remote workflow run completes green.
