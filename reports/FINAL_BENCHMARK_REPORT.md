# CareTrace AI — Final Benchmark & Engineering Evaluation Report

> **Scope & Integrity Statement:** Every figure in this report comes directly from executed runs persisted in SQLite (`data/caretrace.db`), `experiments/*.json`, and `reports/*.{json,csv}`. Development ablations used BEIR NFCorpus `dev` (`324` queries). The **323-query BEIR NFCorpus held-out `test` split was executed exactly once** (`run_20261229_143058_36f82e`) after freezing the approved Hybrid RRF configuration (SHA-256 `9e60e750...`), with zero post-hoc tuning. This prototype is **not** clinically validated and **not** HIPAA compliant.

## Test Environment
- **OS / CPU / RAM:** Windows 11 Pro · Intel Core i7-9850H (6C / 12T) · 15.73 GB RAM (~2.3–3.7 GB free during model runs) · CPU-only ML execution
- **Runtime:** Python `3.11.15` (`.venv`), `torch==2.16.0+cpu`, `sentence-transformers==3.4.1`, `faiss-cpu==1.16.1`, `ranx==0.3.21`, `snowballstemmer==2.2.0`, Tesseract OCR `v5.4.0.20240606`, Node `v24.15.0`
- **Metric Cross-Validation:** `metrics.py` verified against `ranx 0.3.21` (`0.000000` abs diff on `P@1`, `P@5`, `R@5`, `R@10`, `HR@5`, `HR@10`, `MRR@10`, and `ndcg_burges@10`).

---

## 1. Controlled Retrieval Benchmark (BEIR NFCorpus `dev`, 324 queries, 3,633 isolated docs)

| System | Run ID | P@1 | P@5 | P@10 | R@5 | R@10 | Hit@5 | Hit@10 | MRR@10 | nDCG@5 | nDCG@10 | G2 R@10 | Top-5 Fails | Zero Hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global BM25 *(Phase 2, 3,643 chunks incl. 10 syn)* | `run_20261228_090232_fc8b86` | 0.3951 | 0.2698 | 0.2105 | 0.0808 | 0.1099 | 0.5617 | 0.6235 | 0.4680 | 0.2936 | 0.2673 | 0.2841 | 142 | 25 |
| A. BM25 Original *(isolated 3,633 docs)* | `run_20261228_094617_c67ab9` | 0.3951 | 0.2698 | 0.2105 | 0.0808 | 0.1099 | 0.5617 | 0.6235 | 0.4678 | 0.2936 | 0.2673 | 0.2841 | 142 | 25 |
| B. BM25 `clinical_combined` *(B+C+D tokenizer)* | `run_20261228_100452_c8c9dc` | 0.4105 | 0.2883 | 0.2299 | 0.0879 | 0.1296 | 0.5833 | 0.6636 | 0.4886 | 0.3154 | 0.2918 | 0.3052 | 135 | 20 |
| C. Dense FAISS (`all-MiniLM-L6-v2`, SW 256/192) | `run_20261228_095335_967243` | 0.4290 | 0.3000 | 0.2417 | 0.0986 | 0.1367 | 0.6019 | 0.6944 | 0.5080 | 0.3244 | 0.3018 | 0.3532 | 129 | 0 |
| **D. Hybrid RRF (`k=30, d=100`, Approved Default)** | `run_20261228_100705_31cfa9` | **0.4691** | 0.3241 | **0.2617** | 0.1046 | **0.1485** | 0.6451 | **0.7191** | 0.5507 | 0.3569 | 0.3328 | **0.3781** | 115 | **0** |
| E. Hybrid RRF + Cross-Encoder (`pool=10`, optional) | `run_20261228_102823_bf65c2` | **0.4691** | **0.3315** | **0.2617** | **0.1085** | **0.1485** | **0.6636** | **0.7191** | **0.5599** | **0.3627** | **0.3335** | **0.3781** | **109** | **0** |

*Reference:* NFCorpus `dev` averages `35.14` relevant documents per query (oracle `Recall@5 = 0.4351`, `Recall@10 = 0.6006`). Removing 10 synthetic chunks from BM25 changed top-10 order on `12/324` queries. `2,864 / 3,633 (78.83%)` abstracts exceeded `all-MiniLM-L6-v2`'s 256-token window, handled via sliding-window MaxSim pooling (`7,358` vectors).

### Statistical Significance (10,000-resample Paired Bootstrap on `nDCG@10`)
- `BM25 clinical_combined` vs `BM25 Original`: `+0.0245` (`[+0.0105, +0.0395]`, `p = 0.0004`, **significant**)
- `Hybrid RRF` vs `BM25 Original`: `+0.0655` (`p < 0.0001`, **significant**)
- `Hybrid RRF` vs `Dense FAISS`: `+0.0310` (`p < 0.0001`, **significant**)
- `Hybrid + Cross-Encoder (pool=10)` vs `Hybrid RRF`: `+0.0007` (`[-0.0075, +0.0086]`, `p = 0.872`, **not significant**; `MRR@10` `+0.0092`, `p = 0.4934`, **not significant**)

---

## 1B. Final Independent Held-Out Test Evaluation (BEIR NFCorpus `test`, 323 queries, Single Shot)

Full artifact: [final_test_evaluation.md](final_test_evaluation.md) · `final_test_evaluation.{json,csv}` · Run ID: `run_20261229_143058_36f82e` · Frozen Config SHA-256: `9e60e7500a7e6deab9ad75af4ba17141d1813becb727183f8589452d918f0eb9` · `ranx` max abs diff: **`0.000000`**.

Configuration frozen prior to reading `test`: BM25 `clinical_combined` (`okapi`, `k1=1.5`, `b=0.75`) + `all-MiniLM-L6-v2` FAISS (`7,358` sliding windows) + equal-weight RRF (`k=30`, `depth=100`), Cross-Encoder **disabled**, `top_k=10`. Zero parameter adjustments after seeing test results.

| Metric | Dev (`324q`, `31cfa9`) | Held-Out Test (`323q`, `36f82e`) | Abs Diff (Test − Dev) | Rel Change |
| --- | ---: | ---: | ---: | ---: |
| Precision@1 | 0.4691 | **0.4768** | +0.0076 | +1.63% |
| Precision@5 | 0.3241 | **0.3319** | +0.0078 | +2.41% |
| Precision@10 | **0.2617** | 0.2563 | -0.0054 | -2.06% |
| Recall@5 | 0.1046 | **0.1360** | +0.0314 | +30.00% |
| Recall@10 | 0.1485 | **0.1698** | +0.0213 | +14.35% |
| Hit Rate@5 | 0.6451 | **0.6625** | +0.0175 | +2.71% |
| Hit Rate@10 | 0.7191 | **0.7214** | +0.0022 | +0.31% |
| MRR@10 | 0.5507 | **0.5563** | +0.0056 | +1.01% |
| nDCG@5 | 0.3569 | **0.3860** | +0.0292 | +8.17% |
| nDCG@10 | 0.3328 | **0.3528** | +0.0200 | +6.00% |
| Grade-2 Micro Recall@10 | **0.3781** | 0.3333 | -0.0448 | -11.84% |
| Mean / P50 / P95 Latency | 35.09 / 33.33 / 53.44 ms | **31.74 / 30.68 / 42.28 ms** | -3.36 / -2.65 / -11.16 ms | -9.6% / -8.0% / -20.9% |

*Generalization note:* `test` oracle ceilings are slightly higher (`R@5 0.4624` vs `0.4351`; `R@10 0.6146` vs `0.6006`) and median relevant docs/query slightly lower (`16.0` vs `18.5`), partly contributing to the higher `Recall@K`. Top-5 failures: `109 / 323` (`33.7%`, dev `115 / 324 = 35.5%`); zero-hit queries: **`0`**. Grade-2 micro `R@10` dipped (`192/576 = 0.3333` vs dev `197/521 = 0.3781`), reported without post-hoc tuning.

---

## 2. Online Uncached Production Latency Benchmark (`top_k=10`, 30 warmed queries)

| Configuration | Pool | Mean BM25 | Mean Encode | Mean FAISS | Mean RRF | Mean Rerank | Mean Total | P50 Total | P95 Total | Meets `< 2s` P95? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `bm25_top10` | 0 | 8.6 ms | 0.0 ms | 0.0 ms | 0.0 ms | 0.0 ms | 8.7 ms | 7.8 ms | **15.6 ms** | Yes |
| `dense_top10` | 0 | 0.0 ms | 21.4 ms | 6.3 ms | 0.0 ms | 0.0 ms | 28.2 ms | 26.1 ms | **40.2 ms** | Yes |
| **`hybrid_rrf_d100_top10`** | 0 | 9.9 ms | 17.5 ms | 6.8 ms | 0.8 ms | 0.0 ms | 35.6 ms | 33.8 ms | **46.8 ms** | **Yes** |
| `hybrid_rerank_pool10_cp_b16` | 10 | 9.1 ms | 17.1 ms | 6.5 ms | 0.7 ms | 418.0 ms | 452.1 ms | 443.9 ms | 575.0 ms | Yes |
| `hybrid_rerank_pool20_cp_b16` | 20 | 11.0 ms | 19.5 ms | 7.4 ms | 0.9 ms | 789.5 ms | 829.0 ms | 822.5 ms | 1.01 s | Yes |
| `hybrid_rerank_pool30_cp_b32` | 30 | 11.4 ms | 20.1 ms | 6.6 ms | 0.9 ms | 1,258.4 ms | 1,298.1 ms | 1,253.9 ms | 1.67 s | Yes |
| `hybrid_rerank_pool50_cp_b32` | 50 | 10.6 ms | 20.5 ms | 6.7 ms | 1.1 ms | 2,121.0 ms | 2,160.7 ms | 2,137.6 ms | **2.57 s** | **No** |

*Engineering Decision:* Keep **Hybrid RRF (`k=30, d=100`)** as default (`46.8 ms` P95, `12.3×` faster than `pool=10` reranking) and expose Cross-Encoder reranking (`pool=10`) as an optional toggle.

---

## 3. RAG Question Answering Evaluation (Mode A: Evidence-Only Extractive)

> Authored synthetic fixtures are strictly separate from BEIR NFCorpus and are **not** independently human-validated clinical ground truth. `rag_eval_v1_frozen.json` (62q, SHA-256 `992190002bcb4f4f...`) was inspected after Phase 5, so Phase 6 v1 numbers are **regression analysis** only.

### 3.1 Controlled Evidence-Selection Ablation A–E (v1 Regression, `raw` sufficiency `0.45/0.30` + citation fix)

| Strategy | Task Comp | Cit. Prec. *(cited)* | Cit. Rec. *(cited)* | DF EM | DF F1 | Fails | Mean ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_overlap` | 0.7581 | **0.7325** | **0.9342** | 0.5333 | 0.0844 | 15 | 24.66 | 35.46 |
| `idf_weighted` | **0.7903** | 0.6667 | 0.9211 | **0.6667** | **0.0941** | **13** | 26.89 | 40.09 |
| **`bm25_sentence`** *(default)* | **0.7903** | 0.6667 | 0.9211 | **0.6667** | 0.0916 | **13** | 26.04 | **37.47** |
| `semantic_sentence` | 0.7742 | 0.4868 | 0.9123 | 0.6000 | 0.0664 | 14 | 237.28 | 772.08 |
| `hybrid_sentence` | **0.7903** | 0.5132 | 0.9211 | **0.6667** | 0.0767 | **13** | 237.84 | 789.84 |

### 3.2 Phase 5 vs Phase 6 Progression (v1 Frozen Regression Analysis, 62q)

| Metric | Phase 5 Run #1 (`46236e`) | Phase 5 Run #2 (`4a7f43`) | Phase 6.2 Final (`d63990`) |
| --- | ---: | ---: | ---: |
| Task Completion | 0.7097 (18 fails) | 0.7419 (16 fails) | **0.8226 (11 fails)** |
| Source Retrieval Hit Rate | 1.0000 | 1.0000 | 1.0000 |
| Citation Validity | 1.0000 | 1.0000 | 1.0000 |
| Citation Precision | 0.4702 *(ctx)* | 0.4702 *(ctx)* | **0.6667** *(cited)* |
| Citation Recall | 0.9605 *(ctx)* | 1.0000 *(ctx)* | 0.9342 *(cited)* |
| Direct Factual Contains EM | — | 0.5333 | **0.6667** |
| Correct / Incorrect Abstention | 0.9000 / 0.0526 | 0.8000 / 0.0263 | **1.0000** / 0.0526 |
| Document Trust | 0.4000 | 0.8000 | 0.8000 |
| Isolation Pass Rate *(0 leaks on all runs)* | 0.8889 | 0.7778 | 0.8889 |
| P95 Total Latency | — | 41.49 ms | 50.90 ms |

### 3.3 Unseen Clean Independent Validation (`rag_eval_v2_independent.json`, 24q, SHA-256 `db15010e7eddf6ec...`)

| Configuration | Run ID | Task Comp | Cit. Prec. | Cit. Rec. | DF EM | Corr. Abs. | Inc. Abs. | Trust | Iso | Fails | P95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference (`raw_overlap` + `raw`) | `rageval_20261228_111043_1644dc` | 0.6667 | 0.5139 | 0.8750 | 0.5000 | 0.3333 | 0.0833 | 1.0000 | 1.0000 | 8 | 43.08 |
| **Final (`bm25_sentence` + `informative_idf`)** | `rageval_20261228_111044_e14ca2` | **0.7500** | 0.4583 | 0.7917 | 0.5000 | **0.6667** | 0.1667 | **1.0000** | **1.0000** | **6** | 48.70 |

---

## 4. Persisted Regression Gating Summary (SQLite `regression_reports`)
- `reg_20261228_111300_11a2a8` — Phase 3 Isolated BM25 → Phase 4 Hybrid RRF: **`pass`** (`alerts=[]`)
- `reg_20261228_111300_e6bfc5` — Phase 4 Hybrid RRF → +Cross-Encoder `pool=10`: **`pass`** *(compared stored full-depth eval P95, not online top-10 benchmark)*
- `reg_20261228_111300_c86e56` — Phase 5 Run #2 → Phase 6.2 Final (v1): **`blocked`** (`Citation Recall degraded by -0.0658`, accurately flagged by the Phase 5 context-level → Phase 6 cited-marker definition shift)

## 5. System Verification & Frontend QA Telemetry (Phase 8)
- **Backend pytest:** `39 passed, 0 failed, 1 warning` (`66.77s`)
- **Frontend TypeScript strict:** `0` errors
- **Frontend Vitest:** `12 passed, 0 failed` (`7.33s`)
- **Vite production build:** succeeded (`11.80s`, `2,161` modules)
- **Playwright E2E (real FastAPI backend):** `8 passed, 0 failed` (`1.4m`)
- **Browser console errors / failed requests:** `0` / `0`
- **Responsive horizontal overflow (`1920×1080` through `360×800`):** `false` on all 7 viewports
- **Live Overview navigation timing (`1366×768`, warm local API):** `domContentLoadedMs = 86 ms`, `loadEventMs = 87 ms`, `jsHeapMb = 61 MB`

## 6. Charts & Raw Artifacts
- `reports/charts/retrieval_quality_comparison.png`
- `reports/charts/latency_comparison.png`
- `reports/charts/quality_vs_latency_tradeoff.png`
- `reports/charts/query_recovery_regressions.png`
- `reports/charts/candidate_pool_vs_ndcg.png`
- `reports/charts/rrf_configuration_comparison.png`
- `reports/phase4_final_comparison.{json,csv}`, `reports/phase4_latency_benchmark.{json,csv}`, `reports/phase6_ablation_summary.{json,md}`, `reports/phase6_failure_ledger.{json,md}`
