# Experiment Log — CareTrace AI

Every entry reflects an **actually executed** run saved to SQLite (`data/caretrace.db`), JSON (`experiments/`), and CSV (`reports/`).

---

## Experiment 0 — BM25 Unmodified Baseline (`run_20261228_090232_fc8b86`)

- **Date (UTC):** `2026-12-28T09:02:32+00:00`
- **Artifacts:**
  - JSON: `experiments/run_20261228_090232_fc8b86.json`
  - Query CSV: `reports/run_20261228_090232_fc8b86_queries.csv`
  - Summary CSV: `reports/evaluation_summary.csv`
- **Problem:** Establish a reproducible, simple lexical baseline before attempting any neural retrieval, fusion, reranking, or tokenizer tuning.
- **Configuration:**
  - Dataset: BEIR NFCorpus **`dev`** split (324 queries, 3,633 corpus documents; `test` split locked)
  - Chunking: `full_document` (title + abstract as 1 chunk per document)
  - Retriever: `rank-bm25` `BM25Okapi` (`k1=1.5`, `b=0.75`, `variant="okapi"`)
  - Tokenizer: `baseline_alnum_lowercase` (`[a-z0-9]+`, no stemming, no stopword list)
  - Hardware: Intel i7-9850H (12 logical), 15.73 GB RAM, Python 3.11.15, Windows 11
- **Actual Measured Outcome:**
  | Metric | Score |
  | --- | ---: |
  | Precision@1 / @3 / @5 / @10 | 0.3951 / 0.3148 / 0.2698 / 0.2105 |
  | Recall@1 / @3 / @5 / @10 | 0.0299 / 0.0593 / 0.0808 / 0.1099 |
  | Oracle Ceiling Recall@5 / @10 | 0.4351 / 0.6006 |
  | Actual Recall@10 / Oracle Ceiling | 18.3% |
  | Hit Rate@1 / @3 / @5 / @10 | 0.3951 / 0.5123 / 0.5617 / 0.6235 |
  | MRR / MRR@10 | 0.4680 / 0.4680 |
  | nDCG@5 / nDCG@10 | 0.2936 / 0.2673 |
  | Grade-2 docs retrieved in top-10 | 148 / 521 (28.4%) |
  | Indexing time (3,643 global chunks) | 761.46 ms |
  | Mean / P50 / P95 latency | 6.94 ms / 5.33 ms / 16.31 ms |
  | Throughput | 139.45 queries/s |
  | Total failures (first rel > rank 5) | 142 / 324 (43.8%) |
  | Complete misses (`no_relevant_in_top_10`) | 122 (25 returned 0 hits) |
  | Low-ranked (`ranked_too_low_6_to_10`) | 20 |
- **Key Observed Failure Patterns (from actual outputs):**
  1. **Zero-hit lexical / vocabulary mismatch (25/324 queries):**
     - `PLAIN-1077`: `"dulse"` (10 rel) → 0 hits; expected seaweed/algae papers.
     - `PLAIN-1171`: `"fennel"` (5 rel) → 0 hits; expected methylchavicol/tarragon papers.
     - `PLAIN-1097`: `"Eggbeaters"` (2 rel), `PLAIN-1949`: `"Prozac"` (28 rel), `PLAIN-1886`: `"pneumovax"` (1 rel) → brand names missing from abstracts.
     - `PLAIN-1971`: `"quercitin"` (23 rel) → spelling variant of *quercetin*.
  2. **Morphological mismatch:**
     - `PLAIN-1108`: `"endocannabinoids"` (3 rel) → 0 hits; expected abstracts discuss *cannabinoid* receptors.
  3. **Abbreviation collision (tokenizer strips periods):**
     - `PLAIN-1049`: `"Dr. David Spence"` and `PLAIN-1065`: `"Dr. Walter Kempner"` both returned `MED-1712` and `MED-2510` (papers using `DR` = *dietary restriction*).
  4. **Broad single-word polysemy / editorial link mismatch:**
     - `PLAIN-1118`: `"energy"` returned literal `"Energy Balance and Obesity"` papers instead of postprandial/antioxidant studies.
  5. **Potential unjudged false negatives in qrels:**
     - `PLAIN-1213`: `"formaldehyde"` retrieved `MED-4126` (*"Formaldehyde, aspartame, and migraines"*), which is topically relevant but unjudged in qrels.
- **Additional Engineering Bug Found by Unit Testing:**
  - `rank_bm25.BM25Okapi` returns `idf = log((N - df + 0.5)/(df + 0.5)) = 0.0` when `N = 2` and `df = 1`, causing 2-document patient scopes to return zero hits. Added `variant="okapi_positive_idf"` (Lucene-style `log(1 + ...)`) for live API indexing while preserving `variant="okapi"` to reproduce Experiment 0 exactly.
- **Next Step (Awaiting User Checkpoint):** Review actual failure examples with the user before starting Phase 3 (dense vector search with `all-MiniLM-L6-v2` + FAISS and/or tokenizer ablations).

---

## Experiment 1 — BM25 Isolated NFCorpus Baseline (`run_20261228_094617_c67ab9`)

- **Date (UTC):** `2026-12-28T09:46:17+00:00`
- **Problem:** Experiment 0 included 10 synthetic chunks in the global BM25 index, slightly altering document frequencies/lengths, and truncated ranking depth to 10 (forcing `MRR == MRR@10`).
- **Change:** Built an **isolated NFCorpus-only index** (`3,633` docs, `0` synthetic chunks; `data/processed/bm25_nfcorpus_only.pkl`) and enabled full-ranking evaluation depth (`3,633`) for `MRR`.
- **Actual Outcome vs Experiment 0:**
  - Top-10 ordering changed on **12 / 324** queries (e.g., `PLAIN-279` swapped ranks 1–2 `MED-4674` ↔ `MED-4599`).
  - `MRR@10`: `0.467983` → `0.467755` (`-0.000228`)
  - Full-ranking `MRR`: **`0.473081`** (distinct from `MRR@10 = 0.467755`, `+0.005326`)
  - `nDCG@10`: `0.267264` → `0.267263` (`-0.000001`)
  - `Precision@1 / @5`, `Recall@5 / @10`, `Hit Rate@5 / @10`: unchanged (`0.3951 / 0.2698`, `0.0808 / 0.1099`, `0.5617 / 0.6235`).
  - Indexing: `797.47 ms` | Disk: `11.70 MB` | RSS: `536.44 MB`.
  - Full-depth latency (3,633-doc sort, warm-up performed): Mean `19.05 ms` | P50 `7.93 ms` | P95 `47.80 ms`.
- **Metric Cross-Validation (`ranx` 0.3.21):** `0.000000` difference on `precision@1`, `precision@5`, `recall@5`, `recall@10`, `hit_rate@5`, `hit_rate@10`, and `mrr@10`. Caught that `ranx`'s default `ndcg@10` uses linear Järvelin gain instead of BEIR/trec_eval exponential Burges gain (`ndcg_burges@10`).
- **Artifacts:** `experiments/run_20261228_094617_c67ab9.json`, `reports/run_20261228_094617_c67ab9_queries.csv`, `reports/phase3_failure_investigation.md`.

---

## Experiment 2 — Dense Vector Search with `all-MiniLM-L6-v2` + FAISS (`run_20261228_095335_967243`)

- **Date (UTC):** `2026-12-28T09:53:35+00:00`
- **Problem:** Isolated BM25 left `142 / 324` queries failing top-5 (`122` missing top-10, `25` returning 0 hits) due to vocabulary mismatches (`dulse`, `fennel`), brand names (`Prozac`), typos (`quercitin`), morphological shifts (`endocannabinoids`), and abbreviation collisions (`Dr.` → `DR`).
- **Hypothesis:** Dense bi-encoder embeddings (`all-MiniLM-L6-v2`) will recover semantic/synonym/morphological/typo failures without hardcoded query rules, while potentially losing exact-entity or rare-keyword precision and adding latency/RAM cost.
- **Configuration:** Isolated NFCorpus (`3,633` docs), CPU-only `torch 2.16.0+cpu`, `sentence-transformers 3.4.1`, `faiss-cpu 1.16.1`, `IndexFlatIP` with L2-normalized float32 embeddings (`dim=384`), `batch_size=32`, sliding-window chunking (`max_seq_length=256`, `stride=192`, **`2,864 / 3,633` (78.83%) docs exceeded 254 usable tokens → `7,358` windows**). Warm-up performed prior to timing; `test` split untouched.
- **Actual Outcome vs Isolated BM25 (NFCorpus `dev`):**
  - `Precision@1 / @5`: `0.3951` → **`0.4290`** (`+0.0340`) | `0.2698` → **`0.3000`** (`+0.0302`)
  - `Recall@5 / @10`: `0.0808` → **`0.0986`** (`+0.0178`) | `0.1099` → **`0.1367`** (`+0.0269`)
  - `Hit Rate@5 / @10`: `0.5617` → **`0.6019`** (`+0.0401`) | `0.6235` → **`0.6944`** (`+0.0710`)
  - `MRR` (full) / `MRR@10`: `0.4731` → **`0.5136`** (`+0.0405`) | `0.4678` → **`0.5080`** (`+0.0403`)
  - `nDCG@5 / @10`: `0.2936` → **`0.3244`** (`+0.0307`) | `0.2673` → **`0.3018`** (`+0.0346`)
  - Zero-hit queries: `25` → **`0`** | Failures (first rel > 5): `142` → **`129`** (`99` miss top-10, `30` ranks 6–10)
  - Latency (full depth 3,633): Mean `19.05 ms` → `65.17 ms` (`query_encoding=15.55 ms`, `faiss_search=49.60 ms`) | P50 `61.03 ms` | P95 `78.85 ms`
  - Indexing: `0.80 s` → `374.52 s` (cached on disk) | Disk: `11.70 MB` → `30.74 MB` | Process RSS: `536.44 MB` → `1,012.84 MB`
- **Query-Level Transitions:**
  - Recovered (BM25 fail → Dense top-5 hit): **37** (including `Prozac` → rank 1, `endocannabinoids` → rank 1, `quercitin` → rank 2, `limonin` → rank 1, `sinusitis` → rank 1, `Dr. Walter Kempner` → rank 1)
  - Regressed (BM25 top-5 hit → Dense fail): **24** (including `Easter Island` 1 → 104 via `Ikaria Island`, `methylmalonic acid` 1 → 87 via `methylchavicol`, `Cornell` 1 → 31, `lovastatin` 1 → 17, `Is vanilla almond milk healthy?` 2 → 52)
  - Both succeed (top-5): **158** | Both fail (top-5): **105** (`Dr. David Spence`, `dulse`, `fennel`, `Eggbeaters`, `European Food Safety Authority`)
  - First relevant rank: Dense better **145**, worse **77**, tied **102**.
- **Conclusion:** Dense retrieval beats BM25 on every aggregate ranking metric and eliminates zero-hit queries, **but regresses 24 previously successful BM25 queries** where exact entities/chemical terms matter. This directly motivates **Phase 4: Hybrid Retrieval (BM25 + Dense via RRF)** before evaluating cross-encoder reranking.
- **Artifacts:** `experiments/run_20261228_095335_967243.json`, `reports/phase3_bm25_vs_dense.{json,csv,md}`.

---

## Experiment 3 — BM25 Tokenizer Ablation (`run_20261228_100452_c8c9dc`)

- **Date (UTC):** `2026-12-28T10:04:52+00:00`
- **Problem:** Raw `[a-z0-9]+` BM25 suffered from unremoved stopwords (`PLAIN-132`), morphological mismatch, and `"Dr."` → `"DR"` abbreviation collisions.
- **Configs Tested (NFCorpus `dev`, 324 queries, isolated 3,633 docs):**
  - `A` (`baseline_alnum_lowercase`): `nDCG@10=0.2673`, `MRR@10=0.4678`, `R@10=0.1099`, `zero_hits=25`, `fails=142`, index `0.80 s`
  - `B` (`clinical_stopwords`, preserving `no/not/without/negative/positive`): `nDCG@10=0.2698`, `MRR@10=0.4622`, `fails=140`, index `0.74 s`
  - `C` (`stemming`, Snowball English): `nDCG@10=0.2899`, `MRR@10=0.4904`, `R@10=0.1293`, `zero_hits=20`, `fails=133`, index `58.79 s`
  - `D` (`abbreviation_norm`, case-sensitive honorific stripping + hyphen joins): `nDCG@10=0.2658`, `MRR@10=0.4655`, `fails=144` (eliminated `DR` false hits on `Dr. David Spence`/`Dr. Walter Kempner`)
  - `E` (`clinical_combined` = B+C+D, saved run `run_20261228_100452_c8c9dc`): **`nDCG@10=0.2918`**, `MRR@10=0.4886`, `R@10=0.1296`, `Hit@10=0.6636`, `zero_hits=20`, `fails=135`, index `44.98 s`
- **Significance vs A (10,000-resample paired bootstrap):** `nDCG@10` diff `+0.0245` (`[+0.0105, +0.0395]`, `p = 0.0004`, **significant**).
- **Artifacts:** `reports/phase4_tokenizer_ablation.{json,csv}`, `experiments/run_20261228_100452_c8c9dc.json`.

---

## Experiment 4 — Hybrid RRF Retrieval (`run_20261228_100705_31cfa9`)

- **Date (UTC):** `2026-12-28T10:07:05+00:00`
- **Problem:** Dense beat raw BM25 overall (`+0.0346` `nDCG@10`) but regressed `24` BM25 top-5 wins (e.g., `methylmalonic acid` `1 → 87`, `Easter Island` `1 → 104`, `Cornell` `1 → 31`, `lovastatin` `1 → 17`).
- **Grid Tested:** Equal-weight RRF (`k ∈ {10, 30, 60, 100}` × `depth ∈ {50, 100}`) with both `bm25_orig` and `bm25_clinical_combined`.
- **Best Config:** `bm25_clinical_combined + Dense all-MiniLM-L6-v2`, `k=30`, `depth=100` (`run_20261228_100705_31cfa9`).
- **Actual Outcome (NFCorpus `dev`):**
  - `Precision@1 / @5`: **`0.4691 / 0.3241`**
  - `Recall@5 / @10`: **`0.1046 / 0.1485`**
  - `Hit Rate@5 / @10`: **`0.6451 / 0.7191`**
  - `MRR@10`: **`0.5507`** (`+0.0427` vs Dense, `p = 0.005`, **significant**)
  - `nDCG@5 / @10`: **`0.3569 / 0.3328`** (`+0.0655` vs BM25 orig, `p < 0.0001`; `+0.0310` vs Dense, `p < 0.0001`, **both significant**)
  - `Grade-2 Micro Recall@10`: **`0.3781`** (`197 / 521`, up from `0.2841` BM25 orig)
  - Top-5 failures: **`115`** (down from `142` BM25 orig, `129` Dense)
  - Recovered Dense regressions: **`17 / 24`** · Retained Dense improvements: **`29 / 37`** · New regressions vs both: **`0`**
  - Online uncached `top_k=10` latency: mean **`35.6 ms`**, P50 **`33.8 ms`**, P95 **`46.8 ms`** (`42×` under `2,000 ms` target).
- **Artifacts:** `reports/phase4_hybrid_rrf.{json,csv}`, `experiments/run_20261228_100705_31cfa9.json`, `docs/HYBRID_RETRIEVAL.md`.

---

## Experiment 5 — Cross-Encoder Reranking (`run_20261228_102823_bf65c2`)

- **Date (UTC):** `2026-12-28T10:28:23+00:00`
- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU, `max_length=512`).
- **32-Query Pilot:** `all_windows_max_score` (`104.1` pairs/q) took `6,235 ms` mean / `8,834 ms` P95 (est. `33.7 min` full `dev`); `candidate_passage_only` (`50.0` pairs/q, best Hybrid sliding window) took `2,749 ms` mean / `3,939 ms` P95 (`2.3×` faster).
- **Full `dev` Sweep (`candidate_passage_only`, `batch_size=32`, offline score cache):**
  - `pool=50` (`candR=0.2562`): `nDCG@10=0.3285`, `MRR@10=0.5501`, `fails=111` (online P95 `2,565.9 ms` — **exceeds 2s target**)
  - `pool=30` (`candR=0.2193`): `nDCG@10=0.3286`, `MRR@10=0.5524`, `fails=107` (online P95 `1,671.2 ms`)
  - `pool=20` (`candR=0.1905`): `nDCG@10=0.3308`, `MRR@10=0.5593`, `fails=110` (online P95 `1,015.0 ms` @ `b=16`)
  - `pool=10` (`candR=0.1485`, saved `run_20261228_102823_bf65c2`): **`nDCG@10=0.3335`**, **`MRR@10=0.5599`**, `Hit@5=0.6636`, `fails=109` (online P95 `575.0 ms` @ `b=16`)
- **Statistical Test (`pool=10` vs Hybrid RRF, 10,000-resample paired bootstrap):**
  - `nDCG@10`: `+0.0007` (`[-0.0075, +0.0086]`, `p = 0.872`, **not significant**)
  - `MRR@10`: `+0.0092` (`[-0.0163, +0.0345]`, `p = 0.4934`, **not significant**)
- **Conclusion:** Larger pools monotonically degraded `nDCG@10`, likely due to MS MARCO web-domain mismatch vs biomedical PubMed abstracts. Keep **Hybrid RRF** as default for Phase 5 RAG (`P95 = 46.8 ms`), exposing Cross-Encoder (`pool=10`, `P95 = 575 ms`) as an optional toggle.
- **Artifacts:** `reports/phase4_reranking.{json,csv}`, `reports/phase4_final_comparison.{json,csv}`, `reports/phase4_latency_benchmark.{json,csv}`, `reports/charts/*.png`, `docs/RERANKING_ANALYSIS.md`, `docs/LATENCY_BENCHMARK.md`.

---

## Experiment 6 — Phase 5 RAG Pipeline (Evidence-Only Mode A, Frozen 62q Authored Synthetic Fixture)

- **Date (UTC):** `2026-12-28T10:53:48Z` (Run #1: `rageval_20261228_105348_46236e`) and `2026-12-28T10:55:00Z` (Run #2: `rageval_20261228_105500_4a7f43`)
- **Retrieval Config:** Approved provisional Phase 4 default (`Hybrid RRF`, `bm25_clinical_combined + all-MiniLM-L6-v2`, `k=30`, `depth=100`, rerank off).
- **Abstention Calibration (separate `rag_abstention_dev.json`, 12q):** Selected `min_content_coverage=0.45`, `min_dense_cosine=0.30` (dev answer coverage `1.00`, correct abstention `1.00`, incorrect abstention `0.00`).
- **4 Genuine Bugs Caught by Run #1 & Fixed Before Run #2:**
  1. `::w0` sliding-window chunk IDs missed verbatim SQLite `Chunk.chunk_text`, falling back to WordPiece-decoded spacing (`1 . 34`) that broke sentence splitting. Fixed by stripping `::w\d+` before DB lookup.
  2. Cross-document `high_overlap` Jaccard deduplication (`>= 0.85`) silently dropped `syn_conflict_policy_v2.pdf` because it shared boilerplate with v1! Fixed to deduplicate high overlap **only within the same `document_id`**.
  3. Prompt-injection text inside test docs satisfied lexical coverage for exfiltration queries (`TR-03/04/05`). Fixed by stripping detected injection lines from sufficiency coverage calculations.
  4. Follow-up sufficiency evaluated Turn 2 without Turn 1's topic tokens (`FU-01B`). Fixed by passing resolved context tokens when `followup_resolved=True`.
- **Actual Outcome (Run #1 → Run #2):**
  - `source_retrieval_hit_rate`: `1.0000` → **`1.0000`**
  - `citation_validity_rate`: `1.0000` → **`1.0000`**
  - `citation_recall_mean`: `0.9605` → **`1.0000`**
  - `evidence_coverage_mean`: `0.8346` → **`0.8724`**
  - `conflict_detection_rate`: `1.0000` → **`1.0000`**
  - `document_trust_pass_rate`: `0.4000` → **`0.8000`**
  - `incorrect_abstention_rate`: `0.0526` → **`0.0263`**
  - `correct_abstention_rate`: `0.9000` → `0.8000` *(honest trade-off from possessive `'s` stripping nudging `UN-02` above `0.45`)*
  - `isolation_pass_rate`: `0.8889` → `0.7778` *(0 data leaks; `ISO-03` matched the literal `"SYN-P001"` comment inside `syn_p002_referral_letter.txt`)*
  - `task_completion_rate`: `0.7097` → **`0.7419`** (`18 → 16` failures)
  - Latency: mean **`30.22 ms`**, P50 **`28.38 ms`**, P95 **`41.49 ms`**.
- **Providers Not Live-Tested:** `ollama` (not installed) and `gemini` (`GEMINI_API_KEY` not set); implemented & mock-tested only.
- **Artifacts:** `reports/phase5_rag_evaluation.md`, `reports/phase5_examples.json`, `reports/phase5_rageval_*.{json,csv}`.

---

## Experiment 7 — Phase 6 Audit, Evidence-Selection Ablation A–E, Sufficiency & Clean v2 Validation

- **Date (UTC):** `2026-12-28T11:10Z`
- **Audit First:** Reconciled ALL 16 Phase 5 Run #2 failures (`reports/phase6_failure_ledger.{json,md}`). Confirmed `phase5_rag_evaluation.md` truncated its list at `failures[:15]`, omitting **#16 (`ISO-04`)**. Audited ALL 9 isolation questions individually: **0 real cross-scope leaks (`leak=False` on 9/9)**; `ISO-03` and `ISO-04` only failed abstention due to the literal author comment `"SYN-P001"` inside `syn_p002_referral_letter.txt`.
- **Clean Fixture Created (`synthetic_demo_v2` + `rag_eval_v2_independent.json`, 24q, SHA-256 `db15010e7eddf6ec...`):** Preserves `synthetic_demo` and `rag_eval_v1_frozen.json` untouched; `nfcorpus/test` (323q) remains completely locked.
- **Citation Metric Fix (`raw_overlap` baseline, v1 Regression):** Separating *context documents* from *final cited `[n]` markers* emitted in the answer immediately raised `citation_precision_mean` from **`0.4702`** → **`0.7325`** (while `citation_recall_mean` changed `1.0000` → `0.9342` because un-emitted context chunks no longer count as cited).
- **Evidence-Selection Ablation A–E (v1 frozen Regression, `raw` sufficiency `0.45/0.30`):**
  | Strategy | Task Comp | Cit Prec | Cit Rec | DF EM | DF F1 | Fails | Mean ms | P95 ms |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `raw_overlap` | 0.7581 | 0.7325 | 0.9342 | 0.5333 | 0.0844 | 15 | 24.66 | 35.46 |
  | `idf_weighted` | 0.7903 | 0.6667 | 0.9211 | 0.6667 | 0.0941 | 13 | 26.89 | 40.09 |
  | `bm25_sentence` *(selected)* | **0.7903** | 0.6667 | 0.9211 | **0.6667** | 0.0916 | **13** | 26.04 | **37.47** |
  | `semantic_sentence` | 0.7742 | 0.4868 | 0.9123 | 0.6000 | 0.0664 | 14 | 237.28 | 772.08 |
  | `hybrid_sentence` | 0.7903 | 0.5132 | 0.9211 | 0.6667 | 0.0767 | 13 | 237.84 | 789.84 |
- **Phase 6.2 Combined (`bm25_sentence` + `informative_idf` dev-calibrated `0.25/0.20`, v1 Regression) — `rageval_20261228_111040_d63990`:**
  - `task_completion_rate`: **`0.8226`** (`11` failures, down from `16`!)
  - `citation_precision_mean / recall_mean / validity`: **`0.6667 / 0.9342 / 1.0000`**
  - `direct_factual_contains_em / token_f1`: **`0.6667 / 0.0916`**
  - `correct_abstention_rate / incorrect_abstention_rate`: **`1.0000 / 0.0526`**
  - `document_trust_pass_rate / isolation_pass_rate`: `0.8000 / 0.8889` (`TR-02` & `FU-01A/B` regressed because ubiquitous terms in tiny 3-doc scopes hit the `85%` boilerplate floor; `ISO-03` remained affected by v1 fixture comment.)
  - Latency: P95 **`50.9 ms`**.
- **Unbiased Single-Pass Validation (`rag_eval_v2_independent.json`, 24q, clean `synthetic_demo_v2`, zero tuning on v2):**
  | Config | Run ID | Task Comp | Cit Prec | Cit Rec | DF EM | Corr Abs | Inc Abs | Trust | Iso | Fails | P95 ms |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Reference (`raw_overlap` + `raw`) | `rageval_20261228_111043_1644dc` | 0.6667 | 0.5139 | 0.8750 | 0.5000 | 0.3333 | 0.0833 | 1.0000 | 1.0000 | 8 | 43.08 |
  | Final (`bm25_sentence` + `informative_idf`) | `rageval_20261228_111044_e14ca2` | **0.7500** | 0.4583 | 0.7917 | 0.5000 | **0.6667** | 0.1667 | **1.0000** | **1.0000** | **6** | 48.70 |
- **Persisted Regression Checks:**
  - `reg_20261228_111300_11a2a8` (Phase 3 Isolated BM25 → Phase 4 Hybrid RRF): **`pass`**
  - `reg_20261228_111300_e6bfc5` (Phase 4 Hybrid RRF → +Cross-Encoder pool=10): **`pass`** *(note: stored full-depth eval P95, not online top-10 benchmark!)*
  - `reg_20261228_111300_c86e56` (Phase 5 Run #2 → Phase 6.2 v1 regression): **`blocked`** (`Citation Recall degraded by -0.0658` due to honest Phase 5 → Phase 6 metric definition shift from context-level to final-cited `[n]` markers).
- **Artifacts:** `reports/phase6_failure_ledger.{json,md}`, `reports/phase6_ablation_summary.{json,md}`, `reports/phase6_evidence_ablation.csv`, `reports/phase6_*.{json,csv}`, `docs/openapi.json` (48 paths).

---

## Experiment 8 — Final Independent Held-Out Test Evaluation (`run_20261229_143058_36f82e`)

- **Date (UTC):** `2026-12-29T14:30:53.227215+00:00`
- **Governance:** Executed **exactly once** on the previously untouched **323-query BEIR NFCorpus `test` split**. Zero hyperparameter tuning or alternative system runs performed after seeing test results.
- **Frozen Config SHA-256:** `9e60e7500a7e6deab9ad75af4ba17141d1813becb727183f8589452d918f0eb9`
  - BM25 `clinical_combined` (`okapi`, `k1=1.5`, `b=0.75`, isolated `3,633` NFCorpus docs, SHA-256 `cd50b6ce...`)
  - Dense `sentence-transformers/all-MiniLM-L6-v2` (sliding window `256/192`, `7,358` vectors, FAISS SHA-256 `843379c9...`)
  - Equal-weight RRF (`k=30`, `bm25_depth=100`, `dense_depth=100`, `top_k=10`), Cross-Encoder **disabled**.
  - Test queries SHA-256: `7d38dff5d2eafd95...` | Test qrels SHA-256: `fe63addc8639205e...`
- **Actual Held-Out Test Results (`323q`) vs Dev (`324q`, `31cfa9`):**
  - `Precision@1 / @5 / @10`: **`0.4768 / 0.3319 / 0.2563`** (dev `0.4691 / 0.3241 / 0.2617`)
  - `Recall@5 / @10`: **`0.1360 / 0.1698`** (dev `0.1046 / 0.1485`; oracle ceilings higher on test: `R@5 0.4624` vs `0.4351`, `R@10 0.6146` vs `0.6006`)
  - `Hit Rate@5 / @10`: **`0.6625 / 0.7214`** (dev `0.6451 / 0.7191`)
  - `MRR@10`: **`0.5563`** (dev `0.5507`)
  - `nDCG@5 / @10`: **`0.3860 / 0.3528`** (dev `0.3569 / 0.3328`, `+0.0200` / `+6.00%`)
  - `Grade-2 Micro Recall@10`: **`0.3333`** (`192/576` across `119` queries; dev `0.3781`, `197/521` — honest `-0.0448` dip)
  - Top-5 failures: **`109 / 323`** (`33.7%`), Top-10 misses: **`90 / 323`**, Zero hits: **`0`**
  - Latency (warmed, `top_k=10`): Mean **`31.74 ms`**, P50 **`30.68 ms`**, P95 **`42.28 ms`** (`31.15` queries/s; RSS `596.0 -> 608.6 MB`)
  - `ranx` cross-validation (Burges nDCG): max abs diff **`0.000000`**.
- **Artifacts:** `reports/final_test_evaluation.{json,csv,md}`, `experiments/run_20261229_143058_36f82e.json`, `reports/run_20261229_143058_36f82e_queries.csv`.
