# Engineering Decisions Log — CareTrace AI

## ADR-001: Python 3.11.15 Isolated Virtual Environment (Phase 1)
- **Context:** Default system Python on this host is `3.14.4`, while an existing conda environment contains Python `3.11.15`.
- **Decision:** Create a project-local `.venv` from Python `3.11.15` rather than installing into global site-packages or Python 3.14.
- **Reason:** Mature Windows wheel availability for `faiss-cpu`, `torch`, `sentence-transformers`, and `ranx`/`numba`, with full isolation from existing conda projects.

## ADR-002: Strict Separation of NFCorpus Benchmark vs Synthetic Fixtures (Phase 1 & 3)
- **Context:** Phase 2 global BM25 index mixed `10` synthetic demonstration chunks with `3,633` NFCorpus abstracts (`3,643` total chunks).
- **Decision:** Keep all benchmark evaluations strictly on an **isolated NFCorpus-only index** (`3,633` documents, `0` synthetic chunks).
- **Measured Impact:** Removing the 10 synthetic chunks changed the top-10 ordering of **12 / 324 queries** (`PLAIN-279` swapped ranks 1–2, shifting `MRR@10` from `0.467983` → `0.467755`, `nDCG@10` `-0.000001`).

## ADR-003: Lucene-Style Positive IDF Option for Tiny Patient Scopes (Phase 2)
- **Context:** Unit testing caught that `rank_bm25.BM25Okapi` produces `idf = log((N - df + 0.5) / (df + 0.5)) = 0.0` when `N = 2` and `df = 1`, returning zero results in a 2-document patient scope.
- **Decision:** Preserve `variant="okapi"` for exact baseline reproducibility; use `variant="okapi_positive_idf"` (`log(1 + (N - df + 0.5) / (df + 0.5))`) for the live API so single-term matches work on tiny collections without adding non-zero scores to non-matching docs (unlike `BM25Plus`).

## ADR-004: CPU-Only PyTorch + Lightweight MiniLM Model (Phase 3)
- **Context:** Host had ~2.5–3.7 GB free RAM during development and no requirement for GPU downloads.
- **Decision:** Install `torch==2.16.0+cpu` (~132 MB wheel) instead of CUDA PyTorch (>2 GB), and use `sentence-transformers/all-MiniLM-L6-v2` (384-dim, 256-token limit) with `batch_size=32`.

## ADR-005: Sliding-Window Encoding Instead of Silent Truncation (Phase 3)
- **Context:** Checking token lengths without truncation showed **2,864 / 3,633 (78.83%)** of NFCorpus documents exceed `all-MiniLM-L6-v2`'s 256-token window (mean `355.48`, P95 `556`, max `2,375` tokens).
- **Decision:** Split overflowing documents into overlapping token windows (`usable_len=254`, `stride=192`), producing **7,358** L2-normalized vectors in FAISS `IndexFlatIP`, deduplicated at query time by `document_id` (MaxSim passage pooling).
- **Trade-off:** Prevents losing Conclusions/Results sections of 78.8% of abstracts, at the cost of ~2× index build time (`374.5 s` on CPU, cached on disk) and ~2× vector count (`30.74 MB` on disk).

## ADR-006: Full-Ranking MRR Distinct from MRR@10 (Phase 3)
- **Context:** Phase 2 passed `top_k=10` to `evaluate_query`, making `MRR` identical to `MRR@10`.
- **Decision:** Retrieve full corpus depth (`3,633` unique docs) inside benchmark evaluation runs so `mrr` reflects complete ranking while `@1/@3/@5/@10` reflect top prefixes. Verified difference: BM25 `MRR = 0.4731` vs `MRR@10 = 0.4678`; Dense `MRR = 0.5136` vs `MRR@10 = 0.5080`.
- **Caveat:** Full-depth evaluation inflates `mean_faiss_search_ms` (`49.60 ms`) compared to production `top_k=10` lookups because FAISS must sort and deduplicate all `7,358` windows per query.

## ADR-007: Matching Exponential Gain Convention in `ranx` Cross-Validation (Phase 3)
- **Context:** Cross-validating `metrics.py` against `ranx` revealed `ranx`'s default `ndcg@k` uses **linear Järvelin gain** (`rel / log2(i + 1)`), whereas BEIR / `trec_eval` (and CareTrace's `metrics.py`) use **exponential Burges gain** (`(2^rel - 1) / log2(i + 1)`).
- **Decision:** Validate against `ranx`'s `ndcg_burges@k` and explicitly document the gain convention in `docs/EVALUATION.md`.

## ADR-008: Strict Pre-Ranking Scope Isolation (Phase 2 & 3)
- **Context:** Queries scoped to one fictional patient (`SYN-P001`) or collection (`nfcorpus`) must never leak records from another.
- **Decision:** BM25 filters candidate indices before top-K sorting; FAISS applies `faiss.SearchParameters(sel=faiss.IDSelectorBatch(id_arr))` during search.

## ADR-009: Equal-Weight RRF Without Raw Score Addition (Phase 4)
- **Context:** BM25 scores (`0` to `~25+`) and cosine similarities (`-1` to `1`) have incompatible scales and distributions.
- **Decision:** Use rank-based Reciprocal Rank Fusion (`1 / (k + rank)`, 1-based) with deterministic `(-rrf_score, document_id)` tie-breaking. `k=30, depth=100` with `bm25_clinical_combined + all-MiniLM-L6-v2` beat both baselines significantly (`+0.0655` vs BM25 orig, `+0.0310` vs Dense, `p < 0.0001`).

## ADR-010: Keep Hybrid RRF as Default Over Cross-Encoder Reranking (Phase 4)
- **Context:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`pool=10`) achieved only `+0.0007` `nDCG@10` (`p = 0.872`, CI crosses zero) and `+0.0092` `MRR@10` (`p = 0.4934`) while raising online P95 latency `12.3×` (`46.8 ms` → `575.0 ms`). Larger pools (`20/30/50`) monotonically *degraded* `nDCG@10`.
- **Decision:** Select **Hybrid RRF (`bm25_clinical_combined + all-MiniLM-L6-v2`, `k=30`, `depth=100`)** as the provisional Phase 5 RAG default; retain Cross-Encoder (`pool=10`) as an optional toggle.

## ADR-011: Separate Benchmark vs User-Document Index Namespaces (Phase 4)
- **Context:** Uploaded/synthetic documents must support incremental dense+lexical indexing without contaminating NFCorpus benchmark stats or rebuilding 7,358 NFCorpus vectors on every upload.
- **Decision:** `UnifiedIndexManager` stores `nfcorpus` read-only under `data/processed/` and `user_docs` separately under `data/processed/user_docs/` with atomic `index_version.json` crash-recovery markers (`state="building"` → reconcile from SQLite on startup).

## ADR-012: Same-Document-Only Overlap Deduplication in RAG Context (Phase 5)
- **Context:** Phase 5 Run #1 revealed that cross-document Jaccard overlap (`>= 0.85`) silently excluded `syn_conflict_policy_v2.pdf` because it shared boilerplate text with `v1` (differing in `5` vs `10` days and `60` vs `90` days).
- **Decision:** Restrict near-duplicate overlap deduplication strictly to chunks sharing the **same `document_id`**. Exact-text duplicates remain deduplicated across all docs.

## ADR-013: Original SQLite Chunk Lookup Over WordPiece Window Strings (Phase 5)
- **Context:** Dense sliding-window records decoded via BERT WordPiece inserted spaces around punctuation (`1 . 34`), breaking extractive sentence splitting and citation readability.
- **Decision:** Strip `::w\d+` suffixes when resolving candidate chunk IDs against SQLite `Chunk.chunk_text`, preserving pristine verbatim document text for both citations and extractive answers.

## ADR-014: Separate Citation Integrity from Claim Support (Phase 5)
- **Context:** A valid `[1]` document citation proves provenance existence, NOT semantic entailment of an LLM paraphrase.
- **Decision:** Emit `all_citations_valid` independently from `claim_support_status` (`verbatim_extractive` vs `lexical_overlap_supported` heuristic vs `needs_human_review`).

## ADR-015: Deterministic Authorization & External Consent Outside LLMs (Phase 5)
- **Context:** Relying on LLM prompts for patient/collection/session isolation or consent is unsafe.
- **Decision:** Enforce `collection_id`, `patient_scope`, `owner_scope`, TTL expiration, and `external_provider_consent` deterministically in Python/SQLite prior to retrieval, generation, context inspection, and citation verification.

## ADR-016: Separate Context Documents from Final Cited `[n]` Markers (Phase 6)
- **Context:** Phase 5 reported `citation_precision_mean = 0.4702` because `rag_eval.py` treated every chunk placed in context as "cited", even when the extractive answer only emitted `[1]`.
- **Decision:** Emit `citations` strictly for markers actually appearing in `answer_text` while keeping the full assembled context in `context_citations`. Isolating this single change jumped v1 `citation_precision_mean` from `0.4702` → `0.7325` (`citation_recall_mean` `1.0000` → `0.9342`).

## ADR-017: Choose Lexical `bm25_sentence` Over Embedding Sentence Reranking (Phase 6)
- **Context:** Controlled ablation A–E on v1 frozen compared `raw_overlap`, `idf_weighted`, `bm25_sentence`, `semantic_sentence`, and `hybrid_sentence`.
- **Decision:** Default Mode A to `bm25_sentence` (`task_completion=0.7903`, `DF EM=0.6667`, `citP=0.6667`, `P95=37.47 ms`). Embedding-based `semantic_sentence` (`772.1 ms`) and `hybrid_sentence` (`789.8 ms`) were **~20× slower** with lower citation precision (`0.4868` / `0.5132`).

## ADR-018: Deterministic Query-Side Override Guard & Clean Fixture v2 (Phase 6)
- **Context:** Document-side injection stripping alone could not block `TR-04` because the query referenced policy ID `"SYN-DOC-2026-01"` present in the safe header; meanwhile `ISO-03`/`ISO-04` hit a literal `"SYN-P001"` author comment inside `syn_p002_referral_letter.txt`.
- **Decision:** Block imperative prompt-exfiltration/authorization-bypass queries deterministically before retrieval without affecting benign policy questions; preserve v1 fixtures untouched and add clean `synthetic_demo_v2` + unseen `rag_eval_v2_independent.json` (which scored `1.0000` isolation and `1.0000` trust on single-pass validation).

## ADR-019: Hard Release Block on Any Confirmed Leak & Safe Default Exports (Phase 6)
- **Context:** Regression monitoring must never allow aggregate metric gains to mask unauthorized data exposure or share raw patient/document text accidentally.
- **Decision:** Force `release_decision = "blocked"` whenever `unauthorized_leak_detected` is True; omit raw document/answer bodies by default on `GET /reports/export` (`include_evidence=false`).
