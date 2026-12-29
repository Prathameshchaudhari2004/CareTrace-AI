# CareTrace AI — Interview Preparation Guide

> Everything in this guide is grounded strictly in the actual CareTrace AI codebase, executed experiments, and observed failure logs. Keep the educational prototype boundary clear in interviews: **not clinically validated**, **not HIPAA compliant**, **zero real patient data**, and **retrieval metrics are not medical diagnosis accuracy**.

---

## 1. 60-Second Project Introduction

> "I built **CareTrace AI**, an end-to-end healthcare document intelligence and retrieval evaluation platform. Healthcare operations teams search across discharge summaries, lab reports, prescriptions, and policies where pure keyword search misses synonyms and typos, while pure semantic search can drift on exact medical terms or chemical names.
>
> Instead of stopping at a basic RAG demo, I treated retrieval as a measurable engineering problem. I built a FastAPI and React/TypeScript platform with document ingestion and Tesseract OCR, isolated BM25, FAISS dense search, equal-weight Reciprocal Rank Fusion, and optional Cross-Encoder reranking, all evaluated on BEIR NFCorpus using `ranx`-validated metrics.
>
> On the untouched 323-query held-out test set, the frozen Hybrid RRF pipeline achieved `nDCG@10 = 0.3528`, `MRR@10 = 0.5563`, and `42.28 ms` P95 latency on CPU — skipping Cross-Encoder reranking because paired bootstrap testing showed only `+0.0007 nDCG@10` (`p = 0.872`) at `12.3x` higher latency. On top of retrieval, I added an evidence-only extractive RAG mode with token-budgeted context tracking, inline citation verification, conflict detection, failure triage, and automated regression gating."

---

## 2. 2-Minute Technical Explanation

1. **Problem & Data Hygiene:** Public biomedical retrieval (`BEIR NFCorpus`: `3,633` abstracts, `324` dev queries, `323` held-out test queries) is strictly isolated from synthetic clinical fixtures (`data/synthetic/`) and authored RAG fixtures (`rag_eval_v1_frozen.json`, `rag_eval_v2_independent.json`). All experiments ran on `dev`; `test` was executed exactly once after freezing the configuration hash.
2. **Ingestion & Chunking:** FastAPI accepts PDF, scanned PDF, TXT, CSV, PNG, and JPG up to `25 MB`, computes SHA-256 hashes per collection for deduplication, extracts native text via PyMuPDF, and falls back to Tesseract OCR `v5.4.0` on scanned/image documents. Supports `full_document`, `fixed`, and `recursive` chunking without silent truncation.
3. **Retrieval Progression (measured on `dev`, `324q`):**
   - Original BM25 (`baseline_alnum_lowercase`): `nDCG@10 = 0.2673`, `MRR@10 = 0.4678`, `25` zero-hit queries, `15.6 ms` online P95.
   - Clinical BM25 tokenizer (`clinical_combined`: negation-preserving stopwords + Snowball stemming + case-sensitive honorific stripping): `nDCG@10 = 0.2918` (`+0.0245`, `p = 0.0004`).
   - Dense FAISS (`all-MiniLM-L6-v2`, `256/192` sliding windows → `7,358` vectors): `nDCG@10 = 0.3018`, `0` zero-hits, **but regressed 24 BM25 top-5 wins** (`methylmalonic acid`: `1 -> 87`).
   - Equal-weight Hybrid RRF (`k=30, d=100`): `nDCG@10 = 0.3328` (`+0.0655` vs BM25 orig, `+0.0310` vs Dense, both `p < 0.0001`), recovered `17/24` Dense regressions with `0` dual-success regressions, `46.8 ms` online P95.
   - Optional Cross-Encoder (`ms-marco-MiniLM-L-6-v2`, `pool=10`): `nDCG@10 = 0.3335` (`+0.0007`, `p = 0.872`, **not significant**) at `575 ms` P95 (`12.3x` slower) → left **optional**.
4. **Held-Out Test Result (`323q`, frozen, single shot):** `nDCG@10 = 0.3528`, `MRR@10 = 0.5563`, `P@1 = 0.4768`, `Hit@10 = 0.7214`, `0` zero-hits, `42.28 ms` P95 (`ranx` max diff `0.000000`). Grade-2 micro `R@10` dipped from `0.3781` to `0.3333` (`192/576` vs `197/521`).
5. **RAG, Verification & Governance:** Default Mode A (`extractive`) needs no API key. `Ollama` and `Gemini` adapters exist behind explicit consent gates (mock-tested only). Every request records context selection/exclusions, checks citation existence/scope/deletion/quote match separately from claim support, scans for prompt injection, and separates `auto_category` from human failure reviews. A 12-threshold regression gate returns `pass`, `warning`, `blocked`, or `insufficient_evidence` (confirmed leaks always block).

---

## 3. System Architecture Explanation

- **Frontend (`frontend/`):** React 18, TypeScript strict, Vite, Tailwind CSS, TanStack Query, Recharts, Radix UI, React Router. 9 lazy-loaded workspaces (`Overview`, `Documents`, `Retrieval Playground`, `Ask CareTrace`, `Evaluation Lab`, `Experiments`, `Failure Analysis`, `Regression Reports`, `Settings`) + `Ctrl+K` command palette.
- **API Layer (`backend/app/api/`):** `48` FastAPI OpenAPI paths (`routes.py`, `rag_routes.py`, `platform_routes.py`), including SSE streaming (`/rag/ask/stream`) and traversal-safe scoped previews (`GET /documents/{doc_id}/file` with `X-Content-Type-Options: nosniff`).
- **Core Services:**
  - `ingestion/`: validation, SHA-256 dedupe, PyMuPDF, Tesseract OCR fallback.
  - `retrieval/`: `tokenizers.py`, `bm25.py`, `dense.py`, `hybrid.py`, `reranker.py`, `index_manager.py` (keeps `nfcorpus` isolated from `user_docs`), `regression.py`.
  - `generation/`: `pipeline.py`, `providers.py`, `context.py`, `citations.py`, `sessions.py`, `extraction.py`, `conflicts.py`, `sufficiency.py`, `evidence_selector.py`.
  - `evaluation/`: `metrics.py`, `runner.py`, `rag_eval.py`.
  - `services/platform.py`: dashboard analytics, failure review audit trail, compatible experiment comparison.
- **Storage:** SQLite (`WAL` mode, `17` tables), disk-persisted BM25 pickle + FAISS `IndexFlatIP` + NumPy embeddings + JSON metadata, reproducible exports in `experiments/` and `reports/`.

---

## 4. BM25 vs Dense vs Hybrid Retrieval

| Dimension | BM25 (`rank-bm25`) | Dense (`all-MiniLM-L6-v2` + FAISS) | Hybrid RRF (`k=30, d=100`) |
| --- | --- | --- | --- |
| How it matches | Exact tokenized terms + TF saturation + IDF weighting | Cosine similarity of L2-normalized 384-dim embeddings | Rank-based fusion: `sum(1 / (k + rank))` |
| Strengths | Exact chemical names, rare IDs, acronyms (`methylmalonic acid`, `lovastatin`, `Cornell`) | Synonyms, typos (`quercitin`), brand names (`Prozac`), morphology (`endocannabinoids`) | Keeps exact precision while recovering semantic recall |
| Weaknesses | Zero hits on unseen wording (`dulse`, `fennel`), `Dr.` -> `DR` collisions | Semantic drift (`Easter Island` -> `Ikaria Island`, `methylmalonic acid` -> `methylchavicol`) | Extra CPU encoding latency (~17 ms), still misses rare unlinked terms |
| Dev `nDCG@10` | `0.2673` orig / `0.2918` clinical | `0.3018` | **`0.3328`** |
| Test `nDCG@10` | Not run (frozen rule) | Not run (frozen rule) | **`0.3528`** |
| Online P95 (`top_k=10`) | `15.6 ms` | `40.2 ms` | **`46.8 ms`** |

---

## 5. FAISS and Embeddings

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (`384` dimensions, `max_seq_length = 256`, CPU inference via `torch 2.16.0+cpu`).
- **Why no silent truncation:** `2,864 / 3,633` (`78.83%`) NFCorpus abstracts exceeded `254` usable WordPiece tokens (`256 - [CLS] - [SEP]`). Silently truncating would drop conclusions/results at the end of abstracts.
- **Sliding-window MaxSim pooling:** Split long documents into overlapping windows (`stride = 192`), producing `7,358` vectors. At query time, search returns the top matching window(s) and deduplicates by `document_id` keeping the highest-scoring window.
- **Index choice:** `faiss.IndexFlatIP` with **L2-normalized** float32 vectors. Inner product on unit vectors equals exact cosine similarity — fast enough (`~6 ms` mean) for thousands of vectors with zero approximation error.
- **Pre-ranking isolation:** Scoped search uses `faiss.IDSelectorBatch` built from allowed `collection_id`/`patient_scope` indices so out-of-scope vectors never compete for top-K slots.

---

## 6. Reciprocal Rank Fusion (RRF)

$$\mathrm{RRF}(d) = \sum_{r \in \text{retrievers containing } d} \frac{w_r}{k + \mathrm{rank}_r(d)}$$

- **Why not add BM25 + cosine scores directly?** BM25 scores are unbounded (e.g., `0` to `25+`) while cosine similarity lives in `[-1, 1]`. Adding them directly lets whichever scale is larger dominate. RRF uses **1-based ranks**, making it scale-free and robust.
- **Why `k = 30`, `depth = 100`?** Smaller `k` rewards rank-1 agreement more sharply; larger `k` flattens top-rank differences. We ran a controlled grid (`k in {10, 30, 60, 100}` x `depth in {50, 100}`) on `dev`, selecting equal-weight `k=30, depth=100` (`nDCG@10 = 0.3328`).
- **Edge cases handled:** Defensive per-list deduplication, `0` contribution if missing from one retriever, deterministic tie-breaking by `(-round(rrf, 12), document_id)`.

---

## 7. Cross-Encoder Reranking

- **Bi-encoder vs Cross-Encoder:** A bi-encoder embeds query and document separately (fast; vectors are precomputed). A cross-encoder feeds `[CLS] query [SEP] passage [SEP]` together into BERT attention layers (slower; every pair needs a forward pass).
- **Model tested:** `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU (`max_length = 512`).
- **Pilot discovery:** Scoring all sliding windows (`all_windows_max_score`, `~104` pairs/query) took `6.2 s` mean (`~33.7 min` full dev). Switching to `candidate_passage_only` (`50` pairs/query) was `2.3x` faster.
- **Result vs Latency:**
  - `pool=10`: `nDCG@10 = 0.3335` (`+0.0007`, `p = 0.872`), online P95 `575 ms` (`12.3x` slower).
  - `pool=50`: `nDCG@10 = 0.3285` (worse!), online P95 `2,566 ms` (misses `< 2s` target).
- **Why did it barely help?** MS MARCO was trained on general Bing web queries/passages, not biomedical PubMed abstracts, and Hybrid RRF already had strong precision inside the top 10.

---

## 8. Precision, Recall, MRR, and nDCG

- **Precision@K:** Fraction of top-K retrieved documents that are relevant. Tells you how clean the results list is.
- **Recall@K:** Fraction of *all* relevant documents found in top-K. On NFCorpus `dev` (avg `35.14` relevant docs/query), even a perfect ranker caps at oracle `Recall@5 = 0.4351` and `Recall@10 = 0.6006` — always report oracle ceilings!
- **Hit Rate@K:** `1` if at least one relevant doc appears in top-K, else `0`.
- **MRR / MRR@10:** Average of `1 / rank_of_first_relevant_doc`. Sensitive to the very first good result. Note: only report full-depth `MRR` when scoring the entire corpus; truncated pools must compare via `MRR@10`.
- **nDCG@K (graded relevance):** Rewards putting **grade-2** (directly relevant) documents above **grade-1** (indirectly relevant) documents, discounted logarithmically by position.
  - **Crucial detail caught via `ranx`:** CareTrace uses **Burges exponential gain** `(2^rel - 1) / log2(rank + 1)` (matching BEIR/`trec_eval` and `ranx`'s `ndcg_burges@k`), whereas `ranx`'s default `ndcg@k` uses linear Järvelin gain `rel / log2(rank + 1)`. After matching conventions, max absolute difference across all 10 metrics was `0.000000`.

---

## 9. Evaluation Methodology & Statistical Rigor

1. **Isolation first:** Removed 10 synthetic chunks from BM25 (changed top-10 ordering on `12/324` queries).
2. **Dev / Test lock:** Used `dev` (`324q`) for tokenizer design, RRF grid, Cross-Encoder tests, and abstention decisions. Executed `test` (`323q`) **exactly once** with a pre-recorded SHA-256 `config_hash`.
3. **Separate IR vs RAG evaluation:** NFCorpus measures document retrieval; `rag_eval_v1_frozen.json` (`62q`, SHA-256 locked) and clean unseen `rag_eval_v2_independent.json` (`24q`) measure synthetic QA behavior. Never mix them.
4. **Paired bootstrap CIs:** `10,000`-resample paired bootstrap computes 95% confidence intervals on per-query metric deltas. Only claim statistical significance when the CI excludes `0`.
5. **Honest generalization check (Dev vs Test):** Test `nDCG@10` rose `+0.0200` (`0.3328 -> 0.3528`) and `R@10` rose `+0.0213` (partly helped by higher test oracle ceilings `0.6146` vs `0.6006`), while **Grade-2 micro `R@10` fell `-0.0448`** (`0.3781 -> 0.3333`, `192/576` vs `197/521`). Both gains and drops are reported honestly.

---

## 10. Actual Observed Failure Examples

1. **`PLAIN-1049` (`"Dr. David Spence"`):** Original regex tokenizer stripped the period in `Dr.`, producing `dr`, which collided with `DR` (*dietary restriction*) in `MED-1712` and `MED-2510`. Case-sensitive honorific stripping eliminated the false collision without hardcoding the query.
2. **Dense semantic drift (recovered by Hybrid):**
   - `methylmalonic acid`: BM25 rank `1` -> Dense rank `87` (matched `methylchavicol`) -> Hybrid rank **`4`**.
   - `Easter Island`: BM25 rank `1` -> Dense rank `104` (matched `Ikaria Island`) -> Hybrid rank **`8`**.
   - `Cornell`: BM25 rank `1` -> Dense rank `31` -> Hybrid rank **`1`**.
   - `lovastatin`: BM25 rank `1` -> Dense rank `17` -> Hybrid rank **`1`**.
3. **Both BM25 & Dense fail:** `"dulse"`, `"fennel"`, `"Eggbeaters"` — extreme terminology gaps where general-domain MiniLM lacks niche biomedical/nutrition synonym links.
4. **Phase 5 RAG bugs caught by testing (`Run #1 -> Run #2`):**
   - `::w0` sliding-window chunk IDs missed verbatim SQLite text, causing WordPiece spacing (`1 . 34`).
   - Cross-document Jaccard dedupe (`>= 0.85`) dropped `syn_conflict_policy_v2.pdf`! Fixed to dedupe high overlap **within the same `document_id` only**.
   - Prompt-injection lines boosted lexical coverage for exfiltration queries (`TR-03/04/05`).
5. **Phase 6 Audit (`ISO-03/04`, `UN-02/10`, citation precision):**
   - Reconciled all `16` Phase 5 Run #2 failures (the earlier markdown report had sliced `failures[:15]`, hiding `ISO-04`).
   - Verified **`0/9` real isolation leaks** — `syn_p002_referral_letter.txt` literally contained an author comment mentioning `"SYN-P001"`. Clean `synthetic_demo_v2` achieved `1.0000` isolation.
   - Citation precision jumped from `0.4702` to `0.7325` (`raw_overlap`) simply by counting **only emitted `[n]` markers**, not every chunk sitting in the context window.

---

## 11. Quality vs Latency Trade-Offs

- **BM25 (`15.6 ms` P95):** Lowest latency and memory, but misses paraphrases/typos (`nDCG@10 = 0.2673–0.2918`).
- **Dense FAISS (`40.2 ms` P95):** `~17–21 ms` CPU query encoding + `~6 ms` FAISS search, `30.74 MB` index, `~1 GB` process RSS loaded; hits `0.3018` `nDCG@10` with `24` regressions.
- **Hybrid RRF (`46.8 ms` dev online / `42.28 ms` test P95):** Only `+6.6 ms` over Dense for `+0.0310` `nDCG@10` (`+10.3%` relative!). Best operating point (`47x` under the `2,000 ms` target).
- **Hybrid + Cross-Encoder `pool=10` (`575 ms` P95):** `12.3x` slower for `+0.0007` `nDCG@10` (noise). Kept optional.
- **Evidence selection (`bm25_sentence` vs `semantic_sentence`):** `bm25_sentence` hit `0.7903` task completion at `37.5 ms` P95 vs `semantic_sentence` `0.7742` at `772 ms` P95 (`20x` slower).

---

## 12. Context Management

Handled in `backend/app/generation/context.py` and inspected via `GET /context/{request_id}`:
- Configurable token budgets (`1024`, `2048`, `4096`) with per-chunk inclusion/exclusion logs and reasons (`duplicate_chunk`, `same_doc_high_overlap`, `token_budget_exceeded`, `date_filter_excluded`).
- Document-spread cap prevents one long PDF from crowding out conflicting or corroborating documents.
- Same-document-only Jaccard overlap deduplication preserves separate policy versions (`v1` vs `v2`) for conflict detection.
- Tracks remaining token capacity, active `collection_id`, `patient_scope`, and session context expiration (TTL).

---

## 13. Citation Verification & Trust

- **Deterministic verifier (`citations.py`):** Validates five separate properties:
  1. Citation ID exists in SQLite `rag_citations`.
  2. Cited document belongs to the authorized `collection_id` / `patient_scope`.
  3. Cited passage was actually inside the prompt context window.
  4. Document has not been deleted.
  5. Quoted text matches verbatim source text.
- **Important nuance:** *Citation existence != factual claim support.* A model can cite a real document while misstating what it says. CareTrace separates structural validity (`1.0000`) from claim support (`unsupported_answer_rate` stays `None` without human labels rather than fabricating faithfulness scores).
- **Untrusted documents:** Embedded instructions in PDFs/TXT are stripped from sufficiency calculations and fenced as data, paired with a deterministic query-override guard against imperative exfiltration phrases.

---

## 14. Automated Regression Testing

- `backend/app/retrieval/regression.py` compares a baseline run against a candidate run across **12 configurable thresholds** (`P@5`, `R@10`, `MRR@10`, `nDCG@10`, `Hit@10`, `Citation Precision`, `Citation Recall`, `Task Completion`, `Correct Abstention`, `Isolation Pass Rate`, `P95 Latency`, `Estimated Cost`).
- Returns four explicit release decisions: `pass`, `warning`, `blocked`, `insufficient_evidence`.
- **Hard security rule:** Any confirmed cross-scope isolation leak always returns **`blocked`**.
- **Real example caught:** `reg_20261228_111300_c86e56` (Phase 5 -> Phase 6.2) returned `blocked` because `Citation Recall` dropped `-0.0658` when the definition shifted from context-docs to cited `[n]` markers — proving the gate catches real metric changes!

---

## 15. Current Limitations (Always State Honestly)

1. **Research prototype:** Not clinically validated, not HIPAA compliant, PubMed abstracts != patient EHR records.
2. **Auth model:** Scope parameters (`owner_scope`, `collection_id`, `patient_scope`), not production OAuth/JWT.
3. **LLM providers:** Only Mode A (`extractive`) is live-verified. `Ollama` (not installed) and `Gemini` (no API key) are mock-tested only.
4. **General-domain neural models:** `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` lack biomedical pretraining.
5. **Tiny abstention dev set:** `12` questions caused all 5 `informative_idf` thresholds (`0.25`–`0.65`) to tie at `1.00`, selecting the loosest (`0.25/0.20`).
6. **Indexing speed & local infra:** Pure-Python `snowballstemmer` takes `45–59 s` to index `3,633` docs (query time stays `~10 ms`); Docker CLI unavailable locally, so Dockerfiles are YAML/structure-validated only.

---

## 16. 30 Technical Interview Questions & Simple English Answers

1. **Why not just use a vector database and skip BM25?**
   Exact medical terms, chemical names, drug dosages, and IDs can drift in embeddings (`methylmalonic acid` fell from rank `1` to `87` in Dense FAISS). BM25 catches exact matches cheaply and reliably.
2. **Why did you remove 10 synthetic documents before benchmarking BM25?**
   BM25 IDF depends on document counts and average lengths. Mixing 10 synthetic files changed top-10 rankings on `12/324` NFCorpus queries, contaminating the benchmark.
3. **What is BM25's `k1` and `b`?**
   `k1` (`1.5`) controls term-frequency saturation (repeating a word 20 times isn't 20x better than 2 times). `b` (`0.75`) controls length normalization so long abstracts don't unfairly beat short ones.
4. **Why did `BM25Okapi` fail on a 2-document patient scope?**
   In Robertson-Sparck Jones IDF (`log((N - df + 0.5)/(df + 0.5))`), when `N=2` and `df=1`, IDF equals `log(1) = 0.0`, producing zero scores! Adding `okapi_positive_idf` (`log(1 + ...)`) fixes tiny-scope scoring while keeping zero-TF terms at `0`.
5. **Why shouldn't you remove standard stopwords in healthcare search?**
   Words like `"no"`, `"not"`, `"without"`, `"negative"`, and `"positive"` flip clinical meaning. My `clinical_stopwords` list explicitly preserves them.
6. **What happened with `"Dr. David Spence"`?**
   Lowercasing and stripping punctuation turned `Dr.` into `dr`, matching `DR` (*dietary restriction*). Case-sensitive honorific stripping fixed the collision without hardcoding that query.
7. **How does `all-MiniLM-L6-v2` turn text into vectors?**
   It's a compact 6-layer Transformer bi-encoder that outputs a `384`-dimensional vector normalized to unit length (`L2 = 1`) so cosine similarity equals dot product.
8. **Why use sliding windows instead of truncating documents?**
   `78.83%` of NFCorpus abstracts exceeded `254` usable tokens. Truncating would lose conclusions. Sliding windows (`stride=192`) index the whole abstract (`7,358` vectors) and take the best-matching window per document.
9. **Why `IndexFlatIP` instead of HNSW or IVF?**
   At `7,358` vectors, exact flat inner product takes only `~6 ms` on CPU, uses `30.74 MB`, requires no index training, and gives zero recall loss. Approximate indexes (HNSW/IVF) make sense past ~100k–1M vectors.
10. **Why use RRF instead of a weighted sum of BM25 and cosine scores?**
    BM25 scores are unbounded while cosine scores stay in `[-1, 1]`. RRF depends only on integer ranks (`1 / (k + rank)`), eliminating fragile score calibration.
11. **What does the RRF constant `k` do?**
    `k` smooths rank differences. With `k=30`, rank `1` contributes `1/31 = 0.032` vs rank `10` at `1/40 = 0.025`. Lower `k` boosts top-1 rankings more aggressively; higher `k` favors consensus across both lists.
12. **How do you guarantee deterministic RRF ordering?**
    Sort by `(-round(rrf_score, 12), document_id)`. Two equal scores always break ties alphabetically by `document_id`.
13. **Why did Cross-Encoder reranking fail to beat Hybrid RRF meaningfully?**
    On `dev`, `pool=10` improved `nDCG@10` by only `+0.0007` (`p = 0.872`) while spiking P95 latency from `46.8 ms` to `575 ms`. Likely reason: `ms-marco-MiniLM-L-6-v2` is trained on web search, not biomedical abstracts.
14. **Why test on a 32-query pilot before running the full Cross-Encoder sweep?**
    To estimate CPU runtime and RAM safely first. The pilot caught that scoring all windows would take `33.7` minutes, letting me pivot to `candidate_passage_only` (`2.3x` faster).
15. **What is the difference between `MRR` and `MRR@10`?**
    `MRR` checks the entire corpus ranking (`1..3633`), while `MRR@10` stops at rank 10 (`0` if the first relevant doc is at rank 11). If you truncate retrieval depth to 100, you must compare systems using `MRR@10`.
16. **Why did your `nDCG@10` disagree with `ranx`'s default `ndcg@10` at first?**
    `ranx`'s default uses linear gain (`rel / log2(i+1)`), while BEIR/`trec_eval` use exponential Burges gain (`(2^rel - 1) / log2(i+1)`). Switching to `ndcg_burges@10` gave `0.000000` difference.
17. **Why is `Recall@10` only `0.1698` on the test set? Is that bad?**
    Not necessarily — NFCorpus `test` averages `38.19` relevant docs per query! Even a mathematically perfect oracle can only retrieve `10 / 38.19` on average (`oracle Recall@10 = 0.6146`). Always compare Recall@K to the oracle ceiling.
18. **Why lock the test split and freeze a SHA-256 config hash?**
    Repeatedly checking the test set leaks information into design decisions and causes overfitting. Freezing the hash before reading `test` proves the single-shot score is honest.
19. **Your held-out test `nDCG@10` (`0.3528`) beat dev (`0.3328`). Did anything get worse?**
    Yes — `Grade-2 Micro Recall@10` dropped from `0.3781` to `0.3333` (`192/576` vs `197/521`), and `P@10` dipped `-0.0054`. Test also had higher oracle ceilings, which partly explains the higher Recall@5/@10.
20. **What is a paired bootstrap confidence interval?**
    You resample the same `324` paired query score differences with replacement `10,000` times, compute the mean delta each time, and take the 2.5th and 97.5th percentiles. If `0` isn't inside the interval, the improvement is unlikely to be chance.
21. **How does document-level vs chunk-level deduplication prevent metric gaming?**
    If 5 chunks from one relevant PDF take ranks 1–5, naive `Precision@5` would report `1.0` even though only 1 document was found. Deduplicating by `document_id` preserving first rank keeps metrics fair.
22. **How do you prevent cross-collection or cross-patient leakage in FAISS?**
    Filter allowed `collection_id` and `patient_scope` **before** ranking using `faiss.IDSelectorBatch`, not after top-K retrieval. Post-filtering could return fewer than K results or leak ranking signals.
23. **Why does Evidence-Only Mode matter in healthcare prototypes?**
    It works offline with zero API cost, sends zero documents to third parties, cannot hallucinate outside source wording, and serves as an honest lower-bound baseline before adding generative LLMs.
24. **Why separate citation validity from factual faithfulness?**
    Checking that `[1]` exists, belongs to the right scope, wasn't deleted, and quotes real text is deterministic and exact. Whether an LLM's paraphrased *claim* logically follows from `[1]` is much harder — without human labels or verified NLI judges, claiming `99% faithful` would be dishonest.
25. **How did cross-document deduplication break conflict detection?**
    `syn_conflict_policy_v1.pdf` and `v2.pdf` shared >85% template wording, so Jaccard dedupe dropped `v2`. Scoping high-overlap deduplication strictly *within the same `document_id`* kept both versions visible.
26. **How do you handle prompt injection inside uploaded documents?**
    Treat document content as untrusted data: strip detected instruction lines from sufficiency checks, separate system prompts from quoted evidence blocks, and block imperative exfiltration queries deterministically before retrieval. Limitations remain for clever paraphrased jailbreaks.
27. **Why did `ISO-03` and `ISO-04` fail in Phase 5 if there were zero data leaks?**
    My manual audit confirmed `0/9` real leaks. A fictional author comment inside `syn_p002_referral_letter.txt` literally said `"SYN-P001"`, so the retriever matched that string inside Patient 2's own file. Clean `synthetic_demo_v2` hit `100%` isolation.
28. **Why wasn't `Ollama` or `Gemini` reported as live-verified?**
    Ollama wasn't installed locally and `GEMINI_API_KEY` wasn't set. Both adapters are cleanly implemented and mock-tested, and the docs explicitly avoid claiming live tests that didn't happen.
29. **What happened when your frontend iframe tried to preview PDFs in headless Chromium?**
    Headless Chromium lacks PDFium, so an iframe showed blank white. Switching to `<object type="application/pdf">` with a direct authorized download link plus extracted page-by-page text makes it usable everywhere.
30. **If you had 2 more weeks, what would you improve first?**
    (a) Swap `all-MiniLM-L6-v2` and MS MARCO reranker for biomedical models (e.g., `PubMedBERT`, `BioLORD`, `MedCPT`), (b) expand `rag_abstention_dev.json` from `12` to `50+` harder near-miss questions and use collection-level IDF, (c) add real OIDC/JWT auth and PostgreSQL for multi-user deployment.

---

## 17. Coding-Agent-Assisted Tasks vs Decisions You Must Understand

Be transparent in interviews about workflow and own every architectural decision:

| Area | Coding-Agent-Assisted Execution | Engineering Concepts & Decisions You Must Personally Understand & Defend |
| --- | --- | --- |
| Boilerplate & Scaffolding | FastAPI route wiring, SQLAlchemy ORM models, React/Tailwind components, CSS tokens, Docker/CI YAML, Playwright specs | Why `48` routes split across ingestion, retrieval, RAG, and platform APIs; why `WAL` mode SQLite; why `owner_scope`/`collection_id`/`patient_scope` isn't production OAuth |
| Retrieval Implementation | Coding `tokenizers.py`, `dense.py`, `hybrid.py`, `reranker.py`, `index_manager.py`, running batch evaluation scripts | **Why** sliding windows (`256/192`), **why** `IndexFlatIP` + L2 norm, **why** RRF beats raw score sums, **why** `clinical_combined` keeps negation words, **why** `test` stayed locked |
| Evaluation & Statistics | Writing `metrics.py`, `ranx` cross-check, 10,000-resample bootstrap script, chart generation | Burges vs Järvelin `nDCG`, oracle `Recall@K` ceilings, paired bootstrap p-values, **why** Cross-Encoder was rejected (`+0.0007`, `12.3x` latency) |
| RAG & Safety | Writing `context.py`, `citations.py`, `conflicts.py`, `sufficiency.py`, `extraction.py`, unit tests | Citation validity vs claim faithfulness, same-doc vs cross-doc Jaccard dedupe, untrusted document boundaries, honest mock-only status for Ollama/Gemini |
| Debugging & QA | Inspecting 15 Playwright screenshots, fixing Recharts label/height issues, `<object>` PDF fallback, Vitest `e2e/**` exclusion | How to diagnose a blank UI, separate test-fixture bugs (`SYN-P001` comment) from true security leaks, read regression `blocked` alerts without hiding them |

*Interview tip:* Never say "the AI built it." Explain the **problem**, the **hypothesis**, the **measurement**, the **trade-off**, and **what broke along the way** — those decisions are what hiring managers actually test.
