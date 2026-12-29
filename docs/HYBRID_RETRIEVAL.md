# Hybrid Retrieval & Tokenizer Ablation Analysis — CareTrace AI

All experiments below ran on the **isolated BEIR NFCorpus `dev` split** (`324` queries, `3,633` documents, `0` synthetic chunks). The `test` split (`323` queries) remains locked.

## 1. BM25 Tokenizer Ablation (Single-Variable & Combined)

Source: [tokenizers.py](../backend/app/retrieval/tokenizers.py) · Data: [phase4_tokenizer_ablation.csv](../reports/phase4_tokenizer_ablation.csv)

All 5 configurations **verified 100% preservation** of clinical negation and status terms (`no`, `not`, `without`, `negative`, `positive`).

| Configuration | P@1 | P@5 | R@5 | R@10 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 | Grade-2 Recall@10 | Zero Hits | Top-5 Fails | Index Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. `baseline_alnum_lowercase` | 0.3951 | 0.2698 | 0.0808 | 0.1099 | 0.5617 | 0.6235 | 0.4678 | 0.2673 | 0.2841 | 25 | 142 | 0.80 s |
| B. `clinical_stopwords` | 0.3796 | 0.2747 | 0.0816 | 0.1064 | 0.5679 | 0.6173 | 0.4622 | 0.2698 | 0.2898 | 25 | 140 | 0.74 s |
| C. `stemming` (Snowball) | **0.4167** | 0.2877 | 0.0878 | 0.1293 | **0.5895** | 0.6543 | **0.4904** | 0.2899 | 0.3052 | **20** | **133** | 58.79 s |
| D. `abbreviation_norm` | 0.3920 | 0.2660 | 0.0804 | 0.1098 | 0.5556 | 0.6265 | 0.4655 | 0.2658 | 0.2802 | 26 | 144 | 1.96 s |
| E. `clinical_combined` (B+C+D) | 0.4105 | **0.2883** | **0.0879** | **0.1296** | 0.5833 | **0.6636** | 0.4886 | **0.2918** | **0.3052** | **20** | 135 | 44.98 s |

### Key Findings
- **Snowball stemming (`C`) drove nearly the entire lexical jump:** `+0.0226` `nDCG@10` (`0.2673` → `0.2899`), `+0.0226` `MRR@10`, `-5` zero-hit queries, `-9` top-5 failures — at the trade-off of `~59 s` pure-Python indexing time (vs `0.8 s` regex-only).
- **Stopwords alone (`B`)** slightly helped `nDCG@10` (`+0.0025`) while slightly hurting `MRR@10` (`-0.0056`).
- **Honorific normalization (`D`)** cleanly fixed the `"Dr."` → `"DR"` collision (`"Dr. David Spence"` → `["david", "spence"]`, eliminating `MED-1712`/`MED-2510` dietary-restriction false matches; `"Dr. Walter Kempner"` → `0` hits rather than false `DR` papers). Aggregate `nDCG@10` dipped slightly (`-0.0015`) because stripping honorifics does not add absent author metadata, and hyphen-compound extra tokens slightly altered TF/length normalization.
- **Combined (`E`: B+C+D)** achieved the highest BM25 `nDCG@10` (`0.2918`, run `run_20261228_100452_c8c9dc`) and `Hit Rate@10` (`0.6636`).

## 2. Reciprocal Rank Fusion (RRF)

Implementation: [hybrid.py](../backend/app/retrieval/hybrid.py)

Uses 1-based ranks without summing incompatible raw scores:
$$\mathrm{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{w_r}{k + \mathrm{rank}_r(d)}$$

Missing documents receive `0` contribution from the absent retriever. Ties break deterministically by `(-rrf_score, document_id)`.

### Equal-Weight Grid (`phase4_hybrid_rrf.csv`)

| BM25 Source | `k` | Depth | P@1 | P@5 | R@10 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 | Grade-2 R@10 | Top-5 Fails |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_orig` | 10 | 50 | 0.4444 | 0.3167 | 0.1416 | 0.6389 | 0.7006 | 0.5293 | 0.3147 | 0.3628 | 117 |
| `bm25_orig` | 30 | 50 | 0.4383 | 0.3204 | 0.1392 | 0.6389 | 0.7037 | 0.5242 | 0.3133 | 0.3512 | 117 |
| `bm25_orig` | 60 | 50 | 0.4383 | 0.3198 | 0.1391 | 0.6358 | 0.7006 | 0.5239 | 0.3120 | 0.3474 | 118 |
| `bm25_orig` | 100 | 50 | 0.4383 | 0.3198 | 0.1396 | 0.6358 | 0.7006 | 0.5231 | 0.3122 | 0.3436 | 118 |
| `bm25_orig` | 10 | 100 | 0.4444 | 0.3179 | 0.1412 | 0.6389 | 0.7006 | 0.5294 | 0.3147 | 0.3608 | 117 |
| `bm25_orig` | 30 | 100 | 0.4383 | 0.3216 | 0.1401 | 0.6420 | 0.7006 | 0.5227 | 0.3138 | 0.3474 | 116 |
| `bm25_orig` | 60 | 100 | 0.4383 | 0.3191 | 0.1387 | 0.6327 | 0.6975 | 0.5215 | 0.3111 | 0.3397 | 119 |
| `bm25_orig` | 100 | 100 | 0.4383 | 0.3185 | 0.1379 | 0.6296 | 0.6944 | 0.5205 | 0.3104 | 0.3321 | 120 |
| `bm25_clinical_combined` | 10 | 50 | 0.4691 | 0.3204 | 0.1482 | 0.6451 | 0.7160 | 0.5504 | 0.3301 | 0.3685 | 115 |
| `bm25_clinical_combined` | 30 | 50 | 0.4691 | 0.3228 | 0.1464 | 0.6451 | **0.7284** | **0.5514** | 0.3311 | 0.3724 | 115 |
| `bm25_clinical_combined` | 60 | 50 | 0.4630 | 0.3222 | 0.1433 | 0.6327 | 0.7191 | 0.5461 | 0.3291 | 0.3724 | 119 |
| `bm25_clinical_combined` | 100 | 50 | 0.4630 | 0.3216 | 0.1434 | 0.6327 | 0.7191 | 0.5460 | 0.3286 | 0.3704 | 119 |
| `bm25_clinical_combined` | 10 | 100 | 0.4660 | **0.3241** | 0.1481 | **0.6481** | 0.7160 | 0.5485 | 0.3300 | 0.3666 | **114** |
| **`bm25_clinical_combined`** | **30** | **100** | **0.4691** | **0.3241** | **0.1485** | 0.6451 | 0.7191 | 0.5507 | **0.3328** | **0.3781** | 115 |
| `bm25_clinical_combined` | 60 | 100 | 0.4630 | 0.3235 | 0.1449 | 0.6327 | 0.7130 | 0.5453 | 0.3296 | 0.3724 | 119 |
| `bm25_clinical_combined` | 100 | 100 | 0.4630 | 0.3228 | 0.1444 | 0.6327 | 0.7130 | 0.5453 | 0.3287 | 0.3704 | 119 |

*Best Hybrid RRF run saved to SQLite:* `run_20261228_100705_31cfa9` (`bm25_clinical_combined`, `k=30`, `depth=100`). Smaller `k` (`10–30`) consistently edged out `k=60–100` on NFCorpus `dev` because stronger top-rank weighting rewards decisive rank-1 lexical matches (e.g., `methylmalonic acid`, `Cornell`, `lovastatin`).

## 3. Recovery of Phase 3 Regressions

- Dense regressions (BM25 top-5 → Dense fail) **recovered by Hybrid**: **17 / 24 (`70.8%`)**
- Dense improvements (BM25 fail → Dense top-5) **retained by Hybrid**: **29 / 37 (`78.4%`)**
- Newly introduced regressions where **both** BM25 and Dense hit top-5: **`0`**
- Queries where Hybrid beat **both** baselines on `nDCG@10`: **`81`** (worse than both: `10`)
- Queries where Hybrid beat **both** baselines on first relevant rank: **`37`** (worse than both: `19`)

| Query | BM25 1st Rank | Dense 1st Rank | Hybrid 1st Rank | nDCG@10 (B → D → H) | Outcome |
| --- | ---: | ---: | ---: | --- | --- |
| `methylmalonic acid` | 1 | 87 | **4** | `0.671 → 0.000 → 0.359` | Recovered Dense regression |
| `Cornell` | 1 | 31 | **1** | `0.275 → 0.000 → 0.275` | Recovered Dense regression |
| `lovastatin` | 1 | 17 | **1** | `0.220 → 0.000 → 0.220` | Recovered Dense regression |
| `Easter Island` | 1 | 104 | 8 | `0.235 → 0.000 → 0.074` | Partial recovery (104 → 8) |
| `Is vanilla almond milk healthy?` | 2 | 52 | 7 | `0.423 → 0.000 → 0.139` | Partial recovery (52 → 7) |
| `Prozac` | None | 1 | **1** | `0.000 → 0.685 → 0.685` | Retained Dense win |
| `endocannabinoids` | None | 1 | **1** | `0.000 → 0.765 → 0.765` | Retained Dense win |
| `quercitin` | None | 2 | **2** | `0.000 → 0.276 → 0.276` | Retained Dense win |
| `sinusitis` | None | 1 | **1** | `0.000 → 1.000 → 1.000` | Retained Dense win |
