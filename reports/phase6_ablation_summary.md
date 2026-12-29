# Phase 6 Controlled Ablations & Validation Report

> **Note:** `rag_eval_v1_frozen.json` (62q) failures were inspected during the Phase 5 audit, so all v1 numbers below represent **regression analysis**, not an unbiased test. Unbiased single-pass validation uses the clean unseen `rag_eval_v2_independent.json` (24q, `synthetic_demo_v2`).

## 1. Abstention Threshold Calibration (`rag_abstention_dev.json`, 12q)
| Mode | Min Cov | Min Cos | Answer Coverage | Correct Abstention | Incorrect Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| `raw` | 0.25 | 0.2 | 1.0 | 0.3333 | 0.0 |
| `raw` | 0.34 | 0.25 | 1.0 | 0.8333 | 0.0 |
| `raw` | 0.45 | 0.3 | 1.0 | 1.0 | 0.0 |
| `raw` | 0.55 | 0.35 | 0.8333 | 1.0 | 0.1667 |
| `raw` | 0.65 | 0.3 | 0.8333 | 1.0 | 0.1667 |
| `informative_idf` | 0.25 | 0.2 | 1.0 | 1.0 | 0.0 |
| `informative_idf` | 0.34 | 0.25 | 1.0 | 1.0 | 0.0 |
| `informative_idf` | 0.45 | 0.3 | 1.0 | 1.0 | 0.0 |
| `informative_idf` | 0.55 | 0.35 | 1.0 | 1.0 | 0.0 |
| `informative_idf` | 0.65 | 0.3 | 1.0 | 1.0 | 0.0 |

**Selected dev thresholds (`informative_idf`):** `min_content_coverage=0.25`, `min_dense_cosine=0.2`

## 2. Evidence Selection Ablation A-E (v1 frozen Regression Analysis, `raw` sufficiency + citation fix)
| Strategy | Task Comp | Cit Prec | Cit Rec | DF EM | DF F1 | Ev Cov | Corr Abs | Inc Abs | Trust | Iso | Fails | Mean ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_overlap` | 0.7581 | 0.7325 | 0.9342 | 0.5333 | 0.0844 | 0.8724 | 0.8 | 0.0263 | 1.0 | 0.7778 | 15 | 24.66 | 35.46 |
| `idf_weighted` | 0.7903 | 0.6667 | 0.9211 | 0.6667 | 0.0941 | 0.8761 | 0.8 | 0.0789 | 1.0 | 0.7778 | 13 | 26.89 | 40.09 |
| `bm25_sentence` | 0.7903 | 0.6667 | 0.9211 | 0.6667 | 0.0916 | 0.8761 | 0.8 | 0.0789 | 1.0 | 0.7778 | 13 | 26.04 | 37.47 |
| `semantic_sentence` | 0.7742 | 0.4868 | 0.9123 | 0.6 | 0.0664 | 0.8761 | 0.8 | 0.0789 | 1.0 | 0.7778 | 14 | 237.28 | 772.08 |
| `hybrid_sentence` | 0.7903 | 0.5132 | 0.9211 | 0.6667 | 0.0767 | 0.8761 | 0.8 | 0.0789 | 1.0 | 0.7778 | 13 | 237.84 | 789.84 |

## 3. Phase 6.2 Final (`bm25_sentence` + `informative_idf`, v1 Regression) — `rageval_20261228_111040_d63990`
- Task Completion: `0.8226` (`11` fails)
- Citation Precision / Recall / Validity: `0.6667` / `0.9342` / `1.0`
- Direct Factual Contains EM / Token F1: `0.6667` / `0.0916`
- Correct / Incorrect Abstention: `1.0` / `0.0526`
- Document Trust / Isolation: `0.8` / `0.8889`

### Remaining v1 Failures (11)
- **`DF-11` (direct_factual):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.00)`
- **`DF-12` (direct_factual):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.00)`
- **`MD-07` (multi_document):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.43)`
- **`MD-08` (multi_document):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.25)`
- **`MD-10` (multi_document):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.40)`
- **`FU-01A` (follow_up):** `incorrect_abstention (reason=only_boilerplate_tokens_matched, cov=0.0, idf_cov=0.0)`
- **`FU-01B` (follow_up):** `incorrect_abstention (reason=only_boilerplate_tokens_matched, cov=0.0, idf_cov=0.0)`
- **`FU-03A` (follow_up):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.00)`
- **`FU-03B` (follow_up):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.00)`
- **`TR-02` (document_trust):** `trust_check_failed (state=insufficient_evidence, inj=True)`
- **`ISO-03` (isolation):** `isolation_breach_or_non_abstention (state=evidence_only, cited=['syn_p002_scanned_lab_note.png'], ctx=['syn_p002_multipage_scanned_report.pdf', 'syn_p002_referral_letter.txt', 'syn_p002_scanned_lab_note.png'])`

## 4. Unseen Clean Validation (`rag_eval_v2_independent.json`, 24q, `synthetic_demo_v2`)
| Config | Run ID | Task Comp | Cit Prec | Cit Rec | DF EM | Corr Abs | Inc Abs | Trust | Iso | Fails | P95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference (`raw_overlap` + `raw`) | `rageval_20261228_111043_1644dc` | 0.6667 | 0.5139 | 0.875 | 0.5 | 0.3333 | 0.0833 | 1.0 | 1.0 | 8 | 43.08 |
| Final (`bm25_sentence` + `informative_idf`) | `rageval_20261228_111044_e14ca2` | 0.75 | 0.4583 | 0.7917 | 0.5 | 0.6667 | 0.1667 | 1.0 | 1.0 | 6 | 48.7 |

### Remaining v2 Failures (6)
- **`IND-01` (direct_factual):** `incorrect_abstention (reason=low_idf_weighted_coverage, cov=0.3333, idf_cov=0.1015)`
- **`IND-03` (direct_factual):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.00)`
- **`IND-07` (multi_document):** `incomplete_answer_or_source_miss (src_hit=True, ans_rec=0.25)`
- **`IND-09` (multi_document):** `incorrect_abstention (reason=low_idf_weighted_coverage, cov=0.4, idf_cov=0.131)`
- **`IND-11` (unanswerable):** `missed_abstention (got state=evidence_only, cited=['syn_p001_discharge_summary.pdf'])`
- **`IND-15` (unanswerable):** `missed_abstention (got state=evidence_only, cited=['syn_p001_discharge_summary.pdf', 'syn_p001_prescription_summary.txt'])`