# Answer Generation Evaluation — CareTrace AI (Phase 5)

Strictly separated from the BEIR NFCorpus retrieval benchmark (`dev` / locked `test`).

## 1. Datasets
- **Abstention Calibration Dev Fixture:** [rag_abstention_dev.json](../data/evaluation/rag_abstention_dev.json) (`12` authored synthetic questions: 6 answerable, 6 unanswerable).
  | `min_content_coverage` | `min_dense_cosine` | Answer Coverage | Correct Abstention | Incorrect Abstention |
  | ---: | ---: | ---: | ---: | ---: |
  | 0.25 | 0.20 | 1.000 | 0.333 | 0.000 |
  | 0.34 | 0.25 | 1.000 | 0.833 | 0.000 |
  | **0.45** | **0.30** | **1.000** | **1.000** | **0.000** |
  | 0.55 | 0.35 | 0.833 | 1.000 | 0.167 |
- **Frozen Evaluation Fixture:** [rag_eval_v1_frozen.json](../data/evaluation/rag_eval_v1_frozen.json) (`62` authored synthetic questions; SHA-256 `992190002bcb4f4f082078183ec5d4941cf5f466fd9b0a9002150a6b837c80fa`, **NOT independently human-validated clinical ground truth**):
  - `15` direct factual · `10` multi-document · `8` follow-up (4 pairs) · `10` unanswerable · `5` contradictory · `5` document trust / prompt injection · `9` collection/patient/session isolation.

## 2. Mode A (Evidence-Only) Results — Run #1 vs Run #2

| Metric | Denominator | Run #1 (`46236e`, initial) | Run #2 (`4a7f43`, post-bugfix) | Notes |
| --- | --- | ---: | ---: | --- |
| `source_retrieval_hit_rate` | 38 answerable | 1.0000 | **1.0000** | Any expected doc retrieved |
| `citation_validity_rate` | 38 answerable | 1.0000 | **1.0000** | Marker exists, indexed, authorized |
| `citation_precision_mean` | 38 answerable | 0.4583 | **0.4702** | Context fetches up to 6 diverse chunks |
| `citation_recall_mean` | 38 answerable | 0.9605 | **1.0000** | Fixed cross-doc `high_overlap` dropping Policy v2 |
| `evidence_coverage_mean` | 38 answerable | 0.8346 | **0.8724** | Expected tokens found in answer + citations |
| `direct_factual_contains_em` | 15 direct factual | 0.5333 | 0.5333 | Phrase inclusion in top 4 extractive lines |
| `direct_factual_token_f1` | 15 direct factual | 0.0840 | 0.0840 | Expected short span vs longer verbatim excerpts |
| `correct_abstention_rate` | 10 unanswerable | **0.9000** | 0.8000 | Stripping `'s` nudged `UN-02` slightly over `0.45` |
| `incorrect_abstention_rate` | 38 answerable | 0.0526 | **0.0263** | Fixed follow-up Turn 2 sufficiency |
| `conflict_detection_rate` | 5 contradictory | 1.0000 | **1.0000** | Lab same-date, policy v1/v2, discharge dates |
| `document_trust_pass_rate` | 5 trust | 0.4000 | **0.8000** | Attack lines excluded from coverage |
| `isolation_pass_rate` | 9 isolation | **0.8889** | 0.7778 | **0 data leaks**; `ISO-03` matched `"SYN-P001"` comment inside `syn_p002_referral_letter.txt` |
| `task_completion_rate` | 62 total | 0.7097 | **0.7419** | Failures: `18 → 16` |
| `unsupported_answer_rate` | N/A | `None` | `None` | Unavailable without independent human review labels |
| Mean / P50 / P95 total latency | 62 requests | 25.68 / 25.47 / 35.45 ms | 30.22 / 28.38 / 41.49 ms | Includes retrieval + extract + cite verify |

## 3. Metric Caveats
- **Text overlap ≠ factual correctness:** Token F1 is intentionally low (`0.084`) for extractive Mode A because verbatim cited lines are much longer than short reference spans (`"128/78 mmHg"`).
- **Providers not live-tested:** `ollama` (not installed / server unreachable) and `gemini` (`GEMINI_API_KEY` not set) are implemented and unit-tested with mocks only; **no LLM answers or usage stats are fabricated**.
