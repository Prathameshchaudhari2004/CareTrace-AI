# Dataset Documentation — CareTrace AI

CareTrace AI strictly separates **public retrieval benchmark data** from **synthetic clinical demonstration documents**. No real private patient data is used anywhere in this repository.

## 1. Public Benchmark: BEIR NFCorpus

- **Source URL:** `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip`
- **Archive Size:** 2,448,432 bytes (~2.33 MiB)
- **SHA-256:** `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`
- **Acquisition Script:** [download_nfcorpus.py](../scripts/download_nfcorpus.py)
- **Machine-Readable Manifest:** [dataset_manifest.json](../data/evaluation/dataset_manifest.json)
- **Original Paper / Citation:**
  > Boteva, V., Gholipour, D., Sokolov, A., & Riezler, S. (2016). *A Full-Text Learning to Rank Dataset for Medical Information Retrieval.* ECIR 2016.

### License & Terms of Use
NFCorpus is **free for academic and research use**. Queries and relevance judgments were derived from *NutritionFacts.org* links; corpus documents are predominantly PubMed biomedical abstracts. Commercial or non-academic reuse of *NutritionFacts.org*-derived content requires contacting *NutritionFacts.org*.

### Verified Corpus Statistics
| Property | Value |
| --- | ---: |
| Documents (`corpus.jsonl`) | 3,633 |
| Empty titles / empty texts | 0 / 0 |
| Mean word count (title + text) | 233.77 |
| Median word count | 237 |
| Min / Max word count | 17 / 1,481 |
| Total queries file (`queries.jsonl`) | 3,237 |

### Official Splits & Zero-Leakage Protocol
| Split | Queries | Qrel Pairs | Grade `1` | Grade `2` | Avg Rel / Query | Min / Max Rel | Role in CareTrace AI |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `train` | 2,590 | 110,575 | 110,575 | 0 | 42.69 | 1 / 1,363 | Unused in Phase 1–2 (reserved if needed) |
| `dev` | 324 | 11,385 | 10,864 | 521 | 35.14 | 1 / 919 | **Experimentation, failure analysis, and tuning** |
| `test` | 323 | 12,334 | 11,758 | 576 | 38.19 | 1 / 475 | **Held-out test split (evaluated once: `run_20261229_143058_36f82e`)** |

- Verified query ID overlap: `train/dev = 0`, `train/test = 0`, `dev/test = 0`.
- Missing corpus IDs or missing query IDs across all splits: `0`.

### Relevance Judgment Structure
- `1`: Indirectly linked/relevant abstract.
- `2`: Directly linked/highly relevant abstract.
- Unlisted `(query, doc)` pairs are treated as unjudged/non-relevant during metric computation.

### Critical Limitations
1. **Scientific abstracts are NOT patient EHR records:** PubMed nutrition abstracts differ markedly in style, abbreviations, formatting, and privacy requirements from hospital discharge summaries, lab tables, or insurance claims.
2. **Incomplete judgments:** Some topically relevant papers (e.g., query `formaldehyde` retrieving `MED-4126: Formaldehyde, aspartame, and migraines`) may be unjudged in qrels and thus counted as misses.
3. **High average relevant docs per query (35.14 in `dev`):** Even a perfect oracle ranking only 5 or 10 documents cannot reach Recall@5/10 = 1.0. For `dev`:
   - **Oracle Recall@5 ceiling:** `0.4351`
   - **Oracle Recall@10 ceiling:** `0.6006`
4. **Consumer queries vs scientific vocabulary:** Queries include brand names (`Eggbeaters`, `Prozac`, `pneumovax`), people (`Dr. David Spence`), common food names (`dulse`, `rutabagas`), and misspellings (`quercitin`).

## 2. Synthetic Clinical Demonstration Dataset

Generated reproducibly via [generate_synthetic_docs.py](../scripts/generate_synthetic_docs.py) into `data/synthetic/` (`synthetic_manifest.json`). Every file is watermarked `SYNTHETIC DEMONSTRATION DOCUMENT — FICTIONAL DATA — NOT A REAL PATIENT RECORD`.

| Filename | Collection | Patient Scope | Type | Purpose |
| --- | --- | --- | --- | --- |
| `syn_p001_discharge_summary.pdf` | `synthetic_demo` | `SYN-P001` | Discharge summary (2 pages) | Multi-page PDF extraction & chunking |
| `syn_p001_lab_report.csv` | `synthetic_demo` | `SYN-P001` | Lab panel (CSV) | Structured tabular ingestion |
| `syn_p001_prescription_summary.txt` | `synthetic_demo` | `SYN-P001` | Medication summary | TXT extraction & scope testing |
| `syn_p002_referral_letter.txt` | `synthetic_demo` | `SYN-P002` | Referral letter | Patient-isolation negative test |
| `syn_insurance_claim_policy.pdf` | `policy_demo` | `None` | Insurance policy (2 pages) | Operations policy retrieval |
| `syn_hospital_documentation_policy.pdf` | `policy_demo` | `None` | Documentation policy | Includes inert prompt-injection test text |
| `syn_p002_scanned_lab_note.png` | `synthetic_demo` | `SYN-P002` | Scanned lab image (PNG) | OCR fallback / graceful unavailability test |

These files are **never** included in NFCorpus benchmark evaluations.
