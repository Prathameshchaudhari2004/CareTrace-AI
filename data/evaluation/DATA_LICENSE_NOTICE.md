# Dataset Attribution & License Notice

No real private patient information exists anywhere in this repository.

## 1. BEIR NFCorpus Evaluation Split Files (`nfcorpus_*`)

- **Included files:** Only the split query and relevance-judgment files (`nfcorpus_dev_queries.jsonl`, `nfcorpus_dev_qrels.tsv`, `nfcorpus_test_queries.jsonl`, `nfcorpus_test_qrels.tsv`) and `dataset_manifest.json` (~630 KB total). The full NFCorpus document corpus (`data/raw/`) is **not** committed; reproduce it via `scripts/download_nfcorpus.py`.
- **Source & Citation:**
  Boteva, V., Gholipour, D., Sokolov, A., & Riezler, S. (2016). *A Full-Text Learning to Rank Dataset for Medical Information Retrieval.* ECIR 2016. Distributed via BEIR (`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip`).
- **Terms of Use:** Free for **academic and research use**. Queries and relevance judgments derive from *NutritionFacts.org* links; commercial or non-academic reuse of *NutritionFacts.org*-derived content requires permission from *NutritionFacts.org*.

## 2. Synthetic Fixtures (`rag_*.json`, `../synthetic/*`)

All `rag_abstention_dev.json`, `rag_eval_v1_frozen.json`, `rag_eval_v2_independent.json`, and `data/synthetic/` documents are **100% fictional, author-generated educational fixtures** created by `scripts/generate_synthetic_docs.py`, `scripts/generate_phase5_fixtures.py`, `scripts/generate_multipage_scanned_pdf.py`, and `scripts/build_phase6_fixtures.py`. They contain no real patient records and are not clinically validated.
