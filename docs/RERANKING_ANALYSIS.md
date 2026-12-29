# Cross-Encoder Reranking Analysis — CareTrace AI

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU, `max_length=512`). Base: Hybrid RRF (`run_20261228_100705_31cfa9`). Split: NFCorpus `dev` (324q, `test` locked).

- **32-Query CPU Pilot (`pool=50`, `batch=16`):** `all_windows_max_score` (`104.1` pairs/q) → `6,235.1 ms` mean / `8,834.1 ms` P95 (est. `33.7 min`); `candidate_passage_only` (`50.0` pairs/q) → `2,749.1 ms` mean / `3,939.4 ms` P95 (est. `14.9 min`).
- **Full `dev` Pool Sweep (`candidate_passage_only`, `batch=32`, offline score cache):**
  - `pool=10` (`run_20261228_102823_bf65c2`): `candR=0.1485`, `nDCG@10=0.3335`, `MRR@10=0.5599`, `Hit@5=0.6636`, `fails=109`
  - `pool=20`: `candR=0.1905`, `nDCG@10=0.3308`, `MRR@10=0.5593`, `R@10=0.1508`, `fails=110`
  - `pool=30`: `candR=0.2193`, `nDCG@10=0.3286`, `MRR@10=0.5524`, `Hit@5=0.6698`, `fails=107`
  - `pool=50`: `candR=0.2562`, `nDCG@10=0.3285`, `MRR@10=0.5501`, `fails=111`
- **Bootstrap Check (`pool=10` vs Hybrid RRF, 10,000 resamples):** `nDCG@10` diff `+0.0007` (`[-0.0075, +0.0086]`, `p=0.872` — **not significant**); `MRR@10` diff `+0.0092` (`[-0.0163, +0.0345]`, `p=0.4934` — **not significant**).
- **Decision:** Keep Hybrid RRF as default; expose Cross-Encoder (`pool=10`) as an optional toggle.
