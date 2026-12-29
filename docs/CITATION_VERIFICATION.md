# Citation Verification — CareTrace AI

Implementation: [citations.py](../backend/app/generation/citations.py) · Inspection endpoint: `GET /citations/{citation_id}`

## Structured Citation Schema
Each selected chunk receives a persisted `CitationItem`:
- `citation_id`, `marker` (`[1]`, `[2]`, ...)
- `document_id`, `document_name`, `document_type`, `page_number`, `chunk_id`
- `original_text`, `start_offset`, `end_offset`
- `retrieval_rank`, `collection_id`, `patient_scope`

## Deterministic Verification Checks (Outside Any LLM)
1. **Marker existence:** Flags fabricated markers (e.g., `[99]`) not present in the generation context (`invalid_markers`).
2. **Live document check:** Queries SQLite `documents` table — deleted or non-indexed documents cannot be cited (`deleted_document_markers`).
3. **Authorization check:** Verifies cited document's `collection_id` and `patient_scope` match the request's authorized scope (`unauthorized_markers`).
4. **Quoted span check:** Verifies quoted strings (`"..."`, `>= 12` chars) appear verbatim (whitespace-normalized) inside cited source passages (`unverified_quotes`).

## Separation of Existence vs Claim Support
- `all_citations_valid` verifies **provenance integrity only**.
- `claim_support_status` reports honestly:
  - `verbatim_extractive`: Mode A copied verbatim excerpts from verified context passages.
  - `lexical_overlap_supported`: LLM paraphrase shares `>= 0.55` content-word overlap with cited passages (**heuristic only — NOT proof of factual entailment**).
  - `needs_human_review`: integrity error or low lexical overlap.
  - `no_citations`: response emitted no `[n]` markers.

