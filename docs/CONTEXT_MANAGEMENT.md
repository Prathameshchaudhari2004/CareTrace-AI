# Context Management — CareTrace AI

Implementation: [context.py](../backend/app/generation/context.py) · Inspection endpoint: `GET /context/{request_id}`

## Responsibilities
1. **Strict Token Budgeting:** Supports `1024`, `2048` (default), and `4096` tokens (capped further by `model_max_context` when specified), reserving overhead for system prompt and bounded conversation history.
2. **Scope Enforcement:** Filters out any candidate failing `collection_id` or `patient_scope` (`reason="scope_mismatch"`), even before generation.
3. **Date Filtering:** Optional `date_from` / `date_to` excludes documents whose extracted report dates fall outside the requested window (`reason="out_of_date_range"`).
4. **Deduplication & Overlap Control:** Drops exact whitespace-normalized duplicates (`reason="duplicate_text"`) and near-duplicate chunks with Jaccard word overlap `>= 0.85` (`reason="high_overlap"`).
5. **Multi-Document Diversity:** Caps chunks per document (`max_chunks_per_doc=2`, `reason="max_chunks_per_doc"`) so one long PDF cannot crowd out other relevant records.
6. **Untrusted Content Wrapping:** Wraps every selected passage inside `<untrusted_evidence>...</untrusted_evidence>` delimiters so LLM prompts treat document text as inert data.
7. **Full Persistence & Audit Trail:** Every request persists `selected_chunks`, `excluded_chunks` (with exact reason), `token_budget`, `tokens_used`, `remaining_tokens`, `retrieval_strategy`, and stage timings to SQLite `rag_contexts`.

