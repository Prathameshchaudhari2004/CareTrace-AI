# RAG Architecture — CareTrace AI (Phase 5)

```mermaid
flowchart TD
    Q[User Question] --> V[Input & Scope Validation]
    V --> S[Session Auth + Follow-Up Resolution]
    S --> RET["Hybrid RRF Retrieval (default: clinical_combined BM25 + all-MiniLM-L6-v2, k=30, d=100)"]
    RET --> OPT["Optional Cross-Encoder Rerank (pool=10)"]
    OPT --> EXT[Structured Extraction & Conflict Detection]
    EXT --> CTX["Context Manager (1024 / 2048 / 4096 token budget, dedup, overlap, diversity)"]
    CTX --> SUF["Evidence Sufficiency Gate + Untrusted-Instruction Scanner"]
    SUF -->|Insufficient| ABS[Insufficient Evidence Abstention]
    SUF -->|Sufficient / Conflicting| GEN["Answer Generation: Mode A Extractive | Mode B Ollama | Mode C Gemini"]
    GEN --> CIT["Deterministic Citation Verifier (outside LLM)"]
    CIT --> OUT["Structured Response + Persistent Context & Citations + Stage Timings"]
```

## Module Layout (`backend/app/generation/`)
- [pipeline.py](../backend/app/generation/pipeline.py) — orchestrates all 11 steps, reuses `UnifiedIndexManager` (zero duplicate retrieval code).
- [providers.py](../backend/app/generation/providers.py) — `ExtractiveEvidenceProvider` (default), `OllamaProvider` (local optional), `GeminiProvider` (cloud optional with explicit consent gate, timeouts, bounded retries).
- [context.py](../backend/app/generation/context.py) — token budgeting, deduplication, Jaccard overlap filtering, doc-spread cap, date filtering, full audit trail persisted to SQLite `rag_contexts`.
- [citations.py](../backend/app/generation/citations.py) — inline `[n]` citation records persisted to `rag_citations`, deterministic existence/auth/deletion/quote checks separated from claim support.
- [sessions.py](../backend/app/generation/sessions.py) — SQLite sessions with TTL expiration, owner/collection/patient scope enforcement, reset/delete, and deterministic pronoun follow-up resolution.
- [extraction.py](../backend/app/generation/extraction.py) — rule-grounded extraction for synthetic lab rows, medication summaries, referral headers, and policy windows with verbatim provenance spans.
- [conflicts.py](../backend/app/generation/conflicts.py) — detects same-date lab contradictions, conflicting policy windows, and discharge-date mismatches while separating serial `change_over_time` trends.
- [sufficiency.py](../backend/app/generation/sufficiency.py) — transparent lexical-coverage + dense-cosine + explicit-ID gate and prompt-injection pattern scanner.

## Explicit Response States
`answered` · `evidence_only` · `insufficient_evidence` · `conflicting_evidence` · `clarification_required` · `provider_unavailable` · `access_denied`.

Raw retrieval scores (BM25, cosine, RRF, cross-encoder logits) are **never** converted into fake confidence percentages.
