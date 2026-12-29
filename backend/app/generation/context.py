"""Context management service with token budgeting, deduplication, and full auditability."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass

from sqlalchemy.orm import Session

from app.chunking.base import estimate_tokens
from app.models.entities import RagContextRecord

_WORD_RE = re.compile(r"[a-z0-9]+")


def _jaccard_overlap(text_a: str, text_b: str) -> float:
    sa = set(_WORD_RE.findall(text_a.lower()))
    sb = set(_WORD_RE.findall(text_b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


@dataclass(frozen=True)
class CandidateChunk:
    document_id: str
    document_name: str
    title: str
    page_number: int
    chunk_id: str
    text: str
    document_type: str
    source_type: str
    collection_id: str
    patient_scope: str | None
    retrieval_rank: int
    retrieval_score: float
    score_type: str
    report_dates: list[str]
    bm25_rank: int | None = None
    dense_rank: int | None = None
    dense_score: float | None = None


@dataclass(frozen=True)
class SelectedChunkRecord:
    citation_marker: str
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    document_type: str
    retrieval_rank: int
    token_estimate: int
    text: str


@dataclass(frozen=True)
class ExcludedChunkRecord:
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    retrieval_rank: int
    token_estimate: int
    reason: str  # scope_mismatch | out_of_date_range | duplicate_text | high_overlap | max_chunks_per_doc | token_budget_exceeded


@dataclass(frozen=True)
class AssembledContext:
    request_id: str
    session_id: str | None
    collection_id: str | None
    patient_scope: str | None
    retrieval_strategy: str
    token_budget: int
    history_tokens: int
    system_overhead_tokens: int
    tokens_used: int
    remaining_tokens: int
    selected: list[SelectedChunkRecord]
    excluded: list[ExcludedChunkRecord]
    assembled_prompt_text: str

    def to_dict(self) -> dict:
        return asdict(self)


SUPPORTED_BUDGETS = (1024, 2048, 4096)


def assemble_context(
    candidates: list[CandidateChunk],
    query: str,
    resolved_query: str,
    retrieval_strategy: str,
    token_budget: int = 2048,
    collection_id: str | None = None,
    patient_scope: str | None = None,
    session_id: str | None = None,
    history_text: str = "",
    max_chunks_per_doc: int = 2,
    overlap_threshold: float = 0.85,
    date_from: str | None = None,
    date_to: str | None = None,
    system_overhead_tokens: int = 160,
    model_max_context: int | None = None,
) -> AssembledContext:
    """Select diverse, deduplicated, authorized evidence within strict token budget."""
    request_id = f"ctx_{uuid.uuid4().hex[:16]}"
    effective_budget = min(token_budget, model_max_context) if model_max_context else token_budget
    history_tokens = estimate_tokens(history_text)
    available = max(0, effective_budget - system_overhead_tokens - history_tokens)

    selected: list[SelectedChunkRecord] = []
    excluded: list[ExcludedChunkRecord] = []
    seen_texts: set[str] = set()
    doc_counts: dict[str, int] = {}
    used_for_evidence = 0

    # Balance relevance with diversity: allow up to `max_chunks_per_doc` first, preserving rank order
    for cand in sorted(candidates, key=lambda c: c.retrieval_rank):
        tok = estimate_tokens(cand.text) + 24  # reserve header/marker overhead
        norm_key = " ".join(cand.text.lower().split())

        if collection_id is not None and cand.collection_id != collection_id:
            excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "scope_mismatch"))
            continue
        if patient_scope is not None and cand.patient_scope != patient_scope:
            excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "scope_mismatch"))
            continue

        if (date_from or date_to) and cand.report_dates:
            in_range = any(
                (date_from is None or d >= date_from) and (date_to is None or d <= date_to)
                for d in cand.report_dates
            )
            if not in_range:
                excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "out_of_date_range"))
                continue

        if norm_key in seen_texts:
            excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "duplicate_text"))
            continue

        # Only collapse near-duplicate overlapping windows from the SAME document!
        # Two DIFFERENT documents with high word overlap may be versioned policy
        # revisions or contradictory addenda (e.g., "5 business days" vs "10 business days").
        if any(s.document_id == cand.document_id and _jaccard_overlap(cand.text, s.text) >= overlap_threshold for s in selected):
            excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "high_overlap"))
            continue

        if doc_counts.get(cand.document_id, 0) >= max_chunks_per_doc:
            excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "max_chunks_per_doc"))
            continue

        if used_for_evidence + tok > available:
            excluded.append(ExcludedChunkRecord(cand.document_id, cand.document_name, cand.page_number, cand.chunk_id, cand.retrieval_rank, tok, "token_budget_exceeded"))
            continue

        marker = f"[{len(selected) + 1}]"
        selected.append(
            SelectedChunkRecord(
                citation_marker=marker,
                document_id=cand.document_id,
                document_name=cand.document_name,
                page_number=cand.page_number,
                chunk_id=cand.chunk_id,
                document_type=cand.document_type,
                retrieval_rank=cand.retrieval_rank,
                token_estimate=tok,
                text=cand.text,
            )
        )
        seen_texts.add(norm_key)
        doc_counts[cand.document_id] = doc_counts.get(cand.document_id, 0) + 1
        used_for_evidence += tok

    blocks = [
        f"{s.citation_marker} Source: {s.document_name} (doc_id={s.document_id}, page={s.page_number}, type={s.document_type})\n"
        f"<untrusted_evidence>\n{s.text}\n</untrusted_evidence>"
        for s in selected
    ]
    assembled_prompt = "\n\n".join(blocks)
    total_used = system_overhead_tokens + history_tokens + used_for_evidence
    remaining = max(0, effective_budget - total_used)

    return AssembledContext(
        request_id=request_id,
        session_id=session_id,
        collection_id=collection_id,
        patient_scope=patient_scope,
        retrieval_strategy=retrieval_strategy,
        token_budget=effective_budget,
        history_tokens=history_tokens,
        system_overhead_tokens=system_overhead_tokens,
        tokens_used=total_used,
        remaining_tokens=remaining,
        selected=selected,
        excluded=excluded,
        assembled_prompt_text=assembled_prompt,
    )


def persist_context_record(
    db: Session,
    ctx: AssembledContext,
    query_text: str,
    resolved_query: str,
    response_state: str,
    timings: dict,
) -> None:
    record = RagContextRecord(
        request_id=ctx.request_id,
        session_id=ctx.session_id,
        collection_id=ctx.collection_id,
        patient_scope=ctx.patient_scope,
        query_text=query_text,
        resolved_query=resolved_query,
        retrieval_strategy=ctx.retrieval_strategy,
        token_budget=ctx.token_budget,
        tokens_used=ctx.tokens_used,
        remaining_tokens=ctx.remaining_tokens,
        selected_chunks_json=json.dumps([asdict(s) for s in ctx.selected]),
        excluded_chunks_json=json.dumps([asdict(e) for e in ctx.excluded]),
        response_state=response_state,
        timings_json=json.dumps(timings),
    )
    db.add(record)
    db.flush()
