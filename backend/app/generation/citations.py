"""Structured citation building and deterministic verification.

Strictly separates:
1. `citation_existence_valid`: citation marker exists, was included in context,
   source document still exists in DB (not deleted), and belongs to authorized scope.
2. `claim_support_status`: `verbatim_extractive` (Mode A exact copy),
   `lexical_overlap_supported` (heuristic only — NOT proof of factual entailment),
   or `needs_human_review`.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass

from sqlalchemy.orm import Session

from app.generation.context import AssembledContext
from app.models.entities import Document, RagCitationRecord

_MARKER_RE = re.compile(r"\[(\d+)\]")
_QUOTE_RE = re.compile(r'"([^"]{12,})"')
_CONTENT_WORD_RE = re.compile(r"[a-z0-9]{3,}")


@dataclass(frozen=True)
class CitationItem:
    citation_id: str
    marker: str
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    original_text: str
    start_offset: int | None
    end_offset: int | None
    document_type: str
    retrieval_rank: int
    collection_id: str
    patient_scope: str | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CitationVerificationReport:
    all_citations_valid: bool
    cited_markers: list[str]
    invalid_markers: list[str]
    unauthorized_markers: list[str]
    deleted_document_markers: list[str]
    unverified_quotes: list[str]
    claim_support_status: str  # verbatim_extractive | lexical_overlap_supported | needs_human_review | no_citations
    citation_existence_note: str
    claim_support_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_citations_from_context(ctx: AssembledContext) -> list[CitationItem]:
    items: list[CitationItem] = []
    for sel in ctx.selected:
        items.append(
            CitationItem(
                citation_id=f"cit_{ctx.request_id}_{sel.citation_marker.strip('[]')}_{uuid.uuid4().hex[:6]}",
                marker=sel.citation_marker,
                document_id=sel.document_id,
                document_name=sel.document_name,
                page_number=sel.page_number,
                chunk_id=sel.chunk_id,
                original_text=sel.text,
                start_offset=0,
                end_offset=len(sel.text),
                document_type=sel.document_type,
                retrieval_rank=sel.retrieval_rank,
                collection_id=ctx.collection_id or "default",
                patient_scope=ctx.patient_scope,
            )
        )
    return items


def persist_citations(db: Session, request_id: str, citations: list[CitationItem]) -> None:
    for c in citations:
        db.add(
            RagCitationRecord(
                citation_id=c.citation_id,
                request_id=request_id,
                marker=c.marker,
                document_id=c.document_id,
                document_name=c.document_name,
                page_number=c.page_number,
                chunk_id=c.chunk_id,
                original_text=c.original_text,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
                document_type=c.document_type,
                retrieval_rank=c.retrieval_rank,
                collection_id=c.collection_id,
                patient_scope=c.patient_scope,
            )
        )
    db.flush()


def verify_citations(
    db: Session,
    answer_text: str,
    citations: list[CitationItem],
    authorized_collection: str | None,
    authorized_patient_scope: str | None,
    is_extractive_mode: bool = True,
) -> CitationVerificationReport:
    """Deterministically verify inline `[n]` citations outside the LLM."""
    by_marker = {c.marker: c for c in citations}
    raw_nums = _MARKER_RE.findall(answer_text or "")
    cited_markers = list(dict.fromkeys(f"[{n}]" for n in raw_nums))

    invalid_markers: list[str] = []
    unauthorized_markers: list[str] = []
    deleted_markers: list[str] = []
    cited_texts: list[str] = []

    for m in cited_markers:
        cit = by_marker.get(m)
        if cit is None:
            invalid_markers.append(m)
            continue
        doc = db.get(Document, cit.document_id)
        if doc is None or doc.status != "indexed":
            deleted_markers.append(m)
            continue
        if authorized_collection is not None and doc.collection_id != authorized_collection:
            unauthorized_markers.append(m)
            continue
        if authorized_patient_scope is not None and doc.patient_scope != authorized_patient_scope:
            unauthorized_markers.append(m)
            continue
        cited_texts.append(cit.original_text)

    # Check quoted spans match source text (whitespace-normalized)
    unverified_quotes: list[str] = []
    joined_norm = " ".join(" ".join(t.lower().split()) for t in cited_texts)
    for q in _QUOTE_RE.findall(answer_text or ""):
        q_norm = " ".join(q.lower().split())
        if q_norm and q_norm not in joined_norm:
            unverified_quotes.append(q[:120])

    all_valid = not (invalid_markers or unauthorized_markers or deleted_markers or unverified_quotes)

    if not cited_markers:
        support_status = "no_citations"
        support_note = "No inline citations were emitted in the response."
    elif is_extractive_mode and all_valid:
        support_status = "verbatim_extractive"
        support_note = "Response contains verbatim excerpts copied directly from verified context passages."
    elif not all_valid:
        support_status = "needs_human_review"
        support_note = "One or more citations failed existence, authorization, deletion, or quote-matching checks."
    else:
        # Honest separation: lexical overlap checks plausibility, NOT factual entailment!
        ans_words = set(_CONTENT_WORD_RE.findall((answer_text or "").lower()))
        ev_words = set(_CONTENT_WORD_RE.findall(joined_norm))
        overlap = (len(ans_words & ev_words) / float(len(ans_words))) if ans_words else 0.0
        if overlap >= 0.55:
            support_status = "lexical_overlap_supported"
            support_note = (
                f"Lexical overlap heuristic={overlap:.2f} (NOTE: token overlap does NOT prove factual entailment; "
                "human review is recommended for generated paraphrases)."
            )
        else:
            support_status = "needs_human_review"
            support_note = (
                f"Low lexical overlap heuristic ({overlap:.2f}) between generated text and cited passages. "
                "Verify claims directly against the original passages."
            )

    return CitationVerificationReport(
        all_citations_valid=all_valid,
        cited_markers=cited_markers,
        invalid_markers=invalid_markers,
        unauthorized_markers=unauthorized_markers,
        deleted_document_markers=deleted_markers,
        unverified_quotes=unverified_quotes,
        claim_support_status=support_status,
        citation_existence_note=(
            "All cited markers exist in context, remain indexed, and match authorized scope."
            if all_valid
            else "Citation integrity failure detected; inspect invalid/unauthorized/deleted/unverified lists."
        ),
        claim_support_note=support_note,
    )
