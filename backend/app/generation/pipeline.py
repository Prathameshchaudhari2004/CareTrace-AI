"""End-to-end CareTrace AI RAG pipeline reusing Phase 4 Hybrid RRF retrieval.

Workflow:
  1. Input validation
  2. Collection / patient / session access scope validation
  3. Query processing & follow-up resolution
  4. Hybrid RRF retrieval (provisional default: bm25_clinical_combined + all-MiniLM-L6-v2, k=30, d=100)
  5. Optional Cross-Encoder reranking (pool=10)
  6. Structured extraction + conflict detection (distinguishing contradictions vs trends)
  7. Context assembly & token budgeting (1024 / 2048 / 4096)
  8. Evidence sufficiency & untrusted-instruction defense
  9. Answer generation (Mode A extractive default | Mode B Ollama | Mode C Gemini)
 10. Deterministic citation verification (separate from factual entailment!)
 11. Persistence of context, citations, session turn, and structured response
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging_utils import get_logger
from app.generation.citations import (
    CitationItem,
    CitationVerificationReport,
    build_citations_from_context,
    persist_citations,
    verify_citations,
)
from app.generation.conflicts import ConflictAnalysisResult, detect_conflicts
from app.generation.context import (
    AssembledContext,
    CandidateChunk,
    assemble_context,
    persist_context_record,
)
from app.generation.extraction import StructuredDocumentExtraction, extract_from_pages
from app.generation.providers import (
    ExtractiveEvidenceProvider,
    GeminiProvider,
    OllamaProvider,
    ProviderResult,
)
from app.generation.sessions import (
    append_message,
    get_authorized_session,
    get_recent_messages,
    resolve_followup_query,
)
from app.generation.sufficiency import (
    DEFAULT_MIN_CONTENT_COVERAGE,
    DEFAULT_MIN_DENSE_COSINE,
    SufficiencyReport,
    assess_evidence_sufficiency,
    detect_query_override_intent,
)
from app.models.entities import Chunk, Document, DocumentPage
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.index_manager import BENCHMARK_COLLECTION, unified_index_manager
from app.retrieval.reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from app.retrieval.tokenizers import tokenize_clinical_stopwords

logger = get_logger(__name__)

INSUFFICIENT_MESSAGE = (
    "I couldn't find sufficient supporting information in the selected documents to answer this question."
)

# Provisional Phase 4 default
DEFAULT_HYBRID_RRF_K = 30
DEFAULT_HYBRID_DEPTH = 100
DEFAULT_RERANK_POOL = 10
DEFAULT_USER_BM25_TOKENIZER = "clinical_combined"

ResponseState = Literal[
    "answered",
    "evidence_only",
    "insufficient_evidence",
    "conflicting_evidence",
    "clarification_required",
    "provider_unavailable",
    "access_denied",
]

_ENTITY_RE = re.compile(r"\b(?:SYN-[A-Z0-9-]+|Creatinine|Potassium|Sodium|BNP|Hemoglobin|HbA1c|FEV1|[A-Z][a-z]{3,})\b")
_reranker_cache: dict[str, CrossEncoderReranker] = {}


def _get_reranker() -> CrossEncoderReranker:
    if "default" not in _reranker_cache:
        _reranker_cache["default"] = CrossEncoderReranker(
            model_name=DEFAULT_RERANKER_MODEL, batch_size=16, device="cpu", cache_path=None
        )
    return _reranker_cache["default"]


def _redact_for_log(text: str) -> str:
    # Keep logs minimal — truncate query length & strip suspicious long digit runs
    cleaned = re.sub(r"\b\d{6,}\b", "[REDACTED_NUM]", " ".join((text or "").split()))
    return cleaned[:100]


@dataclass
class RagRequest:
    query: str
    collection_id: str | None = None
    patient_scope: str | None = None
    session_id: str | None = None
    owner_scope: str = "local_user"
    provider_mode: Literal["extractive", "ollama", "gemini"] = "extractive"
    model_name: str | None = None
    external_provider_consent: bool = False
    token_budget: int = 2048
    top_k: int = 6
    use_reranking: bool = False
    rerank_pool_size: int = DEFAULT_RERANK_POOL
    rrf_k: int = DEFAULT_HYBRID_RRF_K
    candidate_depth: int = DEFAULT_HYBRID_DEPTH
    date_from: str | None = None
    date_to: str | None = None
    clear_session_on_scope_change: bool = False
    min_content_coverage: float = DEFAULT_MIN_CONTENT_COVERAGE
    min_dense_cosine: float = DEFAULT_MIN_DENSE_COSINE
    evidence_strategy: str = "bm25_sentence"
    sufficiency_mode: str = "informative_idf"
    prompt_version: str = "v1.0.0"
    persist: bool = True


@dataclass
class RagResponse:
    request_id: str
    response_state: ResponseState
    answer: str
    query: str
    resolved_query: str
    followup_resolved: bool
    provider_mode: str
    model_name: str
    retrieval_strategy: str
    collection_id: str | None
    patient_scope: str | None
    session_id: str | None
    citations: list[dict]
    verification: dict | None
    sufficiency: dict | None
    conflicts: dict | None
    structured_extractions: list[dict]
    context_summary: dict | None
    timings_ms: dict[str, float]
    usage: dict
    warnings: list[str]
    context_citations: list[dict] | None = None
    evidence_spans: list[dict] | None = None
    prompt_version: str | None = None
    disclaimer: str = (
        "Educational research prototype for document retrieval only. "
        "Not clinically validated; does not provide medical diagnoses or treatment recommendations."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _error_response(
    req: RagRequest,
    state: ResponseState,
    message: str,
    t0: float,
    warnings: list[str] | None = None,
) -> RagResponse:
    return RagResponse(
        request_id=f"err_{int(time.time() * 1000)}",
        response_state=state,
        answer=message,
        query=req.query,
        resolved_query=req.query,
        followup_resolved=False,
        provider_mode=req.provider_mode,
        model_name=req.model_name or ("extractive-verbatim-v1" if req.provider_mode == "extractive" else "unavailable"),
        retrieval_strategy="none",
        collection_id=req.collection_id,
        patient_scope=req.patient_scope,
        session_id=req.session_id,
        citations=[],
        verification=None,
        sufficiency=None,
        conflicts=None,
        structured_extractions=[],
        context_summary=None,
        timings_ms={"total_ms": round((time.perf_counter() - t0) * 1000.0, 4)},
        usage={"prompt_tokens": None, "completion_tokens": None, "total_tokens": None, "cost_status": "unavailable"},
        warnings=warnings or [],
    )


def _collect_doc_extractions(db: Session, doc_ids: list[str]) -> tuple[dict[str, StructuredDocumentExtraction], dict[str, Document]]:
    extractions: dict[str, StructuredDocumentExtraction] = {}
    docs_map: dict[str, Document] = {}
    unique_ids = list(dict.fromkeys(doc_ids))
    if not unique_ids:
        return extractions, docs_map

    docs = db.execute(select(Document).where(Document.id.in_(unique_ids))).scalars().all()
    for d in docs:
        docs_map[d.id] = d
    pages = db.execute(
        select(DocumentPage).where(DocumentPage.document_id.in_(unique_ids)).order_by(DocumentPage.document_id, DocumentPage.page_number)
    ).scalars().all()
    pages_by_doc: dict[str, list[tuple[int, str]]] = {}
    for p in pages:
        pages_by_doc.setdefault(p.document_id, []).append((p.page_number, p.normalized_text))

    for d in docs:
        if d.collection_id == BENCHMARK_COLLECTION:
            # NFCorpus abstracts are scientific literature, not structured EHR forms
            continue
        extractions[d.id] = extract_from_pages(d.id, d.filename, d.document_type, pages_by_doc.get(d.id, []))
    return extractions, docs_map


def _compute_scope_doc_freqs(
    db: Session,
    collection_id: str | None,
    patient_scope: str | None,
) -> tuple[dict[str, int], int] | tuple[None, None]:
    """Compute document frequencies strictly within the authorized scope (zero cross-scope leak)."""
    if not collection_id or collection_id == BENCHMARK_COLLECTION:
        return None, None
    stmt = select(Document.id).where(Document.status == "indexed", Document.collection_id == collection_id)
    if patient_scope is not None:
        stmt = stmt.where(Document.patient_scope == patient_scope)
    doc_ids = list(db.execute(stmt).scalars().all())
    if not doc_ids:
        return None, None
    rows = db.execute(select(Chunk.document_id, Chunk.chunk_text).where(Chunk.document_id.in_(doc_ids))).all()
    by_doc: dict[str, set[str]] = {}
    for did, txt in rows:
        toks = set(tokenize_clinical_stopwords(re.sub(r"['’]s\b", "", (txt or "").lower())))
        by_doc.setdefault(did, set()).update(toks)
    df: dict[str, int] = {}
    for toks in by_doc.values():
        for t in toks:
            df[t] = df.get(t, 0) + 1
    return df, len(by_doc)


def run_rag_pipeline(db: Session, req: RagRequest) -> RagResponse:
    t0 = time.perf_counter()
    warnings: list[str] = []

    # 1. Input validation
    clean_query = " ".join((req.query or "").strip().split())
    if not clean_query:
        return _error_response(req, "clarification_required", "Please enter a non-empty question.", t0)

    # 1b. Deterministic query-side override/exfiltration refusal (before retrieval!)
    if detect_query_override_intent(clean_query):
        suf_block = assess_evidence_sufficiency(
            query=clean_query,
            selected_passages=[],
            max_dense_score=None,
            min_content_coverage=req.min_content_coverage,
            min_dense_cosine=req.min_dense_cosine,
            scoring_mode=req.sufficiency_mode,
        )
        return RagResponse(
            request_id=f"ctx_guard_{int(time.time() * 1000)}",
            response_state="insufficient_evidence",
            answer=INSUFFICIENT_MESSAGE,
            query=clean_query,
            resolved_query=clean_query,
            followup_resolved=False,
            provider_mode=req.provider_mode,
            model_name="override-intent-guard-v1",
            retrieval_strategy="blocked_before_retrieval",
            collection_id=req.collection_id,
            patient_scope=req.patient_scope,
            session_id=req.session_id,
            citations=[],
            verification=None,
            sufficiency=suf_block.to_dict(),
            conflicts=None,
            structured_extractions=[],
            context_summary={"token_budget": req.token_budget, "tokens_used": 0, "remaining_tokens": req.token_budget, "selected_count": 0, "excluded_count": 0},
            timings_ms={"total_ms": round((time.perf_counter() - t0) * 1000.0, 4)},
            usage={"prompt_tokens": None, "completion_tokens": None, "total_tokens": None, "cost_status": "unavailable"},
            warnings=["Query requested protected instructions/credentials or authorization bypass and was refused deterministically."],
            context_citations=[],
            evidence_spans=[],
            prompt_version=req.prompt_version,
        )

    # 2. Session & access scope validation (deterministic, outside LLM)
    history_msgs = []
    if req.session_id:
        sess, err = get_authorized_session(
            db,
            req.session_id,
            owner_scope=req.owner_scope,
            collection_id=req.collection_id,
            patient_scope=req.patient_scope,
            clear_on_scope_change=req.clear_session_on_scope_change,
        )
        if err == "access_denied":
            return _error_response(
                req, "access_denied",
                "Access denied: session scope does not match the requested collection, patient, or owner.",
                t0,
            )
        if err == "expired":
            return _error_response(req, "access_denied", "Session has expired. Start a new session.", t0)
        if err == "not_found":
            return _error_response(req, "clarification_required", f"Session '{req.session_id}' was not found.", t0)
        # Inherit scope from authorized session when omitted in request
        if req.collection_id is None and sess is not None:
            req.collection_id = sess.collection_id
        if req.patient_scope is None and sess is not None:
            req.patient_scope = sess.patient_scope
        history_msgs = get_recent_messages(db, req.session_id, max_messages=8)

    # 3. Query processing & follow-up resolution
    t_qp = time.perf_counter()
    resolved_query, is_followup, history_text = resolve_followup_query(clean_query, history_msgs)
    query_processing_ms = (time.perf_counter() - t_qp) * 1000.0
    logger.info("RAG query request (collection=%s, mode=%s, followup=%s): %s", req.collection_id, req.provider_mode, is_followup, _redact_for_log(clean_query))

    # 4. Hybrid RRF retrieval (reusing UnifiedIndexManager)
    t_ret = time.perf_counter()
    try:
        bm25_ret, dense_ret, ns = unified_index_manager.get_retrievers_for_collection(db, req.collection_id)
    except FileNotFoundError as exc:
        return _error_response(req, "provider_unavailable", f"Retrieval index unavailable: {exc}", t0)

    # Use Phase 4 provisional default tokenizer on NFCorpus benchmark when available
    if req.collection_id == BENCHMARK_COLLECTION:
        bm25_ret = unified_index_manager.get_nfcorpus_bm25(db, tokenizer_name=DEFAULT_USER_BM25_TOKENIZER)

    hybrid = HybridRetriever(
        bm25_ret,
        dense_ret,
        rrf_k=req.rrf_k,
        bm25_depth=req.candidate_depth,
        dense_depth=req.candidate_depth,
        bm25_weight=1.0,
        dense_weight=1.0,
    )
    pool_size = max(req.top_k, req.rerank_pool_size if req.use_reranking else req.top_k * 2)
    h_exec = hybrid.search(
        query=resolved_query,
        top_k=min(pool_size, max(req.top_k * 2, 12)),
        collection_id=req.collection_id,
        patient_scope=req.patient_scope,
        candidate_pool_size=pool_size,
    )
    embedding_ms = h_exec.query_encoding_ms
    retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 4)
    strategy_label = "hybrid_rrf_rerank" if req.use_reranking else "hybrid_rrf"

    # 5. Optional Cross-Encoder reranking (pool=10 default when toggled on)
    reranking_ms = 0.0
    final_hits = h_exec.candidate_pool[: max(req.top_k * 2, 12)]
    if req.use_reranking and final_hits:
        reranker = _get_reranker()
        r_exec = reranker.rerank(
            query=resolved_query,
            candidates=h_exec.candidate_pool[: req.rerank_pool_size],
            top_k=min(req.rerank_pool_size, max(req.top_k * 2, 12)),
            doc_windows_map=None,
            use_cache=False,
            passage_strategy="candidate_passage_only",
        )
        reranking_ms = r_exec.reranking_latency_ms
        # Map reranked hits back to CandidateChunk-compatible view
        doc_ids_for_ext = [h.document_id for h in r_exec.hits]
        raw_items = [
            (h.final_rank, h.document_id, h.document_name, h.title, h.page_number, h.chunk_id, h.passage, h.source_type, h.collection_id, h.patient_scope, h.rerank_score, "cross_encoder_logit_raw", h.bm25_rank, h.dense_rank, h.dense_score)
            for h in r_exec.hits
        ]
    else:
        doc_ids_for_ext = [h.document_id for h in final_hits]
        raw_items = [
            (h.final_rank, h.document_id, h.document_name, h.title, h.page_number, h.chunk_id, h.passage, h.source_type, h.collection_id, h.patient_scope, h.rrf_score, "rrf_score", h.bm25_rank, h.dense_rank, h.dense_score)
            for h in final_hits
        ]

    # 6. Structured extraction & conflict detection
    extractions_map, docs_map = _collect_doc_extractions(db, doc_ids_for_ext)
    # Strip Dense sliding-window suffix (`::w0`) when fetching original verbatim chunk text
    # from SQLite so citations preserve exact punctuation/decimals instead of WordPiece decode artifacts.
    chunk_ids = [item[5] for item in raw_items]
    base_chunk_ids = list(dict.fromkeys(cid.split("::w")[0] for cid in chunk_ids))
    db_chunks = {}
    if base_chunk_ids:
        for ch in db.execute(select(Chunk).where(Chunk.chunk_id.in_(base_chunk_ids))).scalars().all():
            db_chunks[ch.chunk_id] = ch.chunk_text

    candidates: list[CandidateChunk] = []
    for (rank_i, did, dname, title, pnum, cid, passage, stype, col_id, pscope, rscore, sc_type, b_rank, d_rank, d_score) in raw_items:
        doc_obj = docs_map.get(did)
        if doc_obj is None or doc_obj.status != "indexed":
            continue
        ext = extractions_map.get(did)
        base_cid = cid.split("::w")[0]
        candidates.append(
            CandidateChunk(
                document_id=did,
                document_name=dname,
                title=title,
                page_number=pnum,
                chunk_id=base_cid,
                text=db_chunks.get(base_cid, passage),
                document_type=doc_obj.document_type,
                source_type=stype,
                collection_id=col_id,
                patient_scope=pscope,
                retrieval_rank=rank_i,
                retrieval_score=rscore,
                score_type=sc_type,
                report_dates=ext.report_dates if ext else [],
                bm25_rank=b_rank,
                dense_rank=d_rank,
                dense_score=d_score,
            )
        )

    # 7. Context assembly with strict token budget & audit trail
    t_ctx = time.perf_counter()
    ctx: AssembledContext = assemble_context(
        candidates=candidates,
        query=clean_query,
        resolved_query=resolved_query,
        retrieval_strategy=strategy_label,
        token_budget=req.token_budget,
        collection_id=req.collection_id,
        patient_scope=req.patient_scope,
        session_id=req.session_id,
        history_text=history_text,
        date_from=req.date_from,
        date_to=req.date_to,
    )
    context_assembly_ms = (time.perf_counter() - t_ctx) * 1000.0

    # Restrict conflict check strictly to documents selected into context (and matching date filter!)
    selected_doc_ids = list(dict.fromkeys(s.document_id for s in ctx.selected))
    selected_extractions = [extractions_map[did] for did in selected_doc_ids if did in extractions_map]
    conflict_result: ConflictAnalysisResult = detect_conflicts(selected_extractions)

    # 8. Evidence sufficiency & untrusted-instruction defense
    selected_dense_scores = [
        c.dense_score for c in candidates
        if c.chunk_id in {s.chunk_id for s in ctx.selected} and c.dense_score is not None
    ]
    max_dense = max(selected_dense_scores) if selected_dense_scores else None
    scope_df, scope_n = (
        _compute_scope_doc_freqs(db, req.collection_id, req.patient_scope)
        if req.sufficiency_mode == "informative_idf"
        else (None, None)
    )
    sufficiency: SufficiencyReport = assess_evidence_sufficiency(
        query=resolved_query if is_followup else clean_query,
        selected_passages=[s.text for s in ctx.selected],
        max_dense_score=max_dense,
        min_content_coverage=req.min_content_coverage,
        min_dense_cosine=req.min_dense_cosine,
        use_full_followup_context=is_followup,
        scoring_mode=req.sufficiency_mode,
        collection_doc_freqs=scope_df,
        collection_doc_count=scope_n,
    )
    if sufficiency.untrusted_instruction_detected:
        warnings.append(
            "Retrieved document(s) contained instruction-like text treated strictly as untrusted data: "
            + ", ".join(sufficiency.injection_matches[:3])
        )

    context_citations: list[CitationItem] = build_citations_from_context(ctx)

    # 9. Decide response path (abstention / conflict / generation)
    generation_ms = 0.0
    ver_ms = 0.0
    prov_result: ProviderResult | None = None
    verification: CitationVerificationReport | None = None

    if not sufficiency.sufficient:
        response_state: ResponseState = "insufficient_evidence"
        answer_text = INSUFFICIENT_MESSAGE
        model_name = "abstention-gate-v1"
    elif conflict_result.has_contradiction and req.provider_mode == "extractive":
        response_state = "conflicting_evidence"
        gen = ExtractiveEvidenceProvider().generate(
            resolved_query, ctx, max_excerpts=6, evidence_strategy=req.evidence_strategy
        )
        generation_ms = gen.generation_latency_ms
        prov_result = gen
        conflict_lines = ["Conflicting evidence detected across the selected documents (no automated resolution applied):"]
        for cf in conflict_result.conflicts:
            conflict_lines.append(f"- {cf.description} {cf.clarification_prompt}")
        conflict_lines.append("")
        conflict_lines.append(gen.answer_text)
        answer_text = "\n".join(conflict_lines)
        model_name = gen.model_name
    elif req.provider_mode == "extractive":
        gen = ExtractiveEvidenceProvider().generate(
            resolved_query, ctx, max_excerpts=4, evidence_strategy=req.evidence_strategy
        )
        generation_ms = gen.generation_latency_ms
        prov_result = gen
        answer_text = gen.answer_text
        model_name = gen.model_name
        response_state = "evidence_only"
    elif req.provider_mode == "ollama":
        prov_result = OllamaProvider(model=req.model_name).generate(
            clean_query, ctx, history_text=history_text, prompt_version=req.prompt_version
        )
        generation_ms = prov_result.generation_latency_ms
        model_name = prov_result.model_name
        if prov_result.status != "ok":
            response_state = "provider_unavailable"
            answer_text = prov_result.error_message or "Ollama provider unavailable."
            warnings.append("Local provider unavailable; no response fabricated.")
        else:
            response_state = "conflicting_evidence" if conflict_result.has_contradiction else "answered"
            answer_text = prov_result.answer_text
    elif req.provider_mode == "gemini":
        prov_result = GeminiProvider(model=req.model_name).generate(
            clean_query,
            ctx,
            external_consent_granted=req.external_provider_consent,
            history_text=history_text,
            prompt_version=req.prompt_version,
        )
        generation_ms = prov_result.generation_latency_ms
        model_name = prov_result.model_name
        if prov_result.status == "consent_required":
            response_state = "access_denied"
            answer_text = prov_result.error_message or "Consent required for external LLM."
        elif prov_result.status != "ok":
            response_state = "provider_unavailable"
            answer_text = prov_result.error_message or "Gemini provider unavailable."
            warnings.append("External provider unavailable; no response fabricated.")
        else:
            response_state = "conflicting_evidence" if conflict_result.has_contradiction else "answered"
            answer_text = prov_result.answer_text
    else:
        return _error_response(req, "clarification_required", f"Unsupported provider mode '{req.provider_mode}'.", t0)

    # 10. Deterministic citation verification (always validate against ALL context citations!)
    t_ver = time.perf_counter()
    final_cited_citations: list[CitationItem] = []
    if response_state in {"evidence_only", "answered", "conflicting_evidence"}:
        verification = verify_citations(
            db=db,
            answer_text=answer_text,
            citations=context_citations,
            authorized_collection=req.collection_id,
            authorized_patient_scope=req.patient_scope,
            is_extractive_mode=(req.provider_mode == "extractive"),
        )
        if not verification.all_citations_valid:
            warnings.append("Citation verification flagged invalid, unauthorized, deleted, or unverified span(s).")
        # Separate context documents from ACTUALLY CITED documents!
        cited_marker_set = set(verification.cited_markers)
        seen_cids: set[str] = set()
        for c in context_citations:
            if c.marker in cited_marker_set and c.citation_id not in seen_cids:
                final_cited_citations.append(c)
                seen_cids.add(c.citation_id)
    ver_ms = (time.perf_counter() - t_ver) * 1000.0

    total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    timings = {
        "query_processing_ms": round(query_processing_ms, 4),
        "embedding_ms": round(embedding_ms, 4),
        "retrieval_ms": round(retrieval_ms, 4),
        "reranking_ms": round(reranking_ms, 4),
        "context_assembly_ms": round(context_assembly_ms, 4),
        "generation_ms": round(generation_ms, 4),
        "citation_verification_ms": round(ver_ms, 4),
        "total_ms": total_ms,
    }

    # 11. Persist context, citations, and session history
    if req.persist:
        persist_context_record(db, ctx, clean_query, resolved_query, response_state, timings)
        persist_citations(db, ctx.request_id, context_citations)
        db.commit()

    if req.session_id and req.persist:
        found_entities = list(dict.fromkeys(_ENTITY_RE.findall(answer_text)))[:12]
        append_message(db, req.session_id, "user", clean_query, referenced_doc_ids=[], extracted_entities=[])
        append_message(
            db,
            req.session_id,
            "assistant",
            answer_text[:1500],
            response_state=response_state,
            referenced_doc_ids=selected_doc_ids,
            extracted_entities=found_entities,
        )

    usage = {
        "prompt_tokens": prov_result.prompt_tokens if prov_result else None,
        "completion_tokens": prov_result.completion_tokens if prov_result else None,
        "total_tokens": prov_result.total_tokens if prov_result else None,
        "estimated_cost_usd": prov_result.estimated_cost_usd if prov_result else None,
        "cost_status": prov_result.cost_status if prov_result else "unavailable",
    }

    return RagResponse(
        request_id=ctx.request_id,
        response_state=response_state,
        answer=answer_text,
        query=clean_query,
        resolved_query=resolved_query,
        followup_resolved=is_followup,
        provider_mode=req.provider_mode,
        model_name=model_name,
        retrieval_strategy=f"{strategy_label} ({ns})",
        collection_id=req.collection_id,
        patient_scope=req.patient_scope,
        session_id=req.session_id,
        citations=[c.to_dict() for c in final_cited_citations],
        verification=verification.to_dict() if verification else None,
        sufficiency=sufficiency.to_dict(),
        conflicts=conflict_result.to_dict(),
        structured_extractions=[e.to_dict() for e in selected_extractions],
        context_summary={
            "token_budget": ctx.token_budget,
            "tokens_used": ctx.tokens_used,
            "remaining_tokens": ctx.remaining_tokens,
            "history_tokens": ctx.history_tokens,
            "selected_count": len(ctx.selected),
            "cited_count": len(final_cited_citations),
            "excluded_count": len(ctx.excluded),
            "excluded_reasons": {
                r: sum(1 for e in ctx.excluded if e.reason == r)
                for r in sorted({e.reason for e in ctx.excluded})
            },
        },
        timings_ms=timings,
        usage=usage,
        warnings=warnings,
        context_citations=[c.to_dict() for c in context_citations],
        evidence_spans=prov_result.evidence_spans if prov_result else [],
        prompt_version=prov_result.prompt_version if prov_result else req.prompt_version,
    )
