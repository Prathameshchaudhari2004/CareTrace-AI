"""Phase 5 FastAPI routes: RAG pipeline, streaming, sessions, context, citations, and RAG evals."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.evaluation.rag_eval import run_rag_evaluation
from app.generation.pipeline import RagRequest, run_rag_pipeline
from app.generation.providers import detect_providers
from app.generation.sessions import (
    create_session,
    delete_session,
    get_authorized_session,
    get_recent_messages,
    reset_session_history,
)
from app.models.entities import RagCitationRecord, RagContextRecord, RagEvaluationRun

rag_router = APIRouter(tags=["RAG"])


class RagQueryIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    collection_id: str | None = None
    patient_scope: str | None = None
    session_id: str | None = None
    owner_scope: str = Field(default="local_user", max_length=128)
    provider_mode: Literal["extractive", "ollama", "gemini"] = "extractive"
    model_name: str | None = None
    external_provider_consent: bool = False
    token_budget: int = Field(default=2048, ge=256, le=8192)
    top_k: int = Field(default=6, ge=1, le=20)
    use_reranking: bool = False
    rerank_pool_size: int = Field(default=10, ge=1, le=50)
    rrf_k: int = Field(default=30, ge=0, le=500)
    candidate_depth: int = Field(default=100, ge=10, le=500)
    date_from: str | None = None
    date_to: str | None = None
    clear_session_on_scope_change: bool = False
    evidence_strategy: Literal["raw_overlap", "idf_weighted", "bm25_sentence", "semantic_sentence", "hybrid_sentence"] = "bm25_sentence"
    sufficiency_mode: Literal["raw", "informative_idf"] = "informative_idf"
    prompt_version: str = "v1.0.0"


class RagCompareIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    collection_id: str | None = None
    patient_scope: str | None = None
    provider_modes: list[Literal["extractive", "ollama", "gemini"]] = Field(default_factory=lambda: ["extractive"])
    external_provider_consent: bool = False
    token_budget: int = Field(default=2048, ge=256, le=8192)
    use_reranking: bool = False
    prompt_version: str = "v1.0.0"


class SessionCreateIn(BaseModel):
    collection_id: str | None = None
    patient_scope: str | None = None
    owner_scope: str = Field(default="local_user", max_length=128)
    ttl_minutes: int = Field(default=120, ge=1, le=1440)


class RagEvalRunIn(BaseModel):
    provider_mode: Literal["extractive", "ollama", "gemini"] = "extractive"
    model_name: str | None = None
    use_reranking: bool = False
    token_budget: int = Field(default=2048, ge=256, le=8192)
    run_name: str | None = None


def _to_rag_req(body: RagQueryIn) -> RagRequest:
    return RagRequest(
        query=body.query,
        collection_id=body.collection_id,
        patient_scope=body.patient_scope,
        session_id=body.session_id,
        owner_scope=body.owner_scope,
        provider_mode=body.provider_mode,
        model_name=body.model_name,
        external_provider_consent=body.external_provider_consent,
        token_budget=body.token_budget,
        top_k=body.top_k,
        use_reranking=body.use_reranking,
        rerank_pool_size=body.rerank_pool_size,
        rrf_k=body.rrf_k,
        candidate_depth=body.candidate_depth,
        date_from=body.date_from,
        date_to=body.date_to,
        clear_session_on_scope_change=body.clear_session_on_scope_change,
        evidence_strategy=body.evidence_strategy,
        sufficiency_mode=body.sufficiency_mode,
        prompt_version=body.prompt_version,
    )


@rag_router.post("/rag/query")
def rag_query(body: RagQueryIn, db: Session = Depends(get_db)) -> dict:
    resp = run_rag_pipeline(db, _to_rag_req(body))
    return resp.to_dict()


@rag_router.post("/rag/query/stream")
def rag_query_stream(body: RagQueryIn, db: Session = Depends(get_db)) -> StreamingResponse:
    """SSE stream that emits evidence first and NEVER labels draft claims verified before verification completes."""

    def _event_gen():
        resp = run_rag_pipeline(db, _to_rag_req(body))
        # Event 1: metadata & state notice (clearly marks draft as unverified until event 3)
        yield f"event: meta\ndata: {json.dumps({'request_id': resp.request_id, 'provider_mode': resp.provider_mode, 'verified': False})}\n\n"
        # Event 2: verified source citations
        yield f"event: evidence\ndata: {json.dumps({'citations': resp.citations, 'context_summary': resp.context_summary})}\n\n"
        # Event 3: verification outcome BEFORE final verified answer delivery
        yield f"event: verification\ndata: {json.dumps({'verification': resp.verification, 'sufficiency': resp.sufficiency, 'conflicts': resp.conflicts})}\n\n"
        # Event 4: final answer payload
        yield f"event: final\ndata: {json.dumps(resp.to_dict())}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@rag_router.post("/rag/compare")
def rag_compare(body: RagCompareIn, db: Session = Depends(get_db)) -> dict:
    results = {}
    for mode in body.provider_modes:
        r = run_rag_pipeline(
            db,
            RagRequest(
                query=body.query,
                collection_id=body.collection_id,
                patient_scope=body.patient_scope,
                provider_mode=mode,
                external_provider_consent=body.external_provider_consent,
                token_budget=body.token_budget,
                use_reranking=body.use_reranking,
                persist=True,
            ),
        )
        results[mode] = r.to_dict()
    return {"query": body.query, "comparisons": results}


@rag_router.get("/rag/providers")
def rag_providers() -> dict:
    return {"providers": [p.to_dict() for p in detect_providers()]}


@rag_router.get("/rag/health")
def rag_health() -> dict:
    from app.retrieval.index_manager import unified_index_manager

    providers = detect_providers()
    return {
        "status": "ok",
        "default_retrieval": {
            "strategy": "hybrid_rrf",
            "bm25_tokenizer": "clinical_combined",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "rrf_k": 30,
            "candidate_depth": 100,
            "optional_rerank_pool": 10,
        },
        "default_provider_mode": "extractive",
        "default_evidence_strategy": "bm25_sentence",
        "default_sufficiency_mode": "informative_idf",
        "prompt_versions": ["v1.0.0", "v1.1.0"],
        "providers": [p.to_dict() for p in providers],
        "indexes": unified_index_manager.health_snapshot(),
    }


@rag_router.post("/sessions", status_code=status.HTTP_201_CREATED)
def create_rag_session(body: SessionCreateIn, db: Session = Depends(get_db)) -> dict:
    sess = create_session(
        db,
        collection_id=body.collection_id,
        patient_scope=body.patient_scope,
        owner_scope=body.owner_scope,
        ttl_minutes=body.ttl_minutes,
    )
    return {
        "session_id": sess.session_id,
        "collection_id": sess.collection_id,
        "patient_scope": sess.patient_scope,
        "owner_scope": sess.owner_scope,
        "created_at": sess.created_at.isoformat(),
        "expires_at": sess.expires_at.isoformat(),
    }


@rag_router.get("/sessions/{session_id}")
def get_rag_session(
    session_id: str,
    owner_scope: str = Query("local_user"),
    collection_id: str | None = Query(None),
    patient_scope: str | None = Query(None),
    db: Session = Depends(get_db),
) -> dict:
    sess, err = get_authorized_session(db, session_id, owner_scope=owner_scope, collection_id=collection_id, patient_scope=patient_scope)
    if err == "not_found":
        raise HTTPException(status_code=404, detail="Session not found.")
    if err in ("access_denied", "expired"):
        raise HTTPException(status_code=403, detail=f"Session {err}.")
    assert sess is not None
    return {
        "session_id": sess.session_id,
        "collection_id": sess.collection_id,
        "patient_scope": sess.patient_scope,
        "created_at": sess.created_at.isoformat(),
        "expires_at": sess.expires_at.isoformat(),
        "message_count": len(sess.messages),
    }


@rag_router.delete("/sessions/{session_id}")
def remove_rag_session(
    session_id: str,
    owner_scope: str = Query("local_user"),
    db: Session = Depends(get_db),
) -> dict:
    ok = delete_session(db, session_id, owner_scope=owner_scope)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found or access denied.")
    return {"deleted": True, "session_id": session_id}


@rag_router.get("/sessions/{session_id}/history")
def get_session_history(
    session_id: str,
    owner_scope: str = Query("local_user"),
    collection_id: str | None = Query(None),
    patient_scope: str | None = Query(None),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict:
    sess, err = get_authorized_session(db, session_id, owner_scope=owner_scope, collection_id=collection_id, patient_scope=patient_scope)
    if err == "not_found":
        raise HTTPException(status_code=404, detail="Session not found.")
    if err in ("access_denied", "expired"):
        raise HTTPException(status_code=403, detail=f"Session {err}.")
    msgs = get_recent_messages(db, session_id, max_messages=limit)
    return {
        "session_id": session_id,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "response_state": m.response_state,
                "referenced_doc_ids": json.loads(m.referenced_doc_ids_json or "[]"),
                "created_at": m.created_at.isoformat(),
            }
            for m in msgs
        ],
    }


@rag_router.post("/sessions/{session_id}/reset")
def reset_session(
    session_id: str,
    owner_scope: str = Query("local_user"),
    db: Session = Depends(get_db),
) -> dict:
    ok = reset_session_history(db, session_id, owner_scope=owner_scope)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found or access denied.")
    return {"reset": True, "session_id": session_id}


@rag_router.get("/context/{request_id}")
def inspect_context(
    request_id: str,
    collection_id: str | None = Query(None),
    patient_scope: str | None = Query(None),
    db: Session = Depends(get_db),
) -> dict:
    rec = db.get(RagContextRecord, request_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Context snapshot not found.")
    if collection_id is not None and rec.collection_id != collection_id:
        raise HTTPException(status_code=403, detail="Access denied: collection scope mismatch.")
    if patient_scope is not None and rec.patient_scope != patient_scope:
        raise HTTPException(status_code=403, detail="Access denied: patient scope mismatch.")
    return {
        "request_id": rec.request_id,
        "session_id": rec.session_id,
        "collection_id": rec.collection_id,
        "patient_scope": rec.patient_scope,
        "query_text": rec.query_text,
        "resolved_query": rec.resolved_query,
        "retrieval_strategy": rec.retrieval_strategy,
        "token_budget": rec.token_budget,
        "tokens_used": rec.tokens_used,
        "remaining_tokens": rec.remaining_tokens,
        "response_state": rec.response_state,
        "selected_chunks": json.loads(rec.selected_chunks_json or "[]"),
        "excluded_chunks": json.loads(rec.excluded_chunks_json or "[]"),
        "timings_ms": json.loads(rec.timings_json or "{}"),
        "created_at": rec.created_at.isoformat(),
    }


@rag_router.get("/citations/{citation_id}")
def inspect_citation(
    citation_id: str,
    collection_id: str | None = Query(None),
    patient_scope: str | None = Query(None),
    db: Session = Depends(get_db),
) -> dict:
    cit = db.get(RagCitationRecord, citation_id)
    if cit is None:
        raise HTTPException(status_code=404, detail="Citation not found.")
    if collection_id is not None and cit.collection_id != collection_id:
        raise HTTPException(status_code=403, detail="Access denied: collection scope mismatch.")
    if patient_scope is not None and cit.patient_scope != patient_scope:
        raise HTTPException(status_code=403, detail="Access denied: patient scope mismatch.")
    return {
        "citation_id": cit.citation_id,
        "request_id": cit.request_id,
        "marker": cit.marker,
        "document_id": cit.document_id,
        "document_name": cit.document_name,
        "page_number": cit.page_number,
        "chunk_id": cit.chunk_id,
        "original_text": cit.original_text,
        "start_offset": cit.start_offset,
        "end_offset": cit.end_offset,
        "document_type": cit.document_type,
        "retrieval_rank": cit.retrieval_rank,
        "collection_id": cit.collection_id,
        "patient_scope": cit.patient_scope,
    }


@rag_router.post("/rag/evaluations/run")
def start_rag_eval(body: RagEvalRunIn, db: Session = Depends(get_db)) -> dict:
    run_obj, payload = run_rag_evaluation(
        db=db,
        provider_mode=body.provider_mode,
        model_name=body.model_name,
        use_reranking=body.use_reranking,
        token_budget=body.token_budget,
        run_name=body.run_name,
    )
    return {"run_id": run_obj.run_id, "metrics": payload["metrics"], "failure_count": len(payload["failures"])}


@rag_router.get("/rag/evaluations")
def list_rag_evals(db: Session = Depends(get_db)) -> list[dict]:
    runs = db.execute(select(RagEvaluationRun).order_by(RagEvaluationRun.created_at.desc())).scalars().all()
    return [
        {
            "run_id": r.run_id,
            "name": r.name,
            "fixture_name": r.fixture_name,
            "fixture_sha256": r.fixture_sha256,
            "provider_mode": r.provider_mode,
            "model_name": r.model_name,
            "question_count": r.question_count,
            "metrics": json.loads(r.metrics_json or "{}"),
            "runtime_seconds": r.runtime_seconds,
            "created_at": r.created_at.isoformat(),
        }
        for r in runs
    ]


@rag_router.get("/rag/evaluations/{run_id}")
def get_rag_eval(run_id: str, db: Session = Depends(get_db)) -> dict:
    r = db.get(RagEvaluationRun, run_id)
    if r is None:
        raise HTTPException(status_code=404, detail="RAG evaluation run not found.")
    return {
        "run_id": r.run_id,
        "name": r.name,
        "fixture_name": r.fixture_name,
        "fixture_sha256": r.fixture_sha256,
        "provider_mode": r.provider_mode,
        "model_name": r.model_name,
        "retrieval_config": json.loads(r.retrieval_config_json or "{}"),
        "question_count": r.question_count,
        "metrics": json.loads(r.metrics_json or "{}"),
        "runtime_seconds": r.runtime_seconds,
        "notes": r.notes,
        "created_at": r.created_at.isoformat(),
    }


@rag_router.get("/rag/evaluations/{run_id}/failures")
def get_rag_eval_failures(run_id: str, db: Session = Depends(get_db)) -> list[dict]:
    r = db.get(RagEvaluationRun, run_id)
    if r is None:
        raise HTTPException(status_code=404, detail="RAG evaluation run not found.")
    return json.loads(r.failures_json or "[]")
