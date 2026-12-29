"""FastAPI routes for CareTrace AI (Phase 1-2 baseline)."""

from __future__ import annotations

import json

import psutil
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from pathlib import Path
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import REPO_ROOT, get_settings
from app.database.session import get_db
from app.ingestion.ocr import detect_tesseract
from app.ingestion.service import delete_document, ingest_bytes
from app.models.entities import (
    Chunk,
    Document,
    DocumentPage,
    EvaluationQueryResult,
    EvaluationRun,
    FailureReview,
    IngestionLog,
)
from app.retrieval.bm25 import bm25_manager
from app.retrieval.index_manager import BENCHMARK_COLLECTION, unified_index_manager
from app.retrieval.regression import RegressionThresholds, compare_runs
from app.retrieval.tokenizers import TOKENIZER_DESCRIPTIONS
from app.schemas.api import (
    ChunkResponse,
    DashboardSummaryResponse,
    DocumentDetail,
    DocumentSummary,
    DocumentUploadResult,
    EvaluationQueryResultOut,
    EvaluationRunDetail,
    EvaluationRunSummary,
    FailureItemOut,
    HealthResponse,
    SearchCompareRequest,
    SearchCompareResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)

router = APIRouter()
_reranker_singleton: dict[str, object] = {}


def _get_reranker():
    if "default" not in _reranker_singleton:
        from app.retrieval.reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker

        _reranker_singleton["default"] = CrossEncoderReranker(
            model_name=DEFAULT_RERANKER_MODEL, batch_size=16, device="cpu", cache_path=None
        )
    return _reranker_singleton["default"]


def _doc_to_summary(doc: Document, chunk_count: int) -> DocumentSummary:
    return DocumentSummary(
        id=doc.id,
        filename=doc.filename,
        title=doc.title,
        file_format=doc.file_format,
        file_size_bytes=doc.file_size_bytes,
        content_hash=doc.content_hash,
        source_type=doc.source_type,
        collection_id=doc.collection_id,
        patient_scope=doc.patient_scope,
        document_type=doc.document_type,
        page_count=doc.page_count,
        status=doc.status,
        ocr_used=doc.ocr_used,
        error_message=doc.error_message,
        chunk_count=chunk_count,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _run_to_summary(run: EvaluationRun) -> EvaluationRunSummary:
    return EvaluationRunSummary(
        run_id=run.run_id,
        name=run.name,
        dataset_name=run.dataset_name,
        split_name=run.split_name,
        strategy_name=run.strategy_name,
        model_version=run.model_version,
        chunking_strategy=run.chunking_strategy,
        query_count=run.query_count,
        corpus_doc_count=run.corpus_doc_count,
        metrics=json.loads(run.metrics_json or "{}"),
        indexing_time_ms=run.indexing_time_ms,
        runtime_seconds=run.runtime_seconds,
        status=run.status,
        created_at=run.created_at,
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    ocr = detect_tesseract()
    mem = psutil.virtual_memory()
    doc_count = db.execute(select(func.count(Document.id)).where(Document.status == "indexed")).scalar_one()
    chunk_count = db.execute(select(func.count(Chunk.chunk_id))).scalar_one()
    eval_count = db.execute(select(func.count(EvaluationRun.run_id))).scalar_one()

    warnings: list[str] = []
    if not ocr.available and ocr.guidance:
        warnings.append(ocr.guidance)
    if mem.available / (1024**3) < 2.0:
        warnings.append(
            f"Low free RAM detected ({mem.available / (1024**3):.2f} GB available). "
            "Keep neural embedding models lightweight."
        )

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        database_connected=True,
        tesseract_available=ocr.available,
        tesseract_version=ocr.version,
        indexed_documents=doc_count,
        total_chunks=chunk_count,
        evaluation_runs=eval_count,
        bm25_index_loaded=bm25_manager.is_loaded,
        memory_total_gb=round(mem.total / (1024**3), 2),
        memory_available_gb=round(mem.available / (1024**3), 2),
        warnings=warnings,
    )


@router.post("/documents/upload", response_model=DocumentUploadResult, status_code=status.HTTP_201_CREATED, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    collection_id: str = Form("uploaded"),
    patient_scope: str | None = Form(None),
    document_type: str = Form("general"),
    chunking_strategy: str = Form("recursive"),
    chunk_size_tokens: int = Form(256),
    chunk_overlap_tokens: int = Form(32),
    db: Session = Depends(get_db),
) -> DocumentUploadResult:
    data = await file.read()
    try:
        outcome = ingest_bytes(
            db=db,
            filename=file.filename or "unnamed",
            data=data,
            source_type="uploaded",
            collection_id=collection_id.strip() or "uploaded",
            patient_scope=patient_scope.strip() if patient_scope and patient_scope.strip() else None,
            document_type=document_type.strip() or "general",
            chunking_strategy=chunking_strategy,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if outcome.document.status == "indexed" and not outcome.duplicate_detected:
        bm25_manager.rebuild(db)
        if outcome.document.collection_id != BENCHMARK_COLLECTION:
            try:
                unified_index_manager.add_document_incrementally(db, outcome.document.id)
            except Exception:
                # Never break upload response if optional dense model isn't ready; version
                # marker stays interrupted so next retrieval reconciles cleanly from SQLite.
                pass

    chunk_count = db.execute(
        select(func.count(Chunk.chunk_id)).where(Chunk.document_id == outcome.document.id)
    ).scalar_one()

    return DocumentUploadResult(
        document=_doc_to_summary(outcome.document, chunk_count),
        duplicate_detected=outcome.duplicate_detected,
        message=outcome.message,
    )


@router.get("/documents", response_model=list[DocumentSummary], tags=["Documents"])
def list_documents(
    collection_id: str | None = Query(None),
    source_type: str | None = Query(None),
    doc_status: str | None = Query(None, alias="status"),
    q: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[DocumentSummary]:
    chunk_counts = (
        select(Chunk.document_id, func.count(Chunk.chunk_id).label("cnt"))
        .group_by(Chunk.document_id)
        .subquery()
    )
    stmt = select(Document, func.coalesce(chunk_counts.c.cnt, 0)).outerjoin(
        chunk_counts, Document.id == chunk_counts.c.document_id
    )
    if collection_id:
        stmt = stmt.where(Document.collection_id == collection_id)
    if source_type:
        stmt = stmt.where(Document.source_type == source_type)
    if doc_status:
        stmt = stmt.where(Document.status == doc_status)
    if q:
        like = f"%{q}%"
        stmt = stmt.where((Document.title.ilike(like)) | (Document.filename.ilike(like)))

    stmt = stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)
    rows = db.execute(stmt).all()
    return [_doc_to_summary(doc, cnt) for doc, cnt in rows]


@router.get("/documents/{doc_id}", response_model=DocumentDetail, tags=["Documents"])
def get_document(doc_id: str, db: Session = Depends(get_db)) -> DocumentDetail:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    chunk_count = db.execute(
        select(func.count(Chunk.chunk_id)).where(Chunk.document_id == doc_id)
    ).scalar_one()
    pages = db.execute(
        select(DocumentPage).where(DocumentPage.document_id == doc_id).order_by(DocumentPage.page_number)
    ).scalars().all()
    logs = db.execute(
        select(IngestionLog).where(IngestionLog.document_id == doc_id).order_by(IngestionLog.created_at.desc())
    ).scalars().all()

    base = _doc_to_summary(doc, chunk_count).model_dump()
    meta = json.loads(doc.raw_metadata_json or "{}")
    meta["original_file_available"] = _resolve_authorized_file(doc) is not None
    return DocumentDetail(
        **base,
        raw_metadata=meta,
        pages_preview=[
            {
                "page_number": p.page_number,
                "extraction_method": p.extraction_method,
                "char_count": p.char_count,
                "preview": p.normalized_text[:1000],
            }
            for p in pages
        ],
        logs=[
            {
                "stage": l.stage,
                "level": l.level,
                "message": l.message,
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ],
    )


def _resolve_authorized_file(doc: Document) -> Path | None:
    """Resolve an original document file strictly inside allowed directories (no traversal)."""
    settings = get_settings()
    allowed_roots = [Path(settings.upload_dir).resolve()]
    candidates: list[Path] = []

    if doc.file_path:
        candidates.append(Path(doc.file_path))
    if doc.source_type == "synthetic_demo":
        syn_root = (REPO_ROOT / "data" / "synthetic").resolve()
        allowed_roots.append(syn_root)
        candidates.append(syn_root / Path(doc.filename).name)

    for cand in candidates:
        try:
            resolved = cand.resolve(strict=True)
        except (OSError, FileNotFoundError):
            continue
        if any(resolved.is_relative_to(root) for root in allowed_roots) and resolved.is_file():
            return resolved
    return None


_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "txt": "text/plain; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
}


@router.get("/documents/{doc_id}/file", tags=["Documents"])
def get_document_file(
    doc_id: str,
    collection_id: str | None = Query(None),
    patient_scope: str | None = Query(None),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Authorized read-only original file endpoint for PDF, PNG, JPG, TXT, CSV previews."""
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    if collection_id is not None and doc.collection_id != collection_id:
        raise HTTPException(status_code=403, detail="Access denied: collection scope mismatch.")
    if patient_scope is not None and doc.patient_scope != patient_scope:
        raise HTTPException(status_code=403, detail="Access denied: patient scope mismatch.")

    resolved = _resolve_authorized_file(doc)
    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail="Original binary file is not retained for this document; use extracted text preview.",
        )

    safe_name = Path(doc.filename).name.replace('"', "")
    media_type = _MEDIA_TYPES.get(doc.file_format.lower(), "application/octet-stream")
    return FileResponse(
        path=str(resolved),
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/documents/{doc_id}/chunks", response_model=list[ChunkResponse], tags=["Documents"])
def get_document_chunks(doc_id: str, db: Session = Depends(get_db)) -> list[ChunkResponse]:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    chunks = db.execute(
        select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.chunk_index)
    ).scalars().all()
    return [ChunkResponse.model_validate(c) for c in chunks]


@router.delete("/documents/{doc_id}", tags=["Documents"])
def remove_document(doc_id: str, db: Session = Depends(get_db)) -> dict:
    doc = db.get(Document, doc_id)
    was_nfcorpus = doc is not None and doc.collection_id == BENCHMARK_COLLECTION
    deleted = delete_document(db, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    bm25_manager.rebuild(db)
    if not was_nfcorpus:
        try:
            unified_index_manager.rebuild_user_indexes(db, reason=f"delete_{doc_id}")
        except Exception:
            pass
    return {"deleted": True, "document_id": doc_id}


def _execute_search(req: SearchRequest, db: Session) -> SearchResponse:
    ns = "nfcorpus_benchmark" if req.collection_id == BENCHMARK_COLLECTION else "user_docs"

    if req.strategy == "bm25":
        if req.collection_id == BENCHMARK_COLLECTION:
            retriever = unified_index_manager.get_nfcorpus_bm25(db, tokenizer_name=req.tokenizer_name)
        elif req.collection_id is not None:
            retriever = unified_index_manager.get_user_bm25(db)
        else:
            retriever = bm25_manager.get_or_load(db)
            ns = "global_bm25"

        execution = retriever.search(
            query=req.query,
            top_k=req.top_k,
            collection_id=req.collection_id,
            patient_scope=req.patient_scope,
            deduplicate_by_document=req.deduplicate_by_document,
        )
        return SearchResponse(
            query=req.query,
            strategy=req.strategy,
            index_namespace=ns,
            top_k=req.top_k,
            total_candidates_considered=execution.total_candidates_considered,
            retrieval_latency_ms=execution.retrieval_latency_ms,
            bm25_latency_ms=execution.retrieval_latency_ms,
            results=[
                SearchResultItem(
                    rank=h.rank,
                    document_id=h.document_id,
                    chunk_id=h.chunk_id,
                    document_name=h.document_name,
                    title=h.title,
                    page_number=h.page_number,
                    passage=h.passage,
                    score=h.score,
                    score_type=h.score_type,
                    source_type=h.source_type,
                    collection_id=h.collection_id,
                    patient_scope=h.patient_scope,
                    bm25_rank=h.rank,
                    bm25_score=h.score,
                )
                for h in execution.hits
            ],
        )

    try:
        bm25_ret, dense_ret, ns = unified_index_manager.get_retrievers_for_collection(db, req.collection_id)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    if req.tokenizer_name and req.collection_id == BENCHMARK_COLLECTION:
        bm25_ret = unified_index_manager.get_nfcorpus_bm25(db, tokenizer_name=req.tokenizer_name)

    if req.strategy == "dense":
        execution = dense_ret.search(
            query=req.query,
            top_k=req.top_k,
            collection_id=req.collection_id,
            patient_scope=req.patient_scope,
            deduplicate_by_document=req.deduplicate_by_document,
        )
        # Resolve original verbatim chunk text from SQLite when Dense sliding window IDs (`::w0`) are returned
        raw_hits = execution.hits
        base_cids = list(dict.fromkeys(h.chunk_id.split("::w")[0] for h in raw_hits))
        verbatim_map = {}
        if base_cids:
            for ch in db.execute(select(Chunk).where(Chunk.chunk_id.in_(base_cids))).scalars().all():
                verbatim_map[ch.chunk_id] = ch.chunk_text
        return SearchResponse(
            query=req.query,
            strategy=req.strategy,
            index_namespace=ns,
            top_k=req.top_k,
            total_candidates_considered=execution.total_candidates_considered,
            retrieval_latency_ms=execution.retrieval_latency_ms,
            query_encoding_ms=execution.query_encoding_ms,
            faiss_search_ms=execution.faiss_search_ms,
            results=[
                SearchResultItem(
                    rank=h.rank,
                    document_id=h.document_id,
                    chunk_id=h.chunk_id,
                    document_name=h.document_name,
                    title=h.title,
                    page_number=h.page_number,
                    passage=verbatim_map.get(h.chunk_id.split("::w")[0], h.passage),
                    score=h.score,
                    score_type=h.score_type,
                    source_type=h.source_type,
                    collection_id=h.collection_id,
                    patient_scope=h.patient_scope,
                    dense_rank=h.rank,
                    dense_score=h.score,
                )
                for h in raw_hits
            ],
        )

    from app.retrieval.hybrid import HybridRetriever

    pool_k = req.candidate_pool_size or (20 if req.strategy == "hybrid_rerank" else req.top_k)
    hybrid = HybridRetriever(
        bm25_ret,
        dense_ret,
        rrf_k=req.rrf_k,
        bm25_depth=req.bm25_depth,
        dense_depth=req.dense_depth,
        bm25_weight=req.bm25_weight,
        dense_weight=req.dense_weight,
    )
    h_exec = hybrid.search(
        query=req.query,
        top_k=req.top_k,
        collection_id=req.collection_id,
        patient_scope=req.patient_scope,
        candidate_pool_size=max(req.top_k, pool_k),
    )

    if req.strategy == "hybrid":
        h_cids = list(dict.fromkeys(h.chunk_id.split("::w")[0] for h in h_exec.hits))
        h_verbatim = {}
        if h_cids:
            for ch in db.execute(select(Chunk).where(Chunk.chunk_id.in_(h_cids))).scalars().all():
                h_verbatim[ch.chunk_id] = ch.chunk_text
        return SearchResponse(
            query=req.query,
            strategy=req.strategy,
            index_namespace=ns,
            top_k=req.top_k,
            total_candidates_considered=len(h_exec.candidate_pool),
            retrieval_latency_ms=h_exec.retrieval_latency_ms,
            bm25_latency_ms=h_exec.bm25_latency_ms,
            query_encoding_ms=h_exec.query_encoding_ms,
            faiss_search_ms=h_exec.faiss_search_ms,
            fusion_latency_ms=h_exec.fusion_latency_ms,
            results=[
                SearchResultItem(
                    rank=h.final_rank,
                    document_id=h.document_id,
                    chunk_id=h.chunk_id,
                    document_name=h.document_name,
                    title=h.title,
                    page_number=h.page_number,
                    passage=h_verbatim.get(h.chunk_id.split("::w")[0], h.passage),
                    score=h.rrf_score,
                    score_type="rrf_score",
                    source_type=h.source_type,
                    collection_id=h.collection_id,
                    patient_scope=h.patient_scope,
                    bm25_rank=h.bm25_rank,
                    dense_rank=h.dense_rank,
                    bm25_score=h.bm25_score,
                    dense_score=h.dense_score,
                    rrf_score=h.rrf_score,
                )
                for h in h_exec.hits
            ],
        )

    # hybrid_rerank
    reranker = _get_reranker()
    r_exec = reranker.rerank(
        query=req.query,
        candidates=h_exec.candidate_pool[:pool_k],
        top_k=req.top_k,
        doc_windows_map=None,
        use_cache=False,
        passage_strategy="candidate_passage_only",
    )
    total_ms = round(h_exec.retrieval_latency_ms + r_exec.reranking_latency_ms, 4)
    return SearchResponse(
        query=req.query,
        strategy=req.strategy,
        index_namespace=ns,
        top_k=req.top_k,
        total_candidates_considered=len(h_exec.candidate_pool[:pool_k]),
        retrieval_latency_ms=total_ms,
        bm25_latency_ms=h_exec.bm25_latency_ms,
        query_encoding_ms=h_exec.query_encoding_ms,
        faiss_search_ms=h_exec.faiss_search_ms,
        fusion_latency_ms=h_exec.fusion_latency_ms,
        reranking_latency_ms=r_exec.reranking_latency_ms,
        results=[
            SearchResultItem(
                rank=h.final_rank,
                document_id=h.document_id,
                chunk_id=h.chunk_id,
                document_name=h.document_name,
                title=h.title,
                page_number=h.page_number,
                passage=h.passage,
                score=h.rerank_score,
                score_type="cross_encoder_logit_raw",
                source_type=h.source_type,
                collection_id=h.collection_id,
                patient_scope=h.patient_scope,
                bm25_rank=h.bm25_rank,
                dense_rank=h.dense_rank,
                bm25_score=h.bm25_score,
                dense_score=h.dense_score,
                rrf_score=h.rrf_score,
                rerank_score=h.rerank_score,
                pre_rerank_rank=h.pre_rerank_rank,
            )
            for h in r_exec.hits
        ],
    )


@router.post("/search", response_model=SearchResponse, tags=["Retrieval"])
def search_documents(req: SearchRequest, db: Session = Depends(get_db)) -> SearchResponse:
    return _execute_search(req, db)


@router.post("/search/compare", response_model=SearchCompareResponse, tags=["Retrieval"])
def compare_search_strategies(req: SearchCompareRequest, db: Session = Depends(get_db)) -> SearchCompareResponse:
    comparisons: dict[str, SearchResponse] = {}
    for strat in req.strategies:
        sub_req = SearchRequest(
            query=req.query,
            strategy=strat,
            top_k=req.top_k,
            collection_id=req.collection_id,
            patient_scope=req.patient_scope,
            candidate_pool_size=req.candidate_pool_size,
            rrf_k=req.rrf_k,
            bm25_depth=req.bm25_depth,
            dense_depth=req.dense_depth,
        )
        comparisons[strat] = _execute_search(sub_req, db)
    return SearchCompareResponse(
        query=req.query,
        collection_id=req.collection_id,
        patient_scope=req.patient_scope,
        comparisons=comparisons,
    )


@router.get("/retrieval/configurations", tags=["Retrieval"])
def get_retrieval_configurations() -> dict:
    from app.retrieval.dense import DEFAULT_EMBEDDING_MODEL
    from app.retrieval.reranker import DEFAULT_RERANKER_MODEL

    return {
        "strategies": ["bm25", "dense", "hybrid", "hybrid_rerank"],
        "tokenizers": TOKENIZER_DESCRIPTIONS,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "reranker_model": DEFAULT_RERANKER_MODEL,
        "rrf_defaults": {"rrf_k": 60, "bm25_depth": 50, "dense_depth": 50, "bm25_weight": 1.0, "dense_weight": 1.0},
        "rerank_defaults": {"candidate_pool_size": 20, "batch_size": 16, "passage_strategy": "candidate_passage_only"},
        "isolation": {
            "benchmark_collection": BENCHMARK_COLLECTION,
            "user_namespace": "user_docs",
            "note": "Benchmark queries never mix with uploaded or synthetic documents.",
        },
    }


@router.get("/retrieval/health", tags=["Retrieval"])
def get_retrieval_health() -> dict:
    ocr = detect_tesseract()
    mem = psutil.virtual_memory()
    return {
        "status": "ok",
        "indexes": unified_index_manager.health_snapshot(),
        "tesseract_available": ocr.available,
        "tesseract_version": ocr.version,
        "memory_available_gb": round(mem.available / (1024**3), 2),
        "memory_total_gb": round(mem.total / (1024**3), 2),
    }


# Note: Unified Phase 6 endpoints for /experiments, /experiments/compare, /failures,
# and /dashboard/summary live in `app.api.platform_routes` to avoid route duplication.


@router.get("/evaluations", response_model=list[EvaluationRunSummary], tags=["Evaluation"])
def list_evaluations(db: Session = Depends(get_db)) -> list[EvaluationRunSummary]:
    runs = db.execute(select(EvaluationRun).order_by(EvaluationRun.created_at.desc())).scalars().all()
    return [_run_to_summary(r) for r in runs]


@router.get("/evaluations/{run_id}", response_model=EvaluationRunDetail, tags=["Evaluation"])
def get_evaluation(run_id: str, db: Session = Depends(get_db)) -> EvaluationRunDetail:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Evaluation run '{run_id}' not found.")
    base = _run_to_summary(run).model_dump()
    return EvaluationRunDetail(
        **base,
        chunk_config=json.loads(run.chunk_config_json or "{}"),
        retrieval_config=json.loads(run.retrieval_config_json or "{}"),
        hardware_info=json.loads(run.hardware_info_json or "{}"),
        git_commit=run.git_commit,
        notes=run.notes,
    )


@router.get("/evaluations/{run_id}/results", response_model=list[EvaluationQueryResultOut], tags=["Evaluation"])
def get_evaluation_results(
    run_id: str,
    only_failures: bool = Query(False),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[EvaluationQueryResultOut]:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Evaluation run '{run_id}' not found.")
    stmt = select(EvaluationQueryResult).where(EvaluationQueryResult.run_id == run_id)
    if only_failures:
        stmt = stmt.where(EvaluationQueryResult.failure_category.is_not(None))
    stmt = stmt.order_by(EvaluationQueryResult.id).limit(limit).offset(offset)
    rows = db.execute(stmt).scalars().all()
    return [
        EvaluationQueryResultOut(
            query_id=r.query_id,
            query_text=r.query_text,
            expected_doc_ids=json.loads(r.expected_doc_ids_json),
            retrieved_doc_ids=json.loads(r.retrieved_doc_ids_json),
            retrieved_scores=json.loads(r.retrieved_scores_json),
            per_query_metrics=json.loads(r.per_query_metrics_json),
            latency_ms=r.latency_ms,
            failure_category=r.failure_category,
        )
        for r in rows
    ]


# /failures and /dashboard/summary moved to `app.api.platform_routes` (Phase 6).
