"""Pydantic schemas for CareTrace AI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database_connected: bool
    tesseract_available: bool
    tesseract_version: str | None = None
    indexed_documents: int
    total_chunks: int
    evaluation_runs: int
    bm25_index_loaded: bool
    memory_total_gb: float
    memory_available_gb: float
    warnings: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    title: str
    file_format: str
    file_size_bytes: int
    content_hash: str
    source_type: str
    collection_id: str
    patient_scope: str | None = None
    document_type: str
    page_count: int
    status: str
    ocr_used: bool
    error_message: str | None = None
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentDetail(DocumentSummary):
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    pages_preview: list[dict[str, Any]] = Field(default_factory=list)
    logs: list[dict[str, Any]] = Field(default_factory=list)


class ChunkResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_text: str
    chunk_index: int
    token_estimate: int
    source_type: str
    collection_id: str
    patient_scope: str | None = None
    chunking_strategy: str
    created_at: datetime


class DocumentUploadResult(BaseModel):
    document: DocumentSummary
    duplicate_detected: bool = False
    message: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "bm25"
    top_k: int = Field(default=10, ge=1, le=100)
    collection_id: str | None = None
    patient_scope: str | None = None
    deduplicate_by_document: bool = True
    candidate_pool_size: int | None = Field(default=None, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=0, le=500)
    bm25_depth: int = Field(default=50, ge=1, le=500)
    dense_depth: int = Field(default=50, ge=1, le=500)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    tokenizer_name: str | None = None


class SearchResultItem(BaseModel):
    rank: int
    document_id: str
    chunk_id: str
    document_name: str
    title: str
    page_number: int
    passage: str
    score: float
    score_type: str
    source_type: str
    collection_id: str
    patient_scope: str | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    pre_rerank_rank: int | None = None


class SearchResponse(BaseModel):
    query: str
    strategy: str
    index_namespace: str = "default"
    top_k: int
    total_candidates_considered: int
    retrieval_latency_ms: float
    bm25_latency_ms: float = 0.0
    query_encoding_ms: float = 0.0
    faiss_search_ms: float = 0.0
    fusion_latency_ms: float = 0.0
    reranking_latency_ms: float = 0.0
    score_disclaimer: str = (
        "Scores are raw uncalibrated ranking scores and must not be interpreted as confidence percentages."
    )
    results: list[SearchResultItem]


class SearchCompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategies: list[Literal["bm25", "dense", "hybrid", "hybrid_rerank"]] = Field(
        default_factory=lambda: ["bm25", "dense", "hybrid"]
    )
    top_k: int = Field(default=10, ge=1, le=50)
    collection_id: str | None = None
    patient_scope: str | None = None
    rrf_k: int = Field(default=60, ge=0, le=500)
    bm25_depth: int = Field(default=50, ge=1, le=500)
    dense_depth: int = Field(default=50, ge=1, le=500)
    candidate_pool_size: int = Field(default=20, ge=1, le=100)


class SearchCompareResponse(BaseModel):
    query: str
    collection_id: str | None = None
    patient_scope: str | None = None
    comparisons: dict[str, SearchResponse]


class EvaluationRunSummary(BaseModel):
    run_id: str
    name: str
    dataset_name: str
    split_name: str
    strategy_name: str
    model_version: str
    chunking_strategy: str
    query_count: int
    corpus_doc_count: int
    metrics: dict[str, Any]
    indexing_time_ms: float
    runtime_seconds: float
    status: str
    created_at: datetime


class EvaluationRunDetail(EvaluationRunSummary):
    chunk_config: dict[str, Any]
    retrieval_config: dict[str, Any]
    hardware_info: dict[str, Any]
    git_commit: str | None = None
    notes: str


class EvaluationQueryResultOut(BaseModel):
    query_id: str
    query_text: str
    expected_doc_ids: dict[str, int]
    retrieved_doc_ids: list[str]
    retrieved_scores: list[float]
    per_query_metrics: dict[str, Any]
    latency_ms: float
    failure_category: str | None = None


class FailureItemOut(BaseModel):
    run_id: str
    query_id: str
    query_text: str
    failure_category: str
    expected_doc_ids: dict[str, int]
    retrieved_doc_ids: list[str]
    retrieved_scores: list[float]
    per_query_metrics: dict[str, Any]
    latency_ms: float
    review: dict[str, Any] | None = None


class DashboardSummaryResponse(BaseModel):
    indexed_documents: int
    total_chunks: int
    evaluation_runs: int
    latest_run: EvaluationRunSummary | None = None
    latest_recall_at_5: float | None = None
    latest_mrr: float | None = None
    latest_p95_latency_ms: float | None = None
    synthetic_documents: int
    nfcorpus_documents: int
    uploaded_documents: int
    failed_or_ocr_unavailable_documents: int
