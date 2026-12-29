"""Relational database models for CareTrace AI."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("content_hash", "collection_id", name="uq_doc_hash_collection"),
        Index("ix_documents_collection_patient", "collection_id", "patient_scope"),
    )

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    file_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    file_format: Mapped[str] = mapped_column(String(32), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(64), default="uploaded", nullable=False)
    collection_id: Mapped[str] = mapped_column(String(128), default="default", nullable=False, index=True)
    patient_scope: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    document_type: Mapped[str] = mapped_column(String(64), default="general", nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False, index=True)
    ocr_used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_metadata_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    pages: Mapped[list[DocumentPage]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="DocumentPage.page_number"
    )
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="Chunk.chunk_index"
    )
    logs: Mapped[list[IngestionLog]] = relationship(back_populates="document")


class DocumentPage(Base):
    __tablename__ = "document_pages"
    __table_args__ = (UniqueConstraint("document_id", "page_number", name="uq_doc_page"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    extraction_method: Mapped[str] = mapped_column(String(32), nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    document: Mapped[Document] = relationship(back_populates="pages")


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_collection_patient", "collection_id", "patient_scope"),
        Index("ix_chunks_doc_strategy", "document_id", "chunking_strategy"),
    )

    chunk_id: Mapped[str] = mapped_column(String(192), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    token_estimate: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    collection_id: Mapped[str] = mapped_column(String(128), default="default", nullable=False)
    patient_scope: Mapped[str | None] = mapped_column(String(128), nullable=True)
    chunking_strategy: Mapped[str] = mapped_column(String(64), default="recursive", nullable=False)
    chunk_config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    document: Mapped[Document] = relationship(back_populates="chunks")


class IngestionLog(Base):
    __tablename__ = "ingestion_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), nullable=True, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    level: Mapped[str] = mapped_column(String(16), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    document: Mapped[Document | None] = relationship(back_populates="logs")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_eval_runs_dataset_created", "dataset_name", "created_at"),
        Index("ix_eval_runs_strategy", "strategy_name"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    split_name: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    chunking_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    retrieval_config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    query_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    corpus_doc_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    hardware_info_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    indexing_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    runtime_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    query_results: Mapped[list[EvaluationQueryResult]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    failure_reviews: Mapped[list[FailureReview]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class EvaluationQueryResult(Base):
    __tablename__ = "evaluation_query_results"
    __table_args__ = (Index("ix_eval_qr_run_failure", "run_id", "failure_category"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("evaluation_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    query_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    expected_doc_ids_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    retrieved_doc_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    retrieved_scores_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    per_query_metrics_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    failure_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    run: Mapped[EvaluationRun] = relationship(back_populates="query_results")


class FailureReview(Base):
    __tablename__ = "failure_reviews"
    __table_args__ = (UniqueConstraint("run_id", "query_id", name="uq_failure_run_query"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("evaluation_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    query_id: Mapped[str] = mapped_column(String(128), nullable=False)
    failure_category: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    hypothesized_cause: Mapped[str] = mapped_column(Text, default="", nullable=False)
    suggested_experiment: Mapped[str] = mapped_column(Text, default="", nullable=False)
    human_notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    reviewer_status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    run: Mapped[EvaluationRun] = relationship(back_populates="failure_reviews")


class RagSession(Base):
    __tablename__ = "rag_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    collection_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    patient_scope: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    owner_scope: Mapped[str] = mapped_column(String(128), default="local_user", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    messages: Mapped[list[RagSessionMessage]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="RagSessionMessage.id"
    )


class RagSessionMessage(Base):
    __tablename__ = "rag_session_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("rag_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    response_state: Mapped[str | None] = mapped_column(String(64), nullable=True)
    referenced_doc_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    extracted_entities_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    session: Mapped[RagSession] = relationship(back_populates="messages")


class RagContextRecord(Base):
    __tablename__ = "rag_contexts"

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    collection_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    patient_scope: Mapped[str | None] = mapped_column(String(128), nullable=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    resolved_query: Mapped[str] = mapped_column(Text, nullable=False)
    retrieval_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    token_budget: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_used: Mapped[int] = mapped_column(Integer, nullable=False)
    remaining_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    selected_chunks_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    excluded_chunks_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    response_state: Mapped[str] = mapped_column(String(64), nullable=False)
    timings_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class RagCitationRecord(Base):
    __tablename__ = "rag_citations"

    citation_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("rag_contexts.request_id", ondelete="CASCADE"), nullable=False, index=True)
    marker: Mapped[str] = mapped_column(String(16), nullable=False)
    document_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_id: Mapped[str] = mapped_column(String(192), nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    document_type: Mapped[str] = mapped_column(String(64), nullable=False)
    retrieval_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    collection_id: Mapped[str] = mapped_column(String(128), nullable=False)
    patient_scope: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class RagEvaluationRun(Base):
    __tablename__ = "rag_evaluation_runs"
    __table_args__ = (
        Index("ix_rag_eval_fixture_created", "fixture_name", "created_at"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    fixture_name: Mapped[str] = mapped_column(String(128), nullable=False)
    fixture_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    provider_mode: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    retrieval_config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    question_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    failures_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    runtime_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class FailureRecord(Base):
    """Unified failure tracking across retrieval and RAG evaluation runs.

    Strictly separates `auto_category` (machine-assigned) from human-reviewed
    annotations (`human_reviewed=True`, `failure_category`, `reviewer_notes`, etc.).
    """

    __tablename__ = "failure_records"
    __table_args__ = (
        UniqueConstraint("experiment_id", "query_id", name="uq_failure_record_exp_query"),
        Index("ix_failure_records_status_sev", "review_status", "severity"),
        Index("ix_failure_records_cat_exp", "failure_category", "experiment_id"),
        Index("ix_failure_records_created", "created_at"),
    )

    failure_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    experiment_kind: Mapped[str] = mapped_column(String(16), nullable=False)  # retrieval | rag
    query_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    original_question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_result: Mapped[str] = mapped_column(Text, default="", nullable=False)
    actual_result: Mapped[str] = mapped_column(Text, default="", nullable=False)
    retrieved_doc_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    expected_doc_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    supporting_evidence_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    auto_category: Mapped[str] = mapped_column(String(64), nullable=False)
    failure_category: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default="medium", nullable=False)
    review_status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    reviewer_notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    suspected_root_cause: Mapped[str] = mapped_column(Text, default="", nullable=False)
    proposed_experiment: Mapped[str] = mapped_column(Text, default="", nullable=False)
    resolution: Mapped[str] = mapped_column(Text, default="", nullable=False)
    human_reviewed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    history: Mapped[list[FailureReviewHistory]] = relationship(
        back_populates="failure", cascade="all, delete-orphan", order_by="FailureReviewHistory.id.desc()"
    )


class FailureReviewHistory(Base):
    __tablename__ = "failure_review_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    failure_id: Mapped[str] = mapped_column(ForeignKey("failure_records.failure_id", ondelete="CASCADE"), nullable=False, index=True)
    reviewer: Mapped[str] = mapped_column(String(128), default="local_reviewer", nullable=False)
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_severity: Mapped[str] = mapped_column(String(16), nullable=False)
    new_severity: Mapped[str] = mapped_column(String(16), nullable=False)
    previous_category: Mapped[str] = mapped_column(String(64), nullable=False)
    new_category: Mapped[str] = mapped_column(String(64), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    suspected_root_cause: Mapped[str] = mapped_column(Text, default="", nullable=False)
    proposed_experiment: Mapped[str] = mapped_column(Text, default="", nullable=False)
    resolution: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    failure: Mapped[FailureRecord] = relationship(back_populates="history")


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "version", name="uq_dataset_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    doc_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    query_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    split_info_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    is_locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source_path: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    license_note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    limitations_note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class RegressionReport(Base):
    __tablename__ = "regression_reports"
    __table_args__ = (Index("ix_regression_reports_decision", "release_decision", "created_at"),)

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    experiment_kind: Mapped[str] = mapped_column(String(16), nullable=False)  # retrieval | rag
    baseline_run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    candidate_run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    release_decision: Mapped[str] = mapped_column(String(32), nullable=False)  # pass|warning|blocked|insufficient_evidence
    unauthorized_leak_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    thresholds_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    report_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class EvaluationJob(Base):
    __tablename__ = "evaluation_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)  # rag_eval | retrieval_eval
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False, index=True)
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_step: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
