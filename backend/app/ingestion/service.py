"""Document ingestion orchestration service."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chunking.base import chunk_pages
from app.core.config import get_settings
from app.core.logging_utils import get_logger
from app.ingestion.extractors import extract_document_content, validate_file_input
from app.ingestion.normalizer import normalize_text, sha256_bytes
from app.models.entities import Chunk, Document, DocumentPage, IngestionLog

logger = get_logger(__name__)


@dataclass
class IngestOutcome:
    document: Document
    duplicate_detected: bool
    message: str


def _log_event(
    db: Session,
    filename: str,
    stage: str,
    level: str,
    message: str,
    document_id: str | None = None,
    details: dict | None = None,
) -> None:
    entry = IngestionLog(
        document_id=document_id,
        filename=filename,
        stage=stage,
        level=level,
        message=message,
        details_json=json.dumps(details or {}),
    )
    db.add(entry)
    getattr(logger, level.lower(), logger.info)("[%s] %s (%s): %s", stage, filename, document_id or "-", message)


def ingest_bytes(
    db: Session,
    filename: str,
    data: bytes,
    source_type: str = "uploaded",
    collection_id: str = "default",
    patient_scope: str | None = None,
    document_type: str = "general",
    chunking_strategy: str = "recursive",
    chunk_size_tokens: int = 256,
    chunk_overlap_tokens: int = 32,
    save_file: bool = True,
    document_id_override: str | None = None,
    extra_metadata: dict | None = None,
) -> IngestOutcome:
    """Validate, deduplicate, extract, normalize, chunk, and persist a document."""
    settings = get_settings()
    safe_name = Path(filename).name
    ext, err = validate_file_input(safe_name, len(data))
    if err:
        _log_event(db, safe_name, "validation", "ERROR", err)
        db.commit()
        raise ValueError(err)

    content_hash = sha256_bytes(data)
    existing = db.execute(
        select(Document).where(
            Document.content_hash == content_hash,
            Document.collection_id == collection_id,
        )
    ).scalar_one_or_none()

    if existing is not None:
        _log_event(
            db,
            safe_name,
            "deduplication",
            "WARNING",
            f"Duplicate content hash detected; matches existing document {existing.id}.",
            document_id=existing.id,
        )
        db.commit()
        return IngestOutcome(
            document=existing,
            duplicate_detected=True,
            message=f"Duplicate document detected (matches '{existing.filename}', id={existing.id}).",
        )

    doc_id = document_id_override or f"doc_{uuid.uuid4().hex[:12]}"
    stored_path: str | None = None
    if save_file:
        upload_root = Path(settings.upload_dir) / collection_id
        upload_root.mkdir(parents=True, exist_ok=True)
        target = upload_root / f"{doc_id}_{safe_name}"
        target.write_bytes(data)
        stored_path = str(target)

    doc = Document(
        id=doc_id,
        filename=safe_name,
        title=Path(safe_name).stem,
        file_path=stored_path,
        file_format=ext.lstrip("."),
        file_size_bytes=len(data),
        content_hash=content_hash,
        source_type=source_type,
        collection_id=collection_id,
        patient_scope=patient_scope,
        document_type=document_type,
        status="processing",
        raw_metadata_json=json.dumps(extra_metadata or {}),
    )
    db.add(doc)
    db.flush()
    _log_event(db, safe_name, "start", "INFO", "Ingestion started.", document_id=doc.id)

    try:
        result = extract_document_content(data, safe_name, ext)
    except Exception as exc:
        doc.status = "failed"
        doc.error_message = str(exc)
        _log_event(db, safe_name, "extraction", "ERROR", f"Extraction failed: {exc}", document_id=doc.id)
        db.commit()
        db.refresh(doc)
        return IngestOutcome(
            document=doc,
            duplicate_detected=False,
            message=f"Extraction failed and logged: {exc}",
        )

    for warn in result.warnings:
        _log_event(db, safe_name, "extraction", "WARNING", warn, document_id=doc.id)

    doc.title = result.title or doc.title
    doc.ocr_used = result.ocr_used
    doc.page_count = len(result.pages)

    if result.ocr_required_but_unavailable:
        doc.status = "ocr_unavailable"
        doc.error_message = " ".join(result.warnings) or "OCR required but Tesseract binary is not installed."
        _log_event(db, safe_name, "ocr", "ERROR", doc.error_message, document_id=doc.id)
        db.commit()
        db.refresh(doc)
        return IngestOutcome(
            document=doc,
            duplicate_detected=False,
            message=doc.error_message,
        )

    non_empty_pages: list[tuple[int, str]] = []
    for p in result.pages:
        db.add(
            DocumentPage(
                document_id=doc.id,
                page_number=p.page_number,
                raw_text=p.raw_text,
                normalized_text=p.normalized_text,
                extraction_method=p.extraction_method,
                char_count=len(p.normalized_text),
            )
        )
        if p.normalized_text:
            non_empty_pages.append((p.page_number, p.normalized_text))

    if not non_empty_pages:
        doc.status = "failed"
        doc.error_message = "No extractable text found in document."
        _log_event(db, safe_name, "extraction", "ERROR", doc.error_message, document_id=doc.id)
        db.commit()
        db.refresh(doc)
        return IngestOutcome(document=doc, duplicate_detected=False, message=doc.error_message)

    chunk_cfg = {"chunk_size_tokens": chunk_size_tokens, "overlap_tokens": chunk_overlap_tokens}
    pieces = chunk_pages(
        non_empty_pages,
        strategy=chunking_strategy,
        chunk_size_tokens=chunk_size_tokens,
        overlap_tokens=chunk_overlap_tokens,
    )
    for piece in pieces:
        db.add(
            Chunk(
                chunk_id=f"{doc.id}::{chunking_strategy}::{piece.chunk_index}",
                document_id=doc.id,
                document_name=doc.filename,
                page_number=piece.page_number,
                chunk_text=piece.chunk_text,
                chunk_index=piece.chunk_index,
                token_estimate=piece.token_estimate,
                source_type=source_type,
                collection_id=collection_id,
                patient_scope=patient_scope,
                chunking_strategy=chunking_strategy,
                chunk_config_json=json.dumps(chunk_cfg),
            )
        )

    doc.status = "indexed"
    _log_event(
        db,
        safe_name,
        "complete",
        "INFO",
        f"Indexed {len(non_empty_pages)} page(s) into {len(pieces)} chunk(s) using '{chunking_strategy}'.",
        document_id=doc.id,
        details={"ocr_used": doc.ocr_used, "chunk_count": len(pieces)},
    )
    db.commit()
    db.refresh(doc)
    return IngestOutcome(
        document=doc,
        duplicate_detected=False,
        message=f"Indexed '{safe_name}' into {len(pieces)} chunk(s).",
    )


def ingest_structured_text_record(
    db: Session,
    doc_id: str,
    title: str,
    body_text: str,
    source_type: str,
    collection_id: str,
    document_type: str = "scientific_abstract",
    extra_metadata: dict | None = None,
) -> Document | None:
    """Bulk-friendly helper for public JSONL corpus records (e.g., NFCorpus)."""
    full_raw = f"{title}\n\n{body_text}".strip() if title else body_text.strip()
    norm = normalize_text(full_raw)
    if not norm:
        return None
    content_hash = sha256_bytes(f"{doc_id}::{norm}".encode("utf-8"))
    doc = Document(
        id=doc_id,
        filename=f"{doc_id}.json",
        title=(title or doc_id)[:512],
        file_path=None,
        file_format="jsonl",
        file_size_bytes=len(full_raw.encode("utf-8")),
        content_hash=content_hash,
        source_type=source_type,
        collection_id=collection_id,
        patient_scope=None,
        document_type=document_type,
        page_count=1,
        status="indexed",
        ocr_used=False,
        raw_metadata_json=json.dumps(extra_metadata or {}),
    )
    db.add(doc)
    db.add(
        DocumentPage(
            document_id=doc_id,
            page_number=1,
            raw_text=full_raw,
            normalized_text=norm,
            extraction_method="json_corpus",
            char_count=len(norm),
        )
    )
    from app.chunking.base import estimate_tokens

    db.add(
        Chunk(
            chunk_id=f"{doc_id}::full_document::0",
            document_id=doc_id,
            document_name=f"{doc_id}.json",
            page_number=1,
            chunk_text=norm,
            chunk_index=0,
            token_estimate=estimate_tokens(norm),
            source_type=source_type,
            collection_id=collection_id,
            patient_scope=None,
            chunking_strategy="full_document",
            chunk_config_json=json.dumps({"mode": "title_plus_abstract"}),
        )
    )
    return doc


def delete_document(db: Session, doc_id: str) -> bool:
    doc = db.get(Document, doc_id)
    if doc is None:
        return False
    file_path = doc.file_path
    filename = doc.filename
    db.delete(doc)
    _log_event(db, filename, "delete", "INFO", f"Document {doc_id} deleted from database.", document_id=None)
    db.commit()
    if file_path:
        p = Path(file_path)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                logger.warning("Could not delete stored file %s", p)
    return True
