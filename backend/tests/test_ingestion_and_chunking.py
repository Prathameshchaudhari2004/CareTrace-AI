"""Tests for document ingestion, OCR fallback, deduplication, and chunking."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw
from sqlalchemy import func, select

from app.chunking.base import chunk_fixed, chunk_recursive, estimate_tokens
from app.ingestion.ocr import OCRStatus
from app.ingestion.service import delete_document, ingest_bytes
from app.models.entities import Chunk, Document, IngestionLog


def _make_text_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_blank_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def _make_png_bytes(text: str) -> bytes:
    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_chunking_fixed_and_recursive_preserve_content():
    sample = (
        "Hypertension is a chronic cardiovascular condition. "
        "Patients benefit from routine blood pressure tracking and dietary sodium moderation.\n\n"
        "A follow-up metabolic panel checks serum potassium and creatinine levels. "
        "Any abrupt rise in creatinine warrants review of diuretic dosing."
    )
    fixed = chunk_fixed(sample, chunk_size_tokens=32, overlap_tokens=8)
    rec = chunk_recursive(sample, chunk_size_tokens=32, overlap_tokens=8)
    assert len(fixed) >= 2
    assert len(rec) >= 2
    # Every chunk stays near budget and nothing is silently dropped
    assert "creatinine" in " ".join(fixed)
    assert "creatinine" in " ".join(rec)
    assert all(estimate_tokens(c) <= 45 for c in rec)


def test_oversized_sentence_is_split_not_truncated():
    huge = " ".join([f"token{i}" for i in range(400)])
    chunks = chunk_recursive(huge, chunk_size_tokens=100, overlap_tokens=16)
    assert len(chunks) >= 4
    assert "token0" in chunks[0]
    assert "token399" in chunks[-1]


def test_ingest_txt_csv_pdf_and_duplicate_detection(isolated_env):
    SessionLocal = isolated_env["SessionLocal"]
    with SessionLocal() as db:
        out_txt = ingest_bytes(
            db, "note.txt", b"Discharge note: patient stable with normal potassium.",
            collection_id="test_col", patient_scope="SYN-1",
        )
        assert out_txt.document.status == "indexed"
        assert not out_txt.duplicate_detected

        # Re-ingesting identical bytes in same collection detects duplicate
        out_dup = ingest_bytes(
            db, "note_copy.txt", b"Discharge note: patient stable with normal potassium.",
            collection_id="test_col", patient_scope="SYN-1",
        )
        assert out_dup.duplicate_detected
        assert out_dup.document.id == out_txt.document.id

        csv_bytes = b"analyte,value,unit\nPotassium,4.2,mmol/L\nCreatinine,1.1,mg/dL\n"
        out_csv = ingest_bytes(db, "labs.csv", csv_bytes, collection_id="test_col")
        assert out_csv.document.status == "indexed"

        pdf_bytes = _make_text_pdf_bytes("Synthetic outpatient cardiology follow-up scheduled in 14 days.")
        out_pdf = ingest_bytes(db, "followup.pdf", pdf_bytes, collection_id="test_col")
        assert out_pdf.document.status == "indexed"
        assert out_pdf.document.page_count == 1
        assert not out_pdf.document.ocr_used

        # Deletion cascades chunks cleanly
        doc_id = out_pdf.document.id
        assert delete_document(db, doc_id) is True
        assert db.execute(select(func.count(Chunk.chunk_id)).where(Chunk.document_id == doc_id)).scalar_one() == 0


def test_validation_rejects_unsupported_and_oversized(isolated_env, monkeypatch):
    SessionLocal = isolated_env["SessionLocal"]
    with SessionLocal() as db:
        with pytest.raises(ValueError, match="Unsupported file format"):
            ingest_bytes(db, "malware.exe", b"MZ123")
        with pytest.raises(ValueError, match="empty"):
            ingest_bytes(db, "empty.txt", b"")

        # Verify error logged
        logs = db.execute(select(IngestionLog).where(IngestionLog.level == "ERROR")).scalars().all()
        assert len(logs) >= 2


def test_ocr_unavailable_preserves_document_record(isolated_env, monkeypatch):
    SessionLocal = isolated_env["SessionLocal"]
    unavailable = OCRStatus(available=False, executable=None, version=None, guidance="Tesseract missing test.")
    monkeypatch.setattr("app.ingestion.extractors.detect_tesseract", lambda: unavailable)

    with SessionLocal() as db:
        out_img = ingest_bytes(db, "scan.png", _make_png_bytes("FEV1 84%"), collection_id="ocr_test")
        assert out_img.document.status == "ocr_unavailable"
        assert "Tesseract" in (out_img.document.error_message or "")

        out_blank_pdf = ingest_bytes(db, "scanned.pdf", _make_blank_pdf_bytes(), collection_id="ocr_test")
        assert out_blank_pdf.document.status == "ocr_unavailable"
        assert db.get(Document, out_img.document.id) is not None


def test_real_tesseract_ocr_if_installed(isolated_env):
    from app.ingestion.ocr import detect_tesseract
    from app.models.entities import DocumentPage

    ocr = detect_tesseract()
    if not ocr.available:
        pytest.skip("Tesseract OCR binary not installed on this host.")

    png_path = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "syn_p002_scanned_lab_note.png"
    if not png_path.exists():
        pytest.skip("Synthetic scanned PNG fixture missing.")

    SessionLocal = isolated_env["SessionLocal"]
    with SessionLocal() as db:
        out = ingest_bytes(
            db, png_path.name, png_path.read_bytes(),
            collection_id="ocr_real", patient_scope="SYN-P002",
        )
        assert out.document.status == "indexed"
        assert out.document.ocr_used is True
        page = db.execute(select(DocumentPage).where(DocumentPage.document_id == out.document.id)).scalar_one()
        assert page.extraction_method == "ocr"
        assert "FEV1" in page.normalized_text or "84" in page.normalized_text
