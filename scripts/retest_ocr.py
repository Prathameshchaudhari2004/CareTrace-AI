"""Retest OCR ingestion on the synthetic scanned lab note PNG using Tesseract."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.database.session import SessionLocal  # noqa: E402
from app.ingestion.ocr import detect_tesseract  # noqa: E402
from app.ingestion.service import delete_document, ingest_bytes  # noqa: E402
from app.models.entities import Chunk, Document, DocumentPage  # noqa: E402
from app.retrieval.bm25 import bm25_manager  # noqa: E402


def main() -> int:
    ocr = detect_tesseract()
    print(f"OCR Available: {ocr.available}")
    print(f"Executable   : {ocr.executable}")
    print(f"Version      : {ocr.version}")
    if not ocr.available:
        print(f"Guidance     : {ocr.guidance}")
        return 1

    png_path = REPO_ROOT / "data" / "synthetic" / "syn_p002_scanned_lab_note.png"
    with SessionLocal() as db:
        old = db.execute(
            select(Document).where(Document.filename == png_path.name)
        ).scalar_one_or_none()
        if old is not None:
            print(f"Removing prior '{old.status}' record ({old.id}) before real OCR retest...")
            delete_document(db, old.id)

        outcome = ingest_bytes(
            db=db,
            filename=png_path.name,
            data=png_path.read_bytes(),
            source_type="synthetic_demo",
            collection_id="synthetic_demo",
            patient_scope="SYN-P002",
            document_type="lab_note_image",
            chunking_strategy="recursive",
            chunk_size_tokens=200,
            chunk_overlap_tokens=30,
            save_file=False,
            extra_metadata={"synthetic": True, "retested_with_tesseract": ocr.version},
        )
        print(f"Document ID  : {outcome.document.id}")
        print(f"Status       : {outcome.document.status} | ocr_used={outcome.document.ocr_used}")
        print(f"Message      : {outcome.message}")

        pages = db.execute(
            select(DocumentPage).where(DocumentPage.document_id == outcome.document.id)
        ).scalars().all()
        for p in pages:
            print(f"\n--- Page {p.page_number} ({p.extraction_method}, {p.char_count} chars) ---")
            print(p.normalized_text)

        chunks = db.execute(
            select(Chunk).where(Chunk.document_id == outcome.document.id)
        ).scalars().all()
        print(f"\nChunks created: {len(chunks)}")

        # Keep live global index synced (isolated NFCorpus benchmark index stays separate)
        bm25_manager.rebuild(db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
