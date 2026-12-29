"""Format-specific text extractors with OCR fallback for scanned documents/images."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from PIL import Image

from app.core.config import get_settings
from app.ingestion.normalizer import normalize_text
from app.ingestion.ocr import detect_tesseract, ocr_image

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".png", ".jpg", ".jpeg"}


@dataclass
class ExtractedPage:
    page_number: int
    raw_text: str
    normalized_text: str
    extraction_method: str  # native_pdf | ocr | text | csv | json_corpus


@dataclass
class ExtractionResult:
    pages: list[ExtractedPage]
    title: str
    ocr_used: bool = False
    ocr_required_but_unavailable: bool = False
    warnings: list[str] = field(default_factory=list)


def validate_file_input(filename: str, size_bytes: int) -> tuple[str, str | None]:
    """Validate extension and upload size. Returns (extension, error_message)."""
    settings = get_settings()
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return ext, f"Unsupported file format '{ext or 'none'}'. Supported formats: {allowed}."
    if size_bytes <= 0:
        return ext, "Uploaded file is empty (0 bytes)."
    if size_bytes > settings.max_upload_bytes:
        return ext, (
            f"File size ({size_bytes / (1024 * 1024):.2f} MB) exceeds maximum limit "
            f"of {settings.max_upload_size_mb} MB."
        )
    return ext, None


def extract_txt(data: bytes, filename: str) -> ExtractionResult:
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1", errors="replace")
    norm = normalize_text(raw)
    first_line = next((line.strip() for line in norm.splitlines() if line.strip()), Path(filename).stem)
    return ExtractionResult(
        pages=[
            ExtractedPage(
                page_number=1,
                raw_text=raw,
                normalized_text=norm,
                extraction_method="text",
            )
        ],
        title=first_line[:200],
    )


def extract_csv(data: bytes, filename: str) -> ExtractionResult:
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw = data.decode("latin-1", errors="replace")
    reader = csv.reader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        return ExtractionResult(pages=[], title=Path(filename).stem, warnings=["CSV contains no rows."])

    headers = [h.strip() for h in rows[0]]
    formatted_lines = [f"Columns: {', '.join(headers)}"]
    for idx, row in enumerate(rows[1:], start=1):
        if not any(cell.strip() for cell in row):
            continue
        pairs = [
            f"{headers[i] if i < len(headers) else f'col_{i+1}'}: {val.strip()}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        formatted_lines.append(f"Row {idx}: " + " | ".join(pairs))

    text_repr = "\n".join(formatted_lines)
    norm = normalize_text(text_repr)
    return ExtractionResult(
        pages=[
            ExtractedPage(
                page_number=1,
                raw_text=raw,
                normalized_text=norm,
                extraction_method="csv",
            )
        ],
        title=Path(filename).stem,
    )


def extract_pdf(data: bytes, filename: str) -> ExtractionResult:
    settings = get_settings()
    doc = pymupdf.open(stream=data, filetype="pdf")
    pages: list[ExtractedPage] = []
    ocr_used = False
    ocr_missing = False
    warnings: list[str] = []

    try:
        meta_title = (doc.metadata or {}).get("title") or ""
        ocr_status = None

        for idx, page in enumerate(doc, start=1):
            raw_native = page.get_text("text") or ""
            non_ws = len("".join(raw_native.split()))
            method = "native_pdf"
            raw_text = raw_native

            if non_ws < settings.ocr_text_char_threshold:
                if ocr_status is None:
                    ocr_status = detect_tesseract()
                if ocr_status.available:
                    pix = page.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_raw = ocr_image(img)
                    if len("".join(ocr_raw.split())) > non_ws:
                        raw_text = ocr_raw
                        method = "ocr"
                        ocr_used = True
                else:
                    ocr_missing = True
                    warnings.append(
                        f"Page {idx} appears scanned/image-only ({non_ws} non-whitespace native chars), "
                        f"but Tesseract OCR is unavailable."
                    )

            pages.append(
                ExtractedPage(
                    page_number=idx,
                    raw_text=raw_text,
                    normalized_text=normalize_text(raw_text),
                    extraction_method=method,
                )
            )
    finally:
        doc.close()

    title = meta_title.strip()[:200] if meta_title and meta_title.strip() else Path(filename).stem
    return ExtractionResult(
        pages=pages,
        title=title,
        ocr_used=ocr_used,
        ocr_required_but_unavailable=ocr_missing and all(not p.normalized_text for p in pages),
        warnings=warnings,
    )


def extract_image(data: bytes, filename: str) -> ExtractionResult:
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    status = detect_tesseract()
    if not status.available:
        return ExtractionResult(
            pages=[],
            title=Path(filename).stem,
            ocr_used=False,
            ocr_required_but_unavailable=True,
            warnings=[status.guidance or "Tesseract OCR is unavailable."],
        )

    raw_text = ocr_image(img)
    norm = normalize_text(raw_text)
    return ExtractionResult(
        pages=[
            ExtractedPage(
                page_number=1,
                raw_text=raw_text,
                normalized_text=norm,
                extraction_method="ocr",
            )
        ],
        title=Path(filename).stem,
        ocr_used=True,
    )


def extract_document_content(data: bytes, filename: str, ext: str) -> ExtractionResult:
    if ext == ".pdf":
        return extract_pdf(data, filename)
    if ext == ".txt":
        return extract_txt(data, filename)
    if ext == ".csv":
        return extract_csv(data, filename)
    if ext in {".png", ".jpg", ".jpeg"}:
        return extract_image(data, filename)
    raise ValueError(f"Unsupported extension: {ext}")
