"""Generate a synthetic 2-page IMAGE-ONLY scanned PDF (zero text layer) to verify real OCR fallback.

Usage:
    python scripts/generate_multipage_scanned_pdf.py
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DIR = REPO_ROOT / "data" / "synthetic"
BANNER = "SYNTHETIC SCANNED PDF - FICTIONAL DATA - NOT A REAL PATIENT RECORD"


def render_page_png(lines: list[str]) -> bytes:
    img = Image.new("RGB", (1654, 2339), color=(252, 252, 250))  # ~200 DPI A4
    draw = ImageDraw.Draw(img)
    try:
        font_banner = ImageFont.truetype("arial.ttf", 24)
        font_title = ImageFont.truetype("arial.ttf", 40)
        font_body = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font_banner = font_title = font_body = ImageFont.load_default()

    draw.rectangle([70, 60, 1584, 130], fill=(255, 244, 224), outline=(180, 83, 9), width=3)
    draw.text((100, 80), BANNER, fill=(140, 56, 5), font=font_banner)

    y = 210
    for i, line in enumerate(lines):
        if not line:
            y += 30
            continue
        draw.text((90, y), line, fill=(20, 35, 48), font=font_title if i == 0 else font_body)
        y += 66 if i == 0 else 52

    buf = io.BytesIO()
    img.convert("L").save(buf, format="JPEG", quality=82, optimize=True)
    return buf.getvalue()


def main() -> int:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SYNTHETIC_DIR / "syn_p002_multipage_scanned_report.pdf"

    page1_png = render_page_png([
        "Pulmonology Scanned Progress Note (Page 1 of 2)",
        "Fictional Patient ID: SYN-P002",
        "Encounter Date: 2026-02-10",
        "",
        "Chief Concern: Persistent dry nocturnal cough for 10 weeks.",
        "Vital Signs (Fictional): BP 122/76 mmHg, HR 72 bpm, SpO2 98%.",
        "Baseline Spirometry: FEV1 84 percent predicted.",
        "Peak Expiratory Flow: 430 L/min.",
        "",
        "Note: This page is rasterized with NO embedded PDF text layer",
        "to verify real multi-page Tesseract OCR fallback.",
    ])
    page2_png = render_page_png([
        "Pulmonology Scanned Progress Note (Page 2 of 2)",
        "Fictional Patient ID: SYN-P002",
        "",
        "Follow-Up Plan (Synthetic Template):",
        "1. Repeat spirometry in 6 weeks at fictional outpatient clinic.",
        "2. Review environmental triggers and nocturnal symptom log.",
        "3. Refer back to primary care if fever or dyspnea develops.",
        "",
        "Verification Marker: MULTIPAGE-OCR-PAGE-TWO-COMPLETE",
    ])

    doc = pymupdf.open()
    for png_bytes in (page1_png, page2_png):
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=png_bytes)
    doc.save(out_path, garbage=4, deflate=True)
    doc.close()

    # Confirm zero native text layer!
    check = pymupdf.open(out_path)
    native_chars = [len((p.get_text("text") or "").strip()) for p in check]
    check.close()
    print(f"[done] Created {out_path} ({out_path.stat().st_size:,} bytes), native_text_chars_per_page={native_chars}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
