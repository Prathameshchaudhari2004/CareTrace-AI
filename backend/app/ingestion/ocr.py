"""Tesseract OCR discovery and safe wrapper."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from app.core.config import get_settings

WINDOWS_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


@dataclass(frozen=True)
class OCRStatus:
    available: bool
    executable: str | None
    version: str | None
    guidance: str | None = None


def detect_tesseract() -> OCRStatus:
    settings = get_settings()
    candidates: list[str] = []
    if settings.tesseract_cmd:
        candidates.append(settings.tesseract_cmd)
    found_on_path = shutil.which("tesseract")
    if found_on_path:
        candidates.append(found_on_path)
    for win_path in WINDOWS_CANDIDATES:
        if win_path.exists():
            candidates.append(str(win_path))

    for exe in candidates:
        if not Path(exe).exists():
            continue
        try:
            proc = subprocess.run(
                [exe, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            first_line = (proc.stdout or proc.stderr or "").strip().splitlines()
            ver = first_line[0] if first_line else "unknown"
            return OCRStatus(available=True, executable=exe, version=ver)
        except (OSError, subprocess.SubprocessError):
            continue

    return OCRStatus(
        available=False,
        executable=None,
        version=None,
        guidance=(
            "Tesseract OCR binary was not found on this machine. "
            "On Windows, install Tesseract (e.g. `winget install UB-Mannheim.TesseractOCR`) "
            "or set TESSERACT_CMD in .env to the tesseract.exe path. "
            "Native text PDFs, TXT, and CSV files continue to work without OCR."
        ),
    )


def ocr_image(image: Image.Image) -> str:
    """Run OCR on a PIL Image using Tesseract. Raises RuntimeError if unavailable."""
    status = detect_tesseract()
    if not status.available or not status.executable:
        raise RuntimeError(status.guidance or "Tesseract OCR is unavailable.")

    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = status.executable
    return pytesseract.image_to_string(image)
