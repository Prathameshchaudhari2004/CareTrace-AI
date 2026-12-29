"""Chunking strategies (Phase 2 baseline: full_document, fixed, recursive).

Sentence-based and semantic embedding chunkers are added in Phase 3/4 once
sentence-transformers is installed so we can benchmark them under identical
evaluation protocols.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


@dataclass(frozen=True)
class ChunkPiece:
    chunk_index: int
    page_number: int
    chunk_text: str
    token_estimate: int


def estimate_tokens(text: str) -> int:
    """Fast deterministic word-to-subword token estimate (approx 1.3x words)."""
    words = len(text.split())
    if words == 0:
        return 0
    return max(words, int(round(words * 1.28)))


def _split_words_with_overlap(words: list[str], chunk_words: int, overlap_words: int) -> list[str]:
    if not words:
        return []
    if chunk_words <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    step = chunk_words - overlap_words
    out: list[str] = []
    start = 0
    while start < len(words):
        window = words[start : start + chunk_words]
        out.append(" ".join(window).strip())
        if start + chunk_words >= len(words):
            break
        start += step
    return out


def chunk_fixed(
    text: str,
    chunk_size_tokens: int = 256,
    overlap_tokens: int = 32,
) -> list[str]:
    """Fixed word-budget chunking approximating token limits without silent truncation."""
    words_per_chunk = max(16, int(chunk_size_tokens / 1.28))
    overlap_words = min(words_per_chunk - 1, max(0, int(overlap_tokens / 1.28)))
    return _split_words_with_overlap(text.split(), words_per_chunk, overlap_words)


def chunk_recursive(
    text: str,
    chunk_size_tokens: int = 256,
    overlap_tokens: int = 32,
) -> list[str]:
    """Recursive paragraph -> sentence -> fixed-word chunking preserving boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if estimate_tokens(cleaned) <= chunk_size_tokens:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if estimate_tokens(para) <= chunk_size_tokens:
            units.append(para)
        else:
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sents:
                if estimate_tokens(sent) <= chunk_size_tokens:
                    units.append(sent)
                else:
                    # Single oversized sentence: fall back to safe overlap split (never truncate!)
                    units.extend(chunk_fixed(sent, chunk_size_tokens, overlap_tokens))

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        utok = estimate_tokens(unit)
        if current and current_tokens + utok > chunk_size_tokens:
            chunks.append("\n\n".join(current).strip())
            # Seed overlap from trailing units if they fit inside overlap budget
            if overlap_tokens > 0:
                overlap_buf: list[str] = []
                otok = 0
                for prev in reversed(current):
                    ptok = estimate_tokens(prev)
                    if otok + ptok <= overlap_tokens:
                        overlap_buf.insert(0, prev)
                        otok += ptok
                    else:
                        break
                current = overlap_buf
                current_tokens = otok
            else:
                current = []
                current_tokens = 0
        current.append(unit)
        current_tokens += utok

    if current:
        chunks.append("\n\n".join(current).strip())
    return chunks


def chunk_pages(
    pages: list[tuple[int, str]],
    strategy: str = "recursive",
    chunk_size_tokens: int = 256,
    overlap_tokens: int = 32,
) -> list[ChunkPiece]:
    pieces: list[ChunkPiece] = []
    idx = 0
    for page_num, text in pages:
        text = (text or "").strip()
        if not text:
            continue
        if strategy == "full_document":
            texts = [text]
        elif strategy == "fixed":
            texts = chunk_fixed(text, chunk_size_tokens=chunk_size_tokens, overlap_tokens=overlap_tokens)
        elif strategy == "recursive":
            texts = chunk_recursive(text, chunk_size_tokens=chunk_size_tokens, overlap_tokens=overlap_tokens)
        else:
            raise ValueError(
                f"Unknown or not-yet-enabled chunking strategy '{strategy}'. "
                "Phase 2 supports: full_document, fixed, recursive."
            )

        for t in texts:
            if not t:
                continue
            pieces.append(
                ChunkPiece(
                    chunk_index=idx,
                    page_number=page_num,
                    chunk_text=t,
                    token_estimate=estimate_tokens(t),
                )
            )
            idx += 1
    return pieces
