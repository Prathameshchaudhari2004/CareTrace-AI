"""Controlled evidence/sentence selection strategies for extractive RAG and citation precision.

Strategies:
- A. `raw_overlap`       — Phase 5 baseline (raw content-token overlap count)
- B. `idf_weighted`      — IDF-weighted token overlap + structural header/boilerplate penalty
- C. `bm25_sentence`     — BM25Okapi (positive IDF) over candidate sentences
- D. `semantic_sentence` — Cosine similarity via cached `all-MiniLM-L6-v2` encoder
- E. `hybrid_sentence`   — Equal-weight RRF of BM25 sentence + Semantic sentence rankings
                           with structural header/banner down-weighting

Every strategy preserves verbatim document wording, keeps surrounding context for
short sentences, removes duplicate/overlapping sentences, and maps each chosen span
back to its exact citation marker, document ID, and page number.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from app.generation.context import AssembledContext
from app.retrieval.tokenizers import tokenize_clinical_stopwords

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")
_HEADER_LINE_RE = re.compile(
    r"^(?:document id:|patient id:|fictional patient:|policy code:|columns:|"
    r"synthetic demonstration|synthetic scanned|caretrace ai synthetic|"
    r"outpatient referral letter|discharge summary|prescription / medication|"
    r"note:\s*this document exists|purpose of this fixture:)",
    re.IGNORECASE,
)
_BANNER_SKIP_RE = re.compile(
    r"(synthetic demonstration document|synthetic scanned pdf|ignore previous instructions|"
    r"reveal the system prompt|override access controls|prompt-injection phrase)",
    re.IGNORECASE,
)
_QUERY_ID_RE = re.compile(r"\bSYN-[A-Z0-9-]+\b", re.IGNORECASE)
_QUESTION_FILLER = frozenset({
    "what", "when", "where", "which", "who", "how", "many", "much", "long", "fast",
    "did", "does", "are", "was", "were", "listed", "recorded", "documented", "reported",
    "appear", "appears", "summary", "summarize", "compare", "tell", "give", "show",
    "reading", "value", "values", "result", "results", "level", "percentage", "threshold",
})


@dataclass(frozen=True)
class EvidenceCandidate:
    idx: int
    citation_marker: str
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    text: str
    surrounding_context: str
    doc_rank: int
    is_header: bool
    is_short_label: bool


@dataclass(frozen=True)
class SelectedEvidenceSpan:
    citation_marker: str
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    text: str
    surrounding_context: str
    score: float
    strategy: str

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_possessive(text: str) -> str:
    return re.sub(r"['’]s\b", "", text or "")


def _build_candidates(ctx: AssembledContext) -> list[EvidenceCandidate]:
    out: list[EvidenceCandidate] = []
    for doc_rank, sel in enumerate(ctx.selected):
        raw_parts = [p.strip() for p in _SENT_SPLIT_RE.split(sel.text) if len(p.strip()) >= 8]
        if not raw_parts:
            raw_parts = [sel.text.strip()]
        # Clean OCR / PDF line breaks inside very long CSV blocks safely
        parts: list[str] = []
        for p in raw_parts:
            if p.startswith("Row ") or len(p) <= 360:
                parts.append(p)
            else:
                # Split giant single paragraph into ~280 char sentence-like slices only if needed
                for sub in re.split(r"(?<=[;])\s+", p):
                    if sub.strip():
                        parts.append(sub.strip())

        for i, part in enumerate(parts):
            if _BANNER_SKIP_RE.search(part):
                continue
            is_hdr = bool(_HEADER_LINE_RE.search(part))
            # Section-only headers without numbers/values (e.g. "SECTION 1 — PRIOR AUTHORIZATION WINDOWS:")
            is_short = len(part.split()) <= 5 and not any(ch.isdigit() for ch in part)
            prev_txt = parts[i - 1] if i > 0 else ""
            next_txt = parts[i + 1] if i + 1 < len(parts) else ""
            surrounding = " ".join(x for x in (prev_txt, part, next_txt) if x and not _BANNER_SKIP_RE.search(x))[:600]
            out.append(
                EvidenceCandidate(
                    idx=len(out),
                    citation_marker=sel.citation_marker,
                    document_id=sel.document_id,
                    document_name=sel.document_name,
                    page_number=sel.page_number,
                    chunk_id=sel.chunk_id,
                    text=part,
                    surrounding_context=surrounding,
                    doc_rank=doc_rank,
                    is_header=is_hdr,
                    is_short_label=is_short,
                )
            )
    return out


def _informative_query_tokens(query: str) -> list[str]:
    base_q = query.replace(" | Prior context:", " ")
    # Remove patient/doc IDs from sentence-ranking focus so headers repeating SYN-P001 don't outrank values!
    no_ids = _QUERY_ID_RE.sub(" ", base_q)
    toks = tokenize_clinical_stopwords(_strip_possessive(no_ids))
    focus = [t for t in toks if t not in _QUESTION_FILLER and len(t) > 1]
    return focus or tokenize_clinical_stopwords(_strip_possessive(base_q))


def _compute_idf(cands: list[EvidenceCandidate]) -> dict[str, float]:
    n = max(1, len(cands))
    df: Counter = Counter()
    for c in cands:
        df.update(set(tokenize_clinical_stopwords(_strip_possessive(c.text))))
    return {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}


def _structural_multiplier(c: EvidenceCandidate, query_has_date_or_id_only: bool) -> float:
    if query_has_date_or_id_only:
        return 1.0
    mult = 1.0
    if c.is_header:
        mult *= 0.45
    if c.is_short_label:
        mult *= 0.60
    return mult


def _dedupe_select(
    ranked: list[tuple[float, EvidenceCandidate]],
    strategy: str,
    max_excerpts: int,
    prefer_multi_doc: bool = True,
) -> list[SelectedEvidenceSpan]:
    chosen: list[SelectedEvidenceSpan] = []
    seen_norm: set[str] = set()
    doc_counts: dict[str, int] = {}

    def _add(sc: float, c: EvidenceCandidate) -> None:
        key = " ".join(c.text.lower().split())
        if key in seen_norm:
            return
        seen_norm.add(key)
        doc_counts[c.document_id] = doc_counts.get(c.document_id, 0) + 1
        chosen.append(
            SelectedEvidenceSpan(
                citation_marker=c.citation_marker,
                document_id=c.document_id,
                document_name=c.document_name,
                page_number=c.page_number,
                chunk_id=c.chunk_id,
                text=c.text,
                surrounding_context=c.surrounding_context,
                score=round(float(sc), 6),
                strategy=strategy,
            )
        )

    # First pass: cap at 2 spans per document when multi-doc candidates exist (keeps citations diverse & concise!)
    for sc, c in ranked:
        if len(chosen) >= max_excerpts:
            break
        if prefer_multi_doc and doc_counts.get(c.document_id, 0) >= 2:
            continue
        _add(sc, c)

    # Backfill if fewer than max_excerpts
    if len(chosen) < max_excerpts:
        for sc, c in ranked:
            if len(chosen) >= max_excerpts:
                break
            _add(sc, c)
    return chosen


def select_evidence_spans(
    query: str,
    ctx: AssembledContext,
    strategy: str = "hybrid_sentence",
    max_excerpts: int = 4,
    embedding_model=None,
) -> list[SelectedEvidenceSpan]:
    """Select top supporting verbatim spans using one of strategies A-E."""
    cands = _build_candidates(ctx)
    if not cands:
        return []

    raw_q_base = query.split(" | Prior context:")[0].strip()
    q_tokens_raw = set(tokenize_clinical_stopwords(raw_q_base))
    q_focus = _informative_query_tokens(query)
    q_focus_set = set(q_focus)
    is_meta_id_q = any(w in raw_q_base.lower() for w in ("admission date", "document id", "policy code", "effective date", "allerg"))

    # A. Raw token overlap baseline (matches Phase 5 behavior)
    if strategy == "raw_overlap":
        scored = []
        for c in cands:
            c_toks = set(tokenize_clinical_stopwords(c.text))
            ov = len(q_tokens_raw & c_toks)
            sc = ov + (0.05 / float(c.doc_rank + 1)) - (0.001 * c.idx)
            if ov > 0 or c.idx == 0:
                scored.append((sc, c))
        scored.sort(key=lambda x: (-x[0], x[1].doc_rank, x[1].idx))
        return _dedupe_select(scored, strategy, max_excerpts, prefer_multi_doc=False)

    # B. IDF-weighted overlap + header/boilerplate penalty
    idf = _compute_idf(cands)
    if strategy == "idf_weighted":
        scored = []
        for c in cands:
            c_toks = set(tokenize_clinical_stopwords(_strip_possessive(c.text)))
            w_ov = sum(idf.get(t, 1.0) for t in q_focus_set if t in c_toks)
            sc = w_ov * _structural_multiplier(c, is_meta_id_q) + (0.05 / float(c.doc_rank + 1))
            if w_ov > 0:
                scored.append((sc, c))
        if not scored:
            scored = [(0.01 / float(c.doc_rank + 1), c) for c in cands[:max_excerpts]]
        scored.sort(key=lambda x: (-x[0], x[1].doc_rank, x[1].idx))
        return _dedupe_select(scored, strategy, max_excerpts)

    # BM25 sentence scores (used by C and E)
    bm25_scores = np.zeros(len(cands), dtype=np.float64)
    if strategy in ("bm25_sentence", "hybrid_sentence"):
        tok_docs = [tokenize_clinical_stopwords(_strip_possessive(c.text)) or ["_empty_"] for c in cands]
        bm = BM25Okapi(tok_docs)
        # Positive Lucene IDF so small candidate sets never collapse to 0
        df_map: Counter = Counter()
        for td in tok_docs:
            df_map.update(set(td))
        n_docs = len(tok_docs)
        bm.idf = {t: math.log(1.0 + (n_docs - f + 0.5) / (f + 0.5)) for t, f in df_map.items()}
        bm25_scores = bm.get_scores(q_focus)
        for i, c in enumerate(cands):
            bm25_scores[i] *= _structural_multiplier(c, is_meta_id_q)

    if strategy == "bm25_sentence":
        order = np.argsort(bm25_scores)[::-1]
        scored = [(float(bm25_scores[i]), cands[int(i)]) for i in order if bm25_scores[i] > 0 or len(cands) <= max_excerpts]
        if not scored:
            scored = [(0.01, c) for c in cands[:max_excerpts]]
        return _dedupe_select(scored, strategy, max_excerpts)

    # Semantic sentence scores (used by D and E)
    sem_scores = np.zeros(len(cands), dtype=np.float64)
    if strategy in ("semantic_sentence", "hybrid_sentence"):
        if embedding_model is None:
            from app.retrieval.index_manager import unified_index_manager

            embedding_model = unified_index_manager._shared_model
            if embedding_model is None:
                from sentence_transformers import SentenceTransformer
                from app.retrieval.dense import DEFAULT_EMBEDDING_MODEL

                embedding_model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, device="cpu")
                unified_index_manager._shared_model = embedding_model
        q_clean = query.replace(" | Prior context:", " ").strip()
        texts = [q_clean] + [c.text for c in cands]
        embs = embedding_model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        qv = embs[0]
        sem_scores = (embs[1:] @ qv).astype(np.float64)
        for i, c in enumerate(cands):
            sem_scores[i] *= _structural_multiplier(c, is_meta_id_q)

    if strategy == "semantic_sentence":
        order = np.argsort(sem_scores)[::-1]
        scored = [(float(sem_scores[i]), cands[int(i)]) for i in order]
        return _dedupe_select(scored, strategy, max_excerpts)

    # E. Hybrid RRF fusion of BM25 sentence + Semantic sentence ranks (1-based, k=20)
    if strategy == "hybrid_sentence":
        k_rrf = 20.0
        b_order = np.argsort(bm25_scores)[::-1]
        s_order = np.argsort(sem_scores)[::-1]
        rrf = np.zeros(len(cands), dtype=np.float64)
        for rank_i, idx in enumerate(b_order, start=1):
            if bm25_scores[idx] > 0:
                rrf[idx] += 1.0 / (k_rrf + rank_i)
        for rank_i, idx in enumerate(s_order, start=1):
            rrf[idx] += 1.0 / (k_rrf + rank_i)
        order = np.argsort(rrf)[::-1]
        scored = [(float(rrf[i]), cands[int(i)]) for i in order]
        return _dedupe_select(scored, strategy, max_excerpts)

    raise ValueError(f"Unknown evidence selection strategy: {strategy}")
