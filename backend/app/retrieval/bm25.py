"""BM25 keyword retrieval baseline using rank-bm25."""

from __future__ import annotations

import math
import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging_utils import get_logger
from app.models.entities import Chunk, Document
from app.retrieval.tokenizers import get_tokenizer, tokenize_original

logger = get_logger(__name__)


def tokenize_baseline(text: str) -> list[str]:
    return tokenize_original(text)


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    document_name: str
    title: str
    page_number: int
    text: str
    source_type: str
    collection_id: str
    patient_scope: str | None


@dataclass(frozen=True)
class RetrievalHit:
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
    patient_scope: str | None


@dataclass(frozen=True)
class SearchExecution:
    hits: list[RetrievalHit]
    total_candidates_considered: int
    retrieval_latency_ms: float


class BM25Retriever:
    """In-memory BM25Okapi index with optional disk persistence and scope isolation."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        variant: str = "okapi",
        tokenizer_name: str = "baseline_alnum_lowercase",
    ) -> None:
        self.k1 = k1
        self.b = b
        self.variant = variant
        self.tokenizer_name = tokenizer_name
        # Validate tokenizer eagerly
        get_tokenizer(tokenizer_name)
        self.records: list[ChunkRecord] = []
        self._bm25: BM25Okapi | None = None
        self.indexing_time_ms: float = 0.0

    @property
    def is_built(self) -> bool:
        return self._bm25 is not None and len(self.records) > 0

    def build(self, records: list[ChunkRecord]) -> float:
        start = time.perf_counter()
        self.records = list(records)
        if not self.records:
            self._bm25 = None
            self.indexing_time_ms = (time.perf_counter() - start) * 1000.0
            return self.indexing_time_ms

        tok_fn = get_tokenizer(self.tokenizer_name)
        tokenized = [
            tok_fn(f"{r.title} {r.text}" if r.title and r.title not in r.text[:200] else r.text)
            for r in self.records
        ]
        # Guarantee at least one non-empty token list so BM25Okapi never divides by zero
        if not any(tokenized):
            self._bm25 = None
        else:
            self._bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)
            if self.variant == "okapi_positive_idf":
                # Lucene-style strictly positive IDF prevents zero-score blind spots on tiny
                # corpora (e.g. N=2, df=1 gives raw Robertson IDF = log(1.5/1.5) = 0.0) while
                # keeping zero TF contribution equal to 0.0 (unlike BM25Plus additive delta).
                doc_freqs: dict[str, int] = {}
                for doc_tokens in tokenized:
                    for term in set(doc_tokens):
                        doc_freqs[term] = doc_freqs.get(term, 0) + 1
                n_docs = len(tokenized)
                self._bm25.idf = {
                    term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
                    for term, freq in doc_freqs.items()
                }

        self.indexing_time_ms = (time.perf_counter() - start) * 1000.0
        return self.indexing_time_ms

    def search(
        self,
        query: str,
        top_k: int = 10,
        collection_id: str | None = None,
        patient_scope: str | None = None,
        deduplicate_by_document: bool = True,
    ) -> SearchExecution:
        start = time.perf_counter()
        if not self.is_built or self._bm25 is None:
            return SearchExecution(hits=[], total_candidates_considered=0, retrieval_latency_ms=0.0)

        q_tokens = get_tokenizer(self.tokenizer_name)(query)
        if not q_tokens:
            elapsed = (time.perf_counter() - start) * 1000.0
            return SearchExecution(hits=[], total_candidates_considered=0, retrieval_latency_ms=elapsed)

        scores = self._bm25.get_scores(q_tokens)

        # Apply strict scope filtering before selecting top-K
        if collection_id is not None or patient_scope is not None:
            allowed_indices = [
                i
                for i, rec in enumerate(self.records)
                if (collection_id is None or rec.collection_id == collection_id)
                and (patient_scope is None or rec.patient_scope == patient_scope)
            ]
        else:
            allowed_indices = list(range(len(self.records)))

        if not allowed_indices:
            elapsed = (time.perf_counter() - start) * 1000.0
            return SearchExecution(hits=[], total_candidates_considered=0, retrieval_latency_ms=elapsed)

        allowed_arr = np.asarray(allowed_indices, dtype=np.int64)
        allowed_scores = scores[allowed_arr]
        order = np.argsort(allowed_scores)[::-1]

        hits: list[RetrievalHit] = []
        seen_docs: set[str] = set()
        for pos in order:
            idx = int(allowed_arr[pos])
            score = float(scores[idx])
            if score <= 0.0:
                break
            rec = self.records[idx]
            if deduplicate_by_document and rec.document_id in seen_docs:
                continue
            seen_docs.add(rec.document_id)
            hits.append(
                RetrievalHit(
                    rank=len(hits) + 1,
                    document_id=rec.document_id,
                    chunk_id=rec.chunk_id,
                    document_name=rec.document_name,
                    title=rec.title,
                    page_number=rec.page_number,
                    passage=rec.text[:600],
                    score=round(score, 6),
                    score_type="bm25_okapi_raw",
                    source_type=rec.source_type,
                    collection_id=rec.collection_id,
                    patient_scope=rec.patient_scope,
                )
            )
            if len(hits) >= top_k:
                break

        elapsed = (time.perf_counter() - start) * 1000.0
        return SearchExecution(
            hits=hits,
            total_candidates_considered=len(allowed_indices),
            retrieval_latency_ms=round(elapsed, 4),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "variant": self.variant,
            "tokenizer_name": self.tokenizer_name,
            "records": self.records,
            "bm25": self._bm25,
            "indexing_time_ms": self.indexing_time_ms,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> BM25Retriever:
        with path.open("rb") as f:
            payload = pickle.load(f)
        inst = cls(
            k1=payload["k1"],
            b=payload["b"],
            variant=payload.get("variant", "okapi"),
            tokenizer_name=payload.get("tokenizer_name", "baseline_alnum_lowercase"),
        )
        inst.records = payload["records"]
        inst._bm25 = payload["bm25"]
        inst.indexing_time_ms = payload.get("indexing_time_ms", 0.0)
        return inst


def build_bm25_from_db(
    db: Session,
    collection_id: str | None = None,
    k1: float | None = None,
    b: float | None = None,
    variant: str = "okapi_positive_idf",
    tokenizer_name: str = "baseline_alnum_lowercase",
) -> BM25Retriever:
    settings = get_settings()
    stmt = (
        select(Chunk, Document.title)
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == "indexed")
    )
    if collection_id is not None:
        stmt = stmt.where(Chunk.collection_id == collection_id)

    rows = db.execute(stmt).all()
    records = [
        ChunkRecord(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            title=title or chunk.document_name,
            page_number=chunk.page_number,
            text=chunk.chunk_text,
            source_type=chunk.source_type,
            collection_id=chunk.collection_id,
            patient_scope=chunk.patient_scope,
        )
        for chunk, title in rows
    ]
    retriever = BM25Retriever(
        k1=settings.default_bm25_k1 if k1 is None else k1,
        b=settings.default_bm25_b if b is None else b,
        variant=variant,
        tokenizer_name=tokenizer_name,
    )
    retriever.build(records)
    return retriever


class BM25IndexManager:
    """Singleton-style live index cache synchronized on ingestion/deletion."""

    def __init__(self) -> None:
        self._retriever: BM25Retriever | None = None

    def index_path(self) -> Path:
        return Path(get_settings().index_dir) / "bm25_global.pkl"

    @property
    def is_loaded(self) -> bool:
        return self._retriever is not None and self._retriever.is_built

    def get_or_load(self, db: Session) -> BM25Retriever:
        if self._retriever is not None:
            return self._retriever
        path = self.index_path()
        if path.exists():
            try:
                self._retriever = BM25Retriever.load(path)
                return self._retriever
            except Exception as exc:
                logger.warning("Failed loading cached BM25 index (%s); rebuilding.", exc)
        return self.rebuild(db)

    def rebuild(self, db: Session, variant: str = "okapi_positive_idf") -> BM25Retriever:
        retriever = build_bm25_from_db(db, variant=variant)
        retriever.save(self.index_path())
        self._retriever = retriever
        logger.info(
            "Rebuilt global BM25 index (%d chunks) in %.2f ms",
            len(retriever.records),
            retriever.indexing_time_ms,
        )
        return retriever


bm25_manager = BM25IndexManager()
