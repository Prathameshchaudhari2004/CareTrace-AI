"""Unified index manager keeping benchmark indexes strictly isolated from user docs.

Index namespaces under `data/processed/`:
- Benchmark (read-only during serving):
  - `bm25_nfcorpus_only.pkl`
  - `dense_nfcorpus_minilm_l6_v2_sw/`
- User & Synthetic documents (incrementally updated on upload / rebuilt on delete):
  - `user_docs/bm25.pkl`
  - `user_docs/dense/` (with `index_version.json` crash-recovery state marker)

Interrupted-indexing recovery:
Before mutating `user_docs/`, `index_version.json` is written with `state="building"`.
On startup or first access, if `state != "ready"`, the index reconciles cleanly from
SQLite (the single source of truth).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging_utils import get_logger
from app.models.entities import Chunk, Document
from app.retrieval.bm25 import BM25Retriever, ChunkRecord
from app.retrieval.dense import DEFAULT_EMBEDDING_MODEL, DenseRecord, DenseRetriever
from app.retrieval.hybrid import HybridRetriever

logger = get_logger(__name__)

BENCHMARK_COLLECTION = "nfcorpus"


def _dense_deps_available() -> bool:
    return (
        importlib.util.find_spec("faiss") is not None
        and importlib.util.find_spec("sentence_transformers") is not None
    )


def _load_records_from_db(db: Session, only_nfcorpus: bool) -> list[ChunkRecord]:
    stmt = (
        select(Chunk, Document.title)
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == "indexed")
    )
    if only_nfcorpus:
        stmt = stmt.where(Chunk.collection_id == BENCHMARK_COLLECTION)
    else:
        stmt = stmt.where(Chunk.collection_id != BENCHMARK_COLLECTION)
    stmt = stmt.order_by(Chunk.document_id, Chunk.chunk_index)
    rows = db.execute(stmt).all()
    return [
        ChunkRecord(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            document_name=c.document_name,
            title=title or c.document_name,
            page_number=c.page_number,
            text=c.chunk_text,
            source_type=c.source_type,
            collection_id=c.collection_id,
            patient_scope=c.patient_scope,
        )
        for c, title in rows
    ]


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class UnifiedIndexManager:
    """Manages isolated benchmark vs user-document BM25 + FAISS indexes."""

    def __init__(self) -> None:
        self._nf_bm25: BM25Retriever | None = None
        self._nf_dense: DenseRetriever | None = None
        self._user_bm25: BM25Retriever | None = None
        self._user_dense: DenseRetriever | None = None
        self._shared_model = None
        self._bm25_tokenizer: str = "baseline_alnum_lowercase"

    @property
    def root(self) -> Path:
        return Path(get_settings().index_dir)

    @property
    def nf_bm25_path(self) -> Path:
        return self.root / "bm25_nfcorpus_only.pkl"

    @property
    def nf_dense_dir(self) -> Path:
        return self.root / "dense_nfcorpus_minilm_l6_v2_sw"

    @property
    def user_dir(self) -> Path:
        return self.root / "user_docs"

    @property
    def user_bm25_path(self) -> Path:
        return self.user_dir / "bm25.pkl"

    @property
    def user_dense_dir(self) -> Path:
        return self.user_dir / "dense"

    @property
    def user_version_path(self) -> Path:
        return self.user_dir / "index_version.json"

    def _read_version_meta(self) -> dict:
        if self.user_version_path.exists():
            try:
                return json.loads(self.user_version_path.read_text(encoding="utf-8"))
            except Exception:
                return {"version": 0, "state": "corrupt"}
        return {"version": 0, "state": "missing"}

    def _write_version_meta(
        self,
        version: int,
        state: str,
        doc_count: int = 0,
        vector_count: int = 0,
        note: str = "",
        dense_available: bool | None = None,
    ) -> None:
        self.user_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            self.user_version_path,
            {
                "version": version,
                "state": state,
                "doc_count": doc_count,
                "vector_count": vector_count,
                "dense_available": _dense_deps_available() if dense_available is None else dense_available,
                "model_name": DEFAULT_EMBEDDING_MODEL,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "note": note,
            },
        )

    def _attach_shared_encoder(self, retriever: DenseRetriever) -> None:
        """Avoid loading a duplicate copy of all-MiniLM-L6-v2 into RAM."""
        if self._shared_model is not None:
            retriever._model = self._shared_model
            retriever.max_seq_length = int(self._shared_model.max_seq_length)
            retriever.embedding_dim = int(self._shared_model.get_sentence_embedding_dimension())
        else:
            self._shared_model = retriever._ensure_model()

    def get_nfcorpus_bm25(self, db: Session, tokenizer_name: str | None = None) -> BM25Retriever:
        eff_tok = tokenizer_name or self._bm25_tokenizer
        if self._nf_bm25 is not None and self._nf_bm25.tokenizer_name == eff_tok:
            return self._nf_bm25
        if eff_tok == "baseline_alnum_lowercase" and self.nf_bm25_path.exists():
            self._nf_bm25 = BM25Retriever.load(self.nf_bm25_path)
            return self._nf_bm25
        recs = _load_records_from_db(db, only_nfcorpus=True)
        bm25 = BM25Retriever(k1=1.5, b=0.75, variant="okapi", tokenizer_name=eff_tok)
        bm25.build(recs)
        if eff_tok == "baseline_alnum_lowercase":
            bm25.save(self.nf_bm25_path)
        self._nf_bm25 = bm25
        return bm25

    def get_nfcorpus_dense(self) -> DenseRetriever:
        if self._nf_dense is not None:
            return self._nf_dense
        if not (self.nf_dense_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"NFCorpus dense index not found at {self.nf_dense_dir}. Run Phase 3 script first."
            )
        inst = DenseRetriever(model_name=DEFAULT_EMBEDDING_MODEL, device="cpu")
        inst.load(self.nf_dense_dir)
        self._attach_shared_encoder(inst)
        self._nf_dense = inst
        return inst

    def recover_user_index_if_needed(self, db: Session) -> bool:
        meta = self._read_version_meta()
        if meta.get("state") == "ready":
            return False
        logger.warning("User index state='%s'; reconciling from SQLite source of truth.", meta.get("state"))
        self.rebuild_user_indexes(db, reason=f"recovery_from_{meta.get('state')}")
        return True

    def rebuild_user_indexes(self, db: Session, reason: str = "manual_rebuild") -> dict:
        prev = self._read_version_meta()
        next_ver = int(prev.get("version", 0)) + 1
        self._write_version_meta(next_ver, state="building", note=reason)

        recs = _load_records_from_db(db, only_nfcorpus=False)
        bm25 = BM25Retriever(k1=1.5, b=0.75, variant="okapi_positive_idf")
        bm25.build(recs)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        tmp_bm25 = self.user_bm25_path.with_suffix(".pkl.tmp")
        bm25.save(tmp_bm25)
        os.replace(tmp_bm25, self.user_bm25_path)
        self._user_bm25 = bm25

        dense = DenseRetriever(
            model_name=DEFAULT_EMBEDDING_MODEL,
            batch_size=16,
            overflow_strategy="sliding_window",
            window_stride=192,
            device="cpu",
        )
        dense_ok = self._shared_model is not None or _dense_deps_available()
        if recs and dense_ok:
            self._attach_shared_encoder(dense)
            tmp_dir = self.user_dir / "dense_tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            dense.build(recs, cache_dir=tmp_dir)
            if self.user_dense_dir.exists():
                shutil.rmtree(self.user_dense_dir)
            os.replace(tmp_dir, self.user_dense_dir)
        else:
            if recs and not dense_ok:
                logger.warning(
                    "Optional ML dependencies (faiss, sentence_transformers) unavailable; rebuilt user BM25 index only."
                )
            if self.user_dense_dir.exists():
                shutil.rmtree(self.user_dense_dir)
        self._user_dense = dense

        unique_docs = len({r.document_id for r in recs})
        self._write_version_meta(
            next_ver,
            state="ready",
            doc_count=unique_docs,
            vector_count=len(dense.records),
            note=reason,
            dense_available=dense_ok,
        )
        return self._read_version_meta()

    def add_document_incrementally(self, db: Session, doc_id: str) -> dict:
        """Incrementally append one newly indexed non-NFCorpus document without re-encoding existing docs."""
        t0 = time.perf_counter()
        self.recover_user_index_if_needed(db)
        prev = self._read_version_meta()
        next_ver = int(prev.get("version", 0)) + 1

        # Fetch new document's chunks
        doc = db.get(Document, doc_id)
        if doc is None or doc.status != "indexed" or doc.collection_id == BENCHMARK_COLLECTION:
            return prev

        new_chunks = db.execute(
            select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.chunk_index)
        ).scalars().all()
        if not new_chunks:
            return prev

        new_recs = [
            ChunkRecord(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_name=c.document_name,
                title=doc.title or c.document_name,
                page_number=c.page_number,
                text=c.chunk_text,
                source_type=c.source_type,
                collection_id=c.collection_id,
                patient_scope=c.patient_scope,
            )
            for c in new_chunks
        ]

        # If no user dense index exists yet, do clean initial build
        if not (self.user_dense_dir / "meta.json").exists():
            return self.rebuild_user_indexes(db, reason=f"initial_build_with_{doc_id}")

        self._write_version_meta(next_ver, state="building", note=f"incremental_add_{doc_id}")
        try:
            # 1. Load existing user dense index (avoid duplicate document IDs!)
            dense = self.get_user_dense(db)
            existing_doc_ids = {r.document_id for r in dense.records}
            if doc_id in existing_doc_ids:
                return self.rebuild_user_indexes(db, reason=f"replace_existing_{doc_id}")

            self._attach_shared_encoder(dense)
            extra_dense_recs, texts, _rep = dense._expand_windows(new_recs)
            model = dense._ensure_model()
            new_embs = model.encode(
                texts,
                batch_size=16,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32, copy=False)

            base_vid = len(dense.records)
            reindexed_extra = [
                DenseRecord(
                    vector_id=base_vid + i,
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    document_name=r.document_name,
                    title=r.title,
                    page_number=r.page_number,
                    text=r.text,
                    window_index=r.window_index,
                    source_type=r.source_type,
                    collection_id=r.collection_id,
                    patient_scope=r.patient_scope,
                )
                for i, r in enumerate(extra_dense_recs)
            ]
            dense._index.add(new_embs)
            dense._embeddings = np.vstack([dense._embeddings, new_embs])
            dense.records.extend(reindexed_extra)
            dense.indexing_time_ms = (time.perf_counter() - t0) * 1000.0
            dense.save(self.user_dense_dir)
            self._user_dense = dense

            # 2. Rebuild tiny user BM25 index synchronously from SQLite (fast <10ms)
            all_user_recs = _load_records_from_db(db, only_nfcorpus=False)
            bm25 = BM25Retriever(k1=1.5, b=0.75, variant="okapi_positive_idf")
            bm25.build(all_user_recs)
            tmp_bm25 = self.user_bm25_path.with_suffix(".pkl.tmp")
            bm25.save(tmp_bm25)
            os.replace(tmp_bm25, self.user_bm25_path)
            self._user_bm25 = bm25

            unique_docs = len({r.document_id for r in dense.records})
            self._write_version_meta(
                next_ver,
                state="ready",
                doc_count=unique_docs,
                vector_count=len(dense.records),
                note=f"incremental_add_{doc_id}",
            )
            return self._read_version_meta()
        except Exception as exc:
            logger.exception("Incremental index add failed for %s: %s", doc_id, exc)
            self._write_version_meta(next_ver, state="interrupted", note=str(exc))
            raise

    def get_user_bm25(self, db: Session) -> BM25Retriever:
        self.recover_user_index_if_needed(db)
        if self._user_bm25 is not None:
            return self._user_bm25
        if self.user_bm25_path.exists():
            self._user_bm25 = BM25Retriever.load(self.user_bm25_path)
            return self._user_bm25
        self.rebuild_user_indexes(db, reason="lazy_init")
        return self._user_bm25  # type: ignore[return-value]

    def get_user_dense(self, db: Session) -> DenseRetriever:
        if self._shared_model is None and not _dense_deps_available():
            raise RuntimeError(
                "Optional dense retrieval dependencies (faiss-cpu, sentence-transformers) are not installed. "
                "Install backend/requirements-ml.txt to enable dense or hybrid search."
            )
        meta = self._read_version_meta()
        if meta.get("state") not in ("ready", "building"):
            self.rebuild_user_indexes(db, reason=f"lazy_recovery_{meta.get('state')}")
        if self._user_dense is not None and self._user_dense.is_built:
            return self._user_dense
        if (self.user_dense_dir / "meta.json").exists():
            inst = DenseRetriever(model_name=DEFAULT_EMBEDDING_MODEL, device="cpu")
            inst.load(self.user_dense_dir)
            self._attach_shared_encoder(inst)
            self._user_dense = inst
            return inst
        self.rebuild_user_indexes(db, reason="lazy_dense_init")
        return self._user_dense  # type: ignore[return-value]

    def get_retrievers_for_collection(self, db: Session, collection_id: str | None) -> tuple[BM25Retriever, DenseRetriever, str]:
        """Return isolated (bm25, dense, namespace) strictly separating benchmark vs user docs."""
        if collection_id == BENCHMARK_COLLECTION:
            return self.get_nfcorpus_bm25(db), self.get_nfcorpus_dense(), "nfcorpus_benchmark"
        return self.get_user_bm25(db), self.get_user_dense(db), "user_docs"

    def get_hybrid_for_collection(
        self,
        db: Session,
        collection_id: str | None,
        rrf_k: int = 60,
        bm25_depth: int = 50,
        dense_depth: int = 50,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> tuple[HybridRetriever, str]:
        bm25, dense, ns = self.get_retrievers_for_collection(db, collection_id)
        return HybridRetriever(bm25, dense, rrf_k, bm25_depth, dense_depth, bm25_weight, dense_weight), ns

    def health_snapshot(self) -> dict:
        user_meta = self._read_version_meta()
        return {
            "benchmark_namespace": "nfcorpus",
            "benchmark_bm25_exists": self.nf_bm25_path.exists(),
            "benchmark_dense_exists": (self.nf_dense_dir / "meta.json").exists(),
            "benchmark_bm25_loaded": self._nf_bm25 is not None,
            "benchmark_dense_loaded": self._nf_dense is not None,
            "user_namespace": "user_docs",
            "user_index_state": user_meta.get("state"),
            "user_index_version": user_meta.get("version"),
            "user_doc_count": user_meta.get("doc_count", 0),
            "user_vector_count": user_meta.get("vector_count", 0),
            "user_index_updated_at": user_meta.get("updated_at"),
        }


unified_index_manager = UnifiedIndexManager()
