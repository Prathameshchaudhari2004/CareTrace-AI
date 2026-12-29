"""Dense vector retrieval service using Sentence Transformers and FAISS (CPU).

Key properties:
- Normalized float32 embeddings + FAISS IndexFlatIP (exact cosine similarity).
- Explicit inspection of embedding model max_seq_length; no silent truncation.
  Documents exceeding max_seq_length are split into overlapping token windows
  and indexed individually (document-level MaxSim pooling via deduplication).
- Disk persistence with index, embeddings cache, stable ID mapping, and model metadata.
- Strict pre-ranking collection_id / patient_scope isolation.
- Separate query-encoding vs FAISS search timing breakdown.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from app.core.logging_utils import get_logger
from app.retrieval.bm25 import ChunkRecord, RetrievalHit

if TYPE_CHECKING:
    import faiss
    import sentence_transformers

logger = get_logger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class DenseSearchExecution:
    hits: list[RetrievalHit]
    total_candidates_considered: int
    query_encoding_ms: float
    faiss_search_ms: float
    retrieval_latency_ms: float


@dataclass(frozen=True)
class TokenLengthReport:
    model_name: str
    max_seq_length: int
    total_documents: int
    exceeding_count: int
    exceeding_pct: float
    max_doc_tokens: int
    p95_doc_tokens: int
    mean_doc_tokens: float
    total_indexed_windows: int
    overflow_strategy: str


@dataclass(frozen=True)
class DenseRecord:
    vector_id: int
    chunk_id: str
    document_id: str
    document_name: str
    title: str
    page_number: int
    text: str
    window_index: int
    source_type: str
    collection_id: str
    patient_scope: str | None


def _corpus_fingerprint(records: list[ChunkRecord], model_name: str, overflow_strategy: str, window_stride: int) -> str:
    h = hashlib.sha256()
    h.update(f"{model_name}|{overflow_strategy}|{window_stride}|{len(records)}\n".encode("utf-8"))
    for r in records:
        h.update(f"{r.chunk_id}|{len(r.text)}|{hashlib.md5(r.text.encode('utf-8')).hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


class DenseRetriever:
    """CPU-friendly FAISS IndexFlatIP retriever backed by SentenceTransformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = 32,
        overflow_strategy: str = "sliding_window",
        window_stride: int = 192,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.overflow_strategy = overflow_strategy
        self.window_stride = window_stride
        self.device = device

        self._model: sentence_transformers.SentenceTransformer | None = None
        self._index: faiss.Index | None = None
        self._embeddings: np.ndarray | None = None
        self.records: list[DenseRecord] = []
        self.embedding_dim: int = 0
        self.max_seq_length: int = 0
        self.indexing_time_ms: float = 0.0
        self.token_report: TokenLengthReport | None = None
        self.fingerprint: str = ""
        self.model_versions: dict[str, str] = {}

    def _ensure_model(self) -> sentence_transformers.SentenceTransformer:
        if self._model is None:
            import faiss
            import sentence_transformers
            import torch

            logger.info("Loading embedding model %s on %s ...", self.model_name, self.device)
            self._model = sentence_transformers.SentenceTransformer(self.model_name, device=self.device)
            self.max_seq_length = int(self._model.max_seq_length)
            self.embedding_dim = int(self._model.get_sentence_embedding_dimension())
            self.model_versions = {
                "model_name": self.model_name,
                "max_seq_length": str(self.max_seq_length),
                "embedding_dim": str(self.embedding_dim),
                "torch": torch.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "faiss": faiss.__version__,
            }
        return self._model

    @property
    def is_built(self) -> bool:
        return self._index is not None and self._embeddings is not None and len(self.records) > 0

    def _doc_full_text(self, rec: ChunkRecord) -> str:
        if rec.title and rec.title not in rec.text[:200]:
            return f"{rec.title}\n\n{rec.text}"
        return rec.text

    def _expand_windows(self, records: list[ChunkRecord]) -> tuple[list[DenseRecord], list[str], TokenLengthReport]:
        model = self._ensure_model()
        tokenizer = model.tokenizer
        max_len = int(model.max_seq_length)
        # Reserve 2 special tokens ([CLS], [SEP])
        usable_len = max(32, max_len - 2)
        stride = min(usable_len - 16, max(32, self.window_stride))

        doc_token_counts: list[int] = []
        exceeding = 0
        dense_records: list[DenseRecord] = []
        texts_to_encode: list[str] = []

        for r in records:
            full_text = self._doc_full_text(r)
            token_ids = tokenizer.encode(full_text, add_special_tokens=False, truncation=False)
            n_tok = len(token_ids)
            doc_token_counts.append(n_tok)
            if n_tok > usable_len:
                exceeding += 1

            if self.overflow_strategy == "truncate" or n_tok <= usable_len:
                windows = [full_text] if n_tok <= usable_len else [
                    tokenizer.decode(token_ids[:usable_len], skip_special_tokens=True)
                ]
            elif self.overflow_strategy == "sliding_window":
                windows = []
                start = 0
                while start < n_tok:
                    end = min(n_tok, start + usable_len)
                    chunk_toks = token_ids[start:end]
                    decoded = tokenizer.decode(chunk_toks, skip_special_tokens=True).strip()
                    if decoded:
                        windows.append(decoded)
                    if end >= n_tok:
                        break
                    start += stride
            else:
                raise ValueError(f"Unsupported overflow_strategy: {self.overflow_strategy}")

            for w_idx, w_text in enumerate(windows):
                dense_records.append(
                    DenseRecord(
                        vector_id=len(dense_records),
                        chunk_id=r.chunk_id if len(windows) == 1 else f"{r.chunk_id}::w{w_idx}",
                        document_id=r.document_id,
                        document_name=r.document_name,
                        title=r.title,
                        page_number=r.page_number,
                        text=w_text,
                        window_index=w_idx,
                        source_type=r.source_type,
                        collection_id=r.collection_id,
                        patient_scope=r.patient_scope,
                    )
                )
                texts_to_encode.append(w_text)

        arr = np.asarray(doc_token_counts, dtype=np.int64) if doc_token_counts else np.asarray([0])
        report = TokenLengthReport(
            model_name=self.model_name,
            max_seq_length=max_len,
            total_documents=len(records),
            exceeding_count=exceeding,
            exceeding_pct=round((exceeding / max(1, len(records))) * 100.0, 2),
            max_doc_tokens=int(np.max(arr)),
            p95_doc_tokens=int(np.percentile(arr, 95)),
            mean_doc_tokens=round(float(np.mean(arr)), 2),
            total_indexed_windows=len(dense_records),
            overflow_strategy=self.overflow_strategy,
        )
        return dense_records, texts_to_encode, report

    def build(self, records: list[ChunkRecord], cache_dir: Path | None = None) -> float:
        start = time.perf_counter()
        model = self._ensure_model()
        if not records:
            self.records = []
            self._embeddings = None
            self._index = None
            self.indexing_time_ms = (time.perf_counter() - start) * 1000.0
            return self.indexing_time_ms

        fp = _corpus_fingerprint(records, self.model_name, self.overflow_strategy, self.window_stride)
        self.fingerprint = fp

        if cache_dir is not None and (cache_dir / "meta.json").exists():
            meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fp and (cache_dir / "embeddings.npy").exists():
                self.load(cache_dir)
                logger.info("Loaded cached dense embeddings & FAISS index from %s", cache_dir)
                return self.indexing_time_ms

        dense_records, texts_to_encode, report = self._expand_windows(records)
        self.records = dense_records
        self.token_report = report

        logger.info(
            "Encoding %d window(s) from %d doc(s) (exceeding %d tokens: %d / %.1f%%) batch_size=%d",
            len(texts_to_encode),
            len(records),
            report.max_seq_length,
            report.exceeding_count,
            report.exceeding_pct,
            self.batch_size,
        )
        emb = model.encode(
            texts_to_encode,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32, copy=False)

        import faiss

        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)

        self._embeddings = emb
        self._index = index
        self.embedding_dim = int(emb.shape[1])
        self.indexing_time_ms = (time.perf_counter() - start) * 1000.0

        if cache_dir is not None:
            self.save(cache_dir)
        return self.indexing_time_ms

    def warmup(self, sample_query: str = "warmup medical retrieval query") -> None:
        """Warm up encoder + FAISS path before benchmark timing."""
        if not self.is_built:
            return
        _ = self.search(sample_query, top_k=5)

    def search(
        self,
        query: str,
        top_k: int = 10,
        collection_id: str | None = None,
        patient_scope: str | None = None,
        deduplicate_by_document: bool = True,
        max_fetch_multiplier: int = 5,
    ) -> DenseSearchExecution:
        t0 = time.perf_counter()
        if not self.is_built or self._index is None or self._embeddings is None:
            return DenseSearchExecution([], 0, 0.0, 0.0, 0.0)
        q = (query or "").strip()
        if not q:
            return DenseSearchExecution([], 0, 0.0, 0.0, 0.0)

        model = self._ensure_model()
        t_enc_start = time.perf_counter()
        q_vec = model.encode(
            [q],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32, copy=False)
        enc_ms = (time.perf_counter() - t_enc_start) * 1000.0

        t_search_start = time.perf_counter()
        # Scope filtering strictly BEFORE ranking
        is_filtered = collection_id is not None or patient_scope is not None
        if is_filtered:
            allowed_indices = [
                i
                for i, rec in enumerate(self.records)
                if (collection_id is None or rec.collection_id == collection_id)
                and (patient_scope is None or rec.patient_scope == patient_scope)
            ]
            if not allowed_indices:
                search_ms = (time.perf_counter() - t_search_start) * 1000.0
                total_ms = (time.perf_counter() - t0) * 1000.0
                return DenseSearchExecution([], 0, round(enc_ms, 4), round(search_ms, 4), round(total_ms, 4))

            # Use FAISS IDSelectorBatch for exact scoped search if available, else subset matrix
            import faiss

            id_arr = np.asarray(allowed_indices, dtype=np.int64)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(id_arr))
            fetch_k = min(len(allowed_indices), max(top_k * max_fetch_multiplier, top_k + 64) if deduplicate_by_document else top_k)
            if top_k >= len(allowed_indices):
                fetch_k = len(allowed_indices)
            scores, indices = self._index.search(q_vec, fetch_k, params=params)
            considered = len(allowed_indices)
        else:
            considered = len(self.records)
            fetch_k = min(considered, max(top_k * max_fetch_multiplier, top_k + 64) if deduplicate_by_document else top_k)
            if top_k >= considered:
                fetch_k = considered
            scores, indices = self._index.search(q_vec, fetch_k)

        hits: list[RetrievalHit] = []
        seen_docs: set[str] = set()
        for score_val, idx_val in zip(scores[0], indices[0]):
            if idx_val < 0:
                continue
            rec = self.records[int(idx_val)]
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
                    score=round(float(score_val), 6),
                    score_type="cosine_similarity_raw",
                    source_type=rec.source_type,
                    collection_id=rec.collection_id,
                    patient_scope=rec.patient_scope,
                )
            )
            if len(hits) >= top_k:
                break

        search_ms = (time.perf_counter() - t_search_start) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        return DenseSearchExecution(
            hits=hits,
            total_candidates_considered=considered,
            query_encoding_ms=round(enc_ms, 4),
            faiss_search_ms=round(search_ms, 4),
            retrieval_latency_ms=round(total_ms, 4),
        )

    def save(self, target_dir: Path) -> None:
        if not self.is_built or self._index is None or self._embeddings is None:
            raise RuntimeError("Cannot save DenseRetriever before build().")
        import faiss

        target_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target_dir / "index.faiss"))
        np.save(str(target_dir / "embeddings.npy"), self._embeddings)
        records_payload = [asdict(r) for r in self.records]
        (target_dir / "records.json").write_text(json.dumps(records_payload), encoding="utf-8")
        meta = {
            "fingerprint": self.fingerprint,
            "model_name": self.model_name,
            "model_versions": self.model_versions,
            "batch_size": self.batch_size,
            "overflow_strategy": self.overflow_strategy,
            "window_stride": self.window_stride,
            "embedding_dim": self.embedding_dim,
            "max_seq_length": self.max_seq_length,
            "indexing_time_ms": round(self.indexing_time_ms, 2),
            "token_report": asdict(self.token_report) if self.token_report else None,
        }
        (target_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self, target_dir: Path) -> None:
        meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
        self.fingerprint = meta["fingerprint"]
        self.model_name = meta["model_name"]
        self.model_versions = meta.get("model_versions", {})
        self.batch_size = meta.get("batch_size", self.batch_size)
        self.overflow_strategy = meta.get("overflow_strategy", self.overflow_strategy)
        self.window_stride = meta.get("window_stride", self.window_stride)
        self.embedding_dim = meta["embedding_dim"]
        self.max_seq_length = meta["max_seq_length"]
        self.indexing_time_ms = meta.get("indexing_time_ms", 0.0)
        if meta.get("token_report"):
            self.token_report = TokenLengthReport(**meta["token_report"])

        import faiss

        self._index = faiss.read_index(str(target_dir / "index.faiss"))
        self._embeddings = np.load(str(target_dir / "embeddings.npy"))
        raw_records = json.loads((target_dir / "records.json").read_text(encoding="utf-8"))
        self.records = [DenseRecord(**r) for r in raw_records]

    @staticmethod
    def disk_usage_bytes(target_dir: Path) -> int:
        if not target_dir.exists():
            return 0
        return sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
