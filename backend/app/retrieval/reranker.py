"""Cross-Encoder reranking service (`cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU).

Features:
- Explicitly respects `max_seq_length` (512 tokens for ms-marco-MiniLM-L-6-v2).
- Avoids silent truncation: evaluates all supplied passage windows for a candidate
  document (or splits oversized passages with overlap) and retains the max-scoring
  window text for accurate citation provenance.
- Optional offline score cache keyed by (model, sha256(query), sha256(passage)).
  Disabled explicitly during online production latency benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.logging_utils import get_logger
from app.retrieval.hybrid import HybridHit

logger = get_logger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RerankedHit:
    final_rank: int
    document_id: str
    chunk_id: str
    document_name: str
    title: str
    page_number: int
    passage: str
    rerank_score: float
    rrf_score: float
    pre_rerank_rank: int
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float | None
    dense_score: float | None
    source_type: str
    collection_id: str
    patient_scope: str | None
    windows_scored: int


@dataclass(frozen=True)
class RerankExecution:
    hits: list[RerankedHit]
    reranking_latency_ms: float
    pairs_scored: int
    cache_hits: int
    passage_selection_strategy: str


def _cache_key(model_name: str, query: str, passage: str) -> str:
    h = hashlib.sha256()
    h.update(f"{model_name}\n{query}\n{passage}".encode("utf-8"))
    return h.hexdigest()


class CrossEncoderReranker:
    """CPU Cross-Encoder with non-truncating window max-scoring and optional disk cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        batch_size: int = 16,
        device: str = "cpu",
        cache_path: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.cache_path = cache_path
        self._model = None
        self.max_seq_length: int = 512
        self._score_cache: dict[str, float] = {}
        self._cache_dirty = False
        if cache_path is not None and cache_path.exists():
            try:
                self._score_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Ignoring unreadable rerank cache %s: %s", cache_path, exc)

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading CrossEncoder %s on %s ...", self.model_name, self.device)
            self._model = CrossEncoder(self.model_name, device=self.device, max_length=512)
            self.max_seq_length = int(getattr(self._model, "max_length", 512) or 512)
        return self._model

    def warmup(self, sample_query: str = "warmup medical query") -> None:
        model = self._ensure_model()
        _ = model.predict([(sample_query, "warmup abstract about cardiovascular nutrition")], batch_size=1, show_progress_bar=False)

    def flush_cache(self) -> None:
        if self.cache_path is None or not self._cache_dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._score_cache), encoding="utf-8")
        self._cache_dirty = False

    def _split_if_oversized(self, query: str, text: str) -> list[str]:
        model = self._ensure_model()
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return [text]
        q_len = len(tokenizer.encode(query, add_special_tokens=False, truncation=False))
        # Reserve tokens for [CLS], [SEP], [SEP]
        budget = max(64, self.max_seq_length - q_len - 4)
        p_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if len(p_ids) <= budget:
            return [text]
        stride = max(32, int(budget * 0.75))
        windows: list[str] = []
        start = 0
        while start < len(p_ids):
            end = min(len(p_ids), start + budget)
            decoded = tokenizer.decode(p_ids[start:end], skip_special_tokens=True).strip()
            if decoded:
                windows.append(decoded)
            if end >= len(p_ids):
                break
            start += stride
        return windows or [text]

    def rerank(
        self,
        query: str,
        candidates: list[HybridHit],
        top_k: int = 10,
        doc_windows_map: dict[str, list[str]] | None = None,
        use_cache: bool = False,
        passage_strategy: str = "all_windows_max_score",
    ) -> RerankExecution:
        t0 = time.perf_counter()
        if not candidates:
            return RerankExecution([], 0.0, 0, 0, passage_strategy)

        # Build (doc_idx, window_text) pairs avoiding silent truncation
        pair_meta: list[tuple[int, str]] = []
        for idx, cand in enumerate(candidates):
            if passage_strategy == "candidate_passage_only":
                raw_windows = [f"{cand.title}. {cand.passage}" if cand.title and cand.title not in cand.passage[:120] else cand.passage]
            elif passage_strategy == "all_windows_max_score" and doc_windows_map and cand.document_id in doc_windows_map:
                raw_windows = doc_windows_map[cand.document_id]
            else:
                raw_windows = [f"{cand.title}\n\n{cand.passage}" if cand.title and cand.title not in cand.passage[:120] else cand.passage]

            expanded: list[str] = []
            for w in raw_windows:
                expanded.extend(self._split_if_oversized(query, w))
            for ew in expanded:
                pair_meta.append((idx, ew))

        scores: list[float | None] = [None] * len(pair_meta)
        uncached_positions: list[int] = []
        uncached_pairs: list[tuple[str, str]] = []
        cache_hits = 0

        if use_cache:
            for pos, (_cidx, wtext) in enumerate(pair_meta):
                ck = _cache_key(self.model_name, query, wtext)
                if ck in self._score_cache:
                    scores[pos] = self._score_cache[ck]
                    cache_hits += 1
                else:
                    uncached_positions.append(pos)
                    uncached_pairs.append((query, wtext))
        else:
            uncached_positions = list(range(len(pair_meta)))
            uncached_pairs = [(query, wtext) for _cidx, wtext in pair_meta]

        if uncached_pairs:
            model = self._ensure_model()
            preds = model.predict(
                uncached_pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            for pos, val in zip(uncached_positions, preds):
                fval = float(val)
                scores[pos] = fval
                if use_cache:
                    _cidx, wtext = pair_meta[pos]
                    ck = _cache_key(self.model_name, query, wtext)
                    self._score_cache[ck] = fval
                    self._cache_dirty = True

        # Aggregate max score per candidate document, keeping the winning passage
        best_per_doc: dict[int, tuple[float, str, int]] = {}
        for pos, (cidx, wtext) in enumerate(pair_meta):
            sc = float(scores[pos] if scores[pos] is not None else -1e9)
            prev = best_per_doc.get(cidx)
            if prev is None:
                best_per_doc[cidx] = (sc, wtext, 1)
            else:
                best_sc, best_txt, cnt = prev
                if sc > best_sc:
                    best_per_doc[cidx] = (sc, wtext, cnt + 1)
                else:
                    best_per_doc[cidx] = (best_sc, best_txt, cnt + 1)

        ranked_indices = sorted(
            best_per_doc.keys(),
            key=lambda i: (-round(best_per_doc[i][0], 10), candidates[i].document_id),
        )

        hits: list[RerankedHit] = []
        for rank_i, cidx in enumerate(ranked_indices[:top_k], start=1):
            cand = candidates[cidx]
            best_sc, best_txt, win_cnt = best_per_doc[cidx]
            hits.append(
                RerankedHit(
                    final_rank=rank_i,
                    document_id=cand.document_id,
                    chunk_id=cand.chunk_id,
                    document_name=cand.document_name,
                    title=cand.title,
                    page_number=cand.page_number,
                    passage=best_txt[:600],
                    rerank_score=round(best_sc, 6),
                    rrf_score=cand.rrf_score,
                    pre_rerank_rank=cand.final_rank,
                    bm25_rank=cand.bm25_rank,
                    dense_rank=cand.dense_rank,
                    bm25_score=cand.bm25_score,
                    dense_score=cand.dense_score,
                    source_type=cand.source_type,
                    collection_id=cand.collection_id,
                    patient_scope=cand.patient_scope,
                    windows_scored=win_cnt,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RerankExecution(
            hits=hits,
            reranking_latency_ms=round(elapsed_ms, 4),
            pairs_scored=len(uncached_pairs),
            cache_hits=cache_hits,
            passage_selection_strategy=passage_strategy,
        )
