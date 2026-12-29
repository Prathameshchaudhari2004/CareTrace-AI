"""Hybrid retrieval combining BM25 and Dense FAISS via Reciprocal Rank Fusion (RRF).

Standard RRF formula (1-based ranks):
    RRF(doc) = sum_{r in retrievers containing doc} (weight_r / (k + rank_r))

Never adds unnormalized BM25 scores and cosine similarity scores directly.
Ties break deterministically by `(-rrf_score, document_id)`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.retrieval.bm25 import BM25Retriever, RetrievalHit
from app.retrieval.dense import DenseRetriever


@dataclass(frozen=True)
class HybridHit:
    final_rank: int
    document_id: str
    chunk_id: str
    document_name: str
    title: str
    page_number: int
    passage: str
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float | None
    dense_score: float | None
    source_type: str
    collection_id: str
    patient_scope: str | None


@dataclass(frozen=True)
class HybridSearchExecution:
    hits: list[HybridHit]
    candidate_pool: list[HybridHit]
    bm25_latency_ms: float
    query_encoding_ms: float
    faiss_search_ms: float
    fusion_latency_ms: float
    retrieval_latency_ms: float
    rrf_k: int
    bm25_depth: int
    dense_depth: int
    bm25_weight: float
    dense_weight: float


def reciprocal_rank_fusion(
    bm25_hits: list[RetrievalHit],
    dense_hits: list[RetrievalHit],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    top_k: int = 10,
) -> list[HybridHit]:
    """Fuse deduplicated document-level rankings deterministically via weighted RRF.

    Missing documents in one retriever simply receive 0 contribution from that
    retriever (no fabricated rank penalty).
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0.")
    if bm25_weight < 0 or dense_weight < 0:
        raise ValueError("Fusion weights must be >= 0.")
    if bm25_weight == 0 and dense_weight == 0:
        raise ValueError("At least one fusion weight must be > 0.")

    # Deduplicate each input list defensively preserving first-seen rank (1-based)
    def _dedupe(hits: list[RetrievalHit]) -> list[RetrievalHit]:
        seen: set[str] = set()
        out: list[RetrievalHit] = []
        for h in hits:
            if h.document_id not in seen:
                seen.add(h.document_id)
                out.append(h)
        return out

    b_list = _dedupe(bm25_hits)
    d_list = _dedupe(dense_hits)

    merged: dict[str, dict] = {}
    for rank_idx, h in enumerate(b_list, start=1):
        entry = merged.setdefault(
            h.document_id,
            {
                "hit": h,
                "rrf": 0.0,
                "bm25_rank": None,
                "dense_rank": None,
                "bm25_score": None,
                "dense_score": None,
            },
        )
        entry["bm25_rank"] = rank_idx
        entry["bm25_score"] = h.score
        if bm25_weight > 0:
            entry["rrf"] += bm25_weight / float(rrf_k + rank_idx)

    for rank_idx, h in enumerate(d_list, start=1):
        if h.document_id not in merged:
            merged[h.document_id] = {
                "hit": h,
                "rrf": 0.0,
                "bm25_rank": None,
                "dense_rank": None,
                "bm25_score": None,
                "dense_score": None,
            }
        else:
            # Prefer Dense sliding-window passage when it provides a matched snippet
            # over BM25's doc-start prefix if BM25 wasn't weighted higher
            if dense_weight >= bm25_weight:
                merged[h.document_id]["hit"] = h
        entry = merged[h.document_id]
        entry["dense_rank"] = rank_idx
        entry["dense_score"] = h.score
        if dense_weight > 0:
            entry["rrf"] += dense_weight / float(rrf_k + rank_idx)

    # Deterministic tie-breaking: (-rrf_score, document_id)
    ordered = sorted(merged.items(), key=lambda kv: (-round(kv[1]["rrf"], 12), kv[0]))

    results: list[HybridHit] = []
    for final_rank, (doc_id, info) in enumerate(ordered[:top_k], start=1):
        h: RetrievalHit = info["hit"]
        results.append(
            HybridHit(
                final_rank=final_rank,
                document_id=doc_id,
                chunk_id=h.chunk_id,
                document_name=h.document_name,
                title=h.title,
                page_number=h.page_number,
                passage=h.passage,
                rrf_score=round(float(info["rrf"]), 8),
                bm25_rank=info["bm25_rank"],
                dense_rank=info["dense_rank"],
                bm25_score=info["bm25_score"],
                dense_score=info["dense_score"],
                source_type=h.source_type,
                collection_id=h.collection_id,
                patient_scope=h.patient_scope,
            )
        )
    return results


class HybridRetriever:
    """Combines an isolated BM25Retriever and DenseRetriever via RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        rrf_k: int = 60,
        bm25_depth: int = 50,
        dense_depth: int = 50,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.rrf_k = rrf_k
        self.bm25_depth = bm25_depth
        self.dense_depth = dense_depth
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    @property
    def records(self):
        return self.dense.records

    @property
    def indexing_time_ms(self) -> float:
        return round(self.bm25.indexing_time_ms + self.dense.indexing_time_ms, 2)

    def warmup(self, sample_query: str = "warmup medical hybrid query") -> None:
        _ = self.search(sample_query, top_k=5)

    def search(
        self,
        query: str,
        top_k: int = 10,
        collection_id: str | None = None,
        patient_scope: str | None = None,
        candidate_pool_size: int | None = None,
        rrf_k: int | None = None,
        bm25_depth: int | None = None,
        dense_depth: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        deduplicate_by_document: bool = True,  # always doc-level for RRF
    ) -> HybridSearchExecution:
        t0 = time.perf_counter()
        eff_k = self.rrf_k if rrf_k is None else rrf_k
        eff_b_depth = self.bm25_depth if bm25_depth is None else bm25_depth
        eff_d_depth = self.dense_depth if dense_depth is None else dense_depth
        eff_bw = self.bm25_weight if bm25_weight is None else bm25_weight
        eff_dw = self.dense_weight if dense_weight is None else dense_weight
        pool_k = max(top_k, candidate_pool_size or top_k)

        b_exec = self.bm25.search(
            query=query,
            top_k=eff_b_depth,
            collection_id=collection_id,
            patient_scope=patient_scope,
            deduplicate_by_document=True,
        )
        d_exec = self.dense.search(
            query=query,
            top_k=eff_d_depth,
            collection_id=collection_id,
            patient_scope=patient_scope,
            deduplicate_by_document=True,
        )

        t_fuse = time.perf_counter()
        fused_pool = reciprocal_rank_fusion(
            bm25_hits=b_exec.hits,
            dense_hits=d_exec.hits,
            rrf_k=eff_k,
            bm25_weight=eff_bw,
            dense_weight=eff_dw,
            top_k=pool_k,
        )
        fusion_ms = (time.perf_counter() - t_fuse) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return HybridSearchExecution(
            hits=fused_pool[:top_k],
            candidate_pool=fused_pool,
            bm25_latency_ms=b_exec.retrieval_latency_ms,
            query_encoding_ms=d_exec.query_encoding_ms,
            faiss_search_ms=d_exec.faiss_search_ms,
            fusion_latency_ms=round(fusion_ms, 4),
            retrieval_latency_ms=round(total_ms, 4),
            rrf_k=eff_k,
            bm25_depth=eff_b_depth,
            dense_depth=eff_d_depth,
            bm25_weight=eff_bw,
            dense_weight=eff_dw,
        )
