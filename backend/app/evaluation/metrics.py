"""Information retrieval evaluation metrics with graded relevance support.

All ranking metrics deduplicate `retrieved_doc_ids` preserving first-seen rank
so duplicate chunks from the same document cannot artificially inflate scores.

Gain formula for nDCG uses exponential gain matching BEIR / trec_eval / ranx:
    DCG@K = sum_{i=1..K} (2^{rel_i} - 1) / log2(i + 1)
    nDCG@K = DCG@K / IDCG@K
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def _dedupe_preserve_order(doc_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def relevant_doc_set(qrel: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, grade in qrel.items() if grade > 0}


def precision_at_k(retrieved_doc_ids: Sequence[str], qrel: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    rel = relevant_doc_set(qrel)
    if not rel:
        return 0.0
    hits = sum(1 for d in deduped if d in rel)
    return hits / float(k)


def recall_at_k(retrieved_doc_ids: Sequence[str], qrel: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    rel = relevant_doc_set(qrel)
    if not rel:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    hits = sum(1 for d in deduped if d in rel)
    return hits / float(len(rel))


def hit_rate_at_k(retrieved_doc_ids: Sequence[str], qrel: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    rel = relevant_doc_set(qrel)
    if not rel:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    return 1.0 if any(d in rel for d in deduped) else 0.0


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    qrel: Mapping[str, int],
    k: int | None = None,
) -> float:
    rel = relevant_doc_set(qrel)
    if not rel:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_doc_ids)
    if k is not None:
        deduped = deduped[:k]
    for idx, doc_id in enumerate(deduped, start=1):
        if doc_id in rel:
            return 1.0 / float(idx)
    return 0.0


def dcg_at_k(relevances: Sequence[int | float], k: int) -> float:
    if k <= 0:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (math.pow(2.0, float(rel)) - 1.0) / math.log2(idx + 1.0)
    return total


def ndcg_at_k(retrieved_doc_ids: Sequence[str], qrel: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    positive_grades = sorted((g for g in qrel.values() if g > 0), reverse=True)
    if not positive_grades:
        return 0.0
    idcg = dcg_at_k(positive_grades, k)
    if idcg == 0.0:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    gains = [max(0, qrel.get(d, 0)) for d in deduped]
    return dcg_at_k(gains, k) / idcg


def evaluate_query(
    retrieved_doc_ids: Sequence[str],
    qrel: Mapping[str, int],
) -> dict[str, float]:
    return {
        "precision@1": round(precision_at_k(retrieved_doc_ids, qrel, 1), 6),
        "precision@3": round(precision_at_k(retrieved_doc_ids, qrel, 3), 6),
        "precision@5": round(precision_at_k(retrieved_doc_ids, qrel, 5), 6),
        "precision@10": round(precision_at_k(retrieved_doc_ids, qrel, 10), 6),
        "recall@1": round(recall_at_k(retrieved_doc_ids, qrel, 1), 6),
        "recall@3": round(recall_at_k(retrieved_doc_ids, qrel, 3), 6),
        "recall@5": round(recall_at_k(retrieved_doc_ids, qrel, 5), 6),
        "recall@10": round(recall_at_k(retrieved_doc_ids, qrel, 10), 6),
        "hit_rate@1": round(hit_rate_at_k(retrieved_doc_ids, qrel, 1), 6),
        "hit_rate@3": round(hit_rate_at_k(retrieved_doc_ids, qrel, 3), 6),
        "hit_rate@5": round(hit_rate_at_k(retrieved_doc_ids, qrel, 5), 6),
        "hit_rate@10": round(hit_rate_at_k(retrieved_doc_ids, qrel, 10), 6),
        "mrr": round(reciprocal_rank(retrieved_doc_ids, qrel, k=None), 6),
        "mrr@10": round(reciprocal_rank(retrieved_doc_ids, qrel, k=10), 6),
        "ndcg@5": round(ndcg_at_k(retrieved_doc_ids, qrel, 5), 6),
        "ndcg@10": round(ndcg_at_k(retrieved_doc_ids, qrel, 10), 6),
    }


def classify_baseline_failure(
    retrieved_doc_ids: Sequence[str],
    qrel: Mapping[str, int],
) -> str | None:
    """Factually categorize retrieval outcome without guessing root causes."""
    rel = relevant_doc_set(qrel)
    if not rel:
        return None
    deduped = _dedupe_preserve_order(retrieved_doc_ids)[:10]
    first_rank: int | None = None
    for idx, did in enumerate(deduped, start=1):
        if did in rel:
            first_rank = idx
            break

    if first_rank is None:
        return "no_relevant_in_top_10"
    if first_rank > 5:
        return "ranked_too_low_6_to_10"
    return None


def aggregate_evaluation(
    per_query_metrics: Sequence[Mapping[str, float]],
    latencies_ms: Sequence[float],
    total_runtime_seconds: float,
) -> dict[str, float]:
    if not per_query_metrics:
        return {}
    keys = list(per_query_metrics[0].keys())
    summary: dict[str, float] = {}
    for k in keys:
        summary[k] = round(float(np.mean([m[k] for m in per_query_metrics])), 6)

    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        summary["mean_latency_ms"] = round(float(np.mean(arr)), 4)
        summary["p50_latency_ms"] = round(float(np.percentile(arr, 50)), 4)
        summary["p95_latency_ms"] = round(float(np.percentile(arr, 95)), 4)
    if total_runtime_seconds > 0:
        summary["queries_per_second"] = round(len(per_query_metrics) / total_runtime_seconds, 2)
    return summary
