"""Unit tests for IR evaluation metrics with hand-verified examples."""

from __future__ import annotations

import math

import pytest

from app.evaluation.metrics import (
    classify_baseline_failure,
    dcg_at_k,
    evaluate_query,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_hand_verified_binary_metrics():
    qrel = {"d1": 1, "d3": 1, "d5": 1}
    retrieved = ["d2", "d1", "d4", "d3", "d6"]

    assert precision_at_k(retrieved, qrel, 1) == pytest.approx(0.0)
    assert precision_at_k(retrieved, qrel, 3) == pytest.approx(1 / 3)
    assert precision_at_k(retrieved, qrel, 5) == pytest.approx(2 / 5)
    assert recall_at_k(retrieved, qrel, 1) == pytest.approx(0.0)
    assert recall_at_k(retrieved, qrel, 5) == pytest.approx(2 / 3)
    assert hit_rate_at_k(retrieved, qrel, 1) == pytest.approx(0.0)
    assert hit_rate_at_k(retrieved, qrel, 3) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, qrel) == pytest.approx(0.5)


def test_hand_verified_graded_ndcg():
    qrel = {"d1": 2, "d2": 1, "d3": 0}
    retrieved = ["d2", "d3", "d1"]

    # DCG@3 = (2^1 - 1)/log2(2) + 0 + (2^2 - 1)/log2(4) = 1.0 + 1.5 = 2.5
    # IDCG@3 = (2^2 - 1)/log2(2) + (2^1 - 1)/log2(3) = 3.0 + 1/log2(3)
    expected_dcg = 1.0 + 3.0 / math.log2(4)
    expected_idcg = 3.0 + 1.0 / math.log2(3)

    assert dcg_at_k([1, 0, 2], 3) == pytest.approx(expected_dcg)
    assert ndcg_at_k(retrieved, qrel, 3) == pytest.approx(expected_dcg / expected_idcg)


def test_duplicate_retrieved_docs_do_not_inflate_scores():
    qrel = {"d1": 2, "d2": 1}
    retrieved_dupes = ["d1", "d1", "d1", "d2"]
    assert precision_at_k(retrieved_dupes, qrel, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved_dupes, qrel, 3) == pytest.approx(1.0)
    assert ndcg_at_k(retrieved_dupes, qrel, 3) == pytest.approx(1.0)


def test_edge_cases_empty_and_zero_rel():
    assert precision_at_k([], {"d1": 1}, 5) == 0.0
    assert recall_at_k(["d1"], {}, 5) == 0.0
    assert ndcg_at_k(["d1"], {"d1": 0}, 5) == 0.0
    assert reciprocal_rank(["d1", "d2"], {"d9": 1}) == 0.0
    assert precision_at_k(["d1"], {"d1": 1}, 0) == 0.0


def test_classify_baseline_failure():
    qrel = {"d_target": 2}
    assert classify_baseline_failure(["d_target", "x"], qrel) is None
    assert classify_baseline_failure(["a", "b", "c", "d", "e", "d_target"], qrel) == "ranked_too_low_6_to_10"
    assert classify_baseline_failure(["a", "b", "c", "d", "e"], qrel) == "no_relevant_in_top_10"


def test_evaluate_query_matches_ranx_if_installed():
    ranx = pytest.importorskip("ranx")
    qrels_dict = {"q1": {"d1": 2, "d2": 1, "d5": 1}, "q2": {"d4": 2, "d6": 2}}
    run_dict = {
        "q1": {"d2": 9.0, "d3": 8.0, "d1": 7.0, "d4": 6.0, "d5": 5.0},
        "q2": {"d1": 9.0, "d6": 5.0, "d4": 4.0},
    }
    rx_qrels = ranx.Qrels(qrels_dict)
    rx_run = ranx.Run(run_dict)
    # Match exponential gain (2^rel - 1) / log2(i + 1), which BEIR/trec_eval use
    # and ranx exposes as `ndcg_burges@k` (ranx's default `ndcg@k` uses linear Jarvelin gain).
    rx_scores = ranx.evaluate(rx_qrels, rx_run, ["ndcg_burges@5", "mrr", "recall@5", "precision@5"])

    ours_q1 = evaluate_query(["d2", "d3", "d1", "d4", "d5"], qrels_dict["q1"])
    ours_q2 = evaluate_query(["d1", "d6", "d4"], qrels_dict["q2"])
    mapping = [
        ("ndcg@5", "ndcg_burges@5"),
        ("mrr", "mrr"),
        ("recall@5", "recall@5"),
        ("precision@5", "precision@5"),
    ]
    for our_key, rx_key in mapping:
        avg = (ours_q1[our_key] + ours_q2[our_key]) / 2.0
        assert avg == pytest.approx(rx_scores[rx_key], abs=1e-4)
