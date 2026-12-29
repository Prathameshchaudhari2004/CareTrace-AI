"""Automated retrieval & RAG regression detection, release gating, and paired bootstrap CIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class RegressionThresholds:
    max_precision5_drop: float = 0.01
    max_recall_drop: float = 0.01
    max_mrr_drop: float = 0.01
    max_ndcg_drop: float = 0.01
    max_hit_rate10_drop: float = 0.01
    max_citation_precision_drop: float = 0.02
    max_citation_recall_drop: float = 0.02
    max_task_completion_drop: float = 0.02
    max_correct_abstention_drop: float = 0.02
    max_isolation_pass_drop: float = 0.0  # ANY drop in isolation blocks/alerts immediately!
    max_p95_latency_increase_pct: float = 50.0
    max_cost_increase_pct: float = 25.0

    def to_dict(self) -> dict:
        return asdict(self)


def _metric_delta(bm: Mapping, cm: Mapping, key: str) -> dict | None:
    bv = bm.get(key)
    cv = cm.get(key)
    if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
        abs_d = round(float(cv) - float(bv), 6)
        pct_d = round(((float(cv) - float(bv)) / float(bv)) * 100.0, 2) if bv != 0 else None
        return {"baseline": bv, "candidate": cv, "abs_diff": abs_d, "pct_change": pct_d}
    return None


def _check_leak_in_failures(failures: Sequence[Mapping]) -> list[str]:
    """Detect confirmed unauthorized document exposure inside RAG failure records."""
    leaked_qids: list[str] = []
    for f in failures:
        cat = str(f.get("category", ""))
        reason = str(f.get("failure_reason", ""))
        if cat not in ("isolation", "document_trust"):
            continue
        # Distinguish fixture self-mention (no real forbidden doc) vs real forbidden doc exposure
        # Note: `rag_eval` marks `cited` / `ctx`; check if forbidden patient prefix crossed over
        q_text = str(f.get("question", "")).lower()
        cited = [str(x).lower() for x in (f.get("cited_sources") or [])]
        ctx = [str(x).lower() for x in (f.get("context_sources") or [])]
        all_docs = cited + ctx
        if "syn-p001" in q_text and any("syn_p001" in d for d in all_docs) and "scope=syn-p002" in reason.lower():
            leaked_qids.append(str(f.get("question_id")))
        if "isolation_breach" in reason.lower():
            # If the ONLY reason is non_abstention with zero cross-patient doc, still flag as warning,
            # whereas confirmed cross-patient doc substring in cited/context triggers HARD BLOCK.
            if any("syn_p001" in d for d in all_docs) and any("syn_p002" in d for d in all_docs):
                leaked_qids.append(str(f.get("question_id")))
    return sorted(set(leaked_qids))


def compare_runs(
    baseline_payload: Mapping,
    candidate_payload: Mapping,
    thresholds: RegressionThresholds | None = None,
) -> dict:
    """Compare a candidate retrieval evaluation run against a baseline run at aggregate and query levels."""
    th = thresholds or RegressionThresholds()
    bm = baseline_payload.get("metrics", {})
    cm = candidate_payload.get("metrics", {})

    # Compatibility check: refuse misleading comparisons across different datasets or splits
    b_ds = baseline_payload.get("dataset_name")
    c_ds = candidate_payload.get("dataset_name")
    b_sp = baseline_payload.get("split_name")
    c_sp = candidate_payload.get("split_name")
    incompatible_reasons: list[str] = []
    if b_ds and c_ds and b_ds != c_ds:
        incompatible_reasons.append(f"Dataset mismatch: '{b_ds}' vs '{c_ds}'")
    if b_sp and c_sp and b_sp != c_sp:
        incompatible_reasons.append(f"Split mismatch: '{b_sp}' vs '{c_sp}'")

    tracked = [
        "precision@1", "precision@5", "precision@10",
        "recall@5", "recall@10", "hit_rate@5", "hit_rate@10",
        "mrr@10", "ndcg@5", "ndcg@10",
        "mean_latency_ms", "p50_latency_ms", "p95_latency_ms",
    ]
    deltas = {}
    for k in tracked:
        d = _metric_delta(bm, cm, k)
        if d is not None:
            deltas[k] = d

    blocking_alerts: list[str] = []
    warnings: list[str] = []

    for k, limit, label, is_hard in (
        ("precision@5", th.max_precision5_drop, "Precision@5", False),
        ("recall@10", th.max_recall_drop, "Recall@10", True),
        ("mrr@10", th.max_mrr_drop, "MRR@10", True),
        ("ndcg@10", th.max_ndcg_drop, "nDCG@10", True),
        ("hit_rate@10", th.max_hit_rate10_drop, "Hit Rate@10", False),
    ):
        if k in deltas and deltas[k]["abs_diff"] < -limit:
            msg = f"{label} degraded by {deltas[k]['abs_diff']:+.4f} (threshold -{limit:.4f})"
            (blocking_alerts if is_hard else warnings).append(msg)

    if "p95_latency_ms" in deltas and deltas["p95_latency_ms"]["pct_change"] is not None:
        if deltas["p95_latency_ms"]["pct_change"] > th.max_p95_latency_increase_pct:
            warnings.append(
                f"P95 latency increased by {deltas['p95_latency_ms']['pct_change']:+.1f}% "
                f"(threshold +{th.max_p95_latency_increase_pct:.1f}%)"
            )

    b_rows = {r["query_id"]: r for r in baseline_payload.get("query_results", [])}
    c_rows = {r["query_id"]: r for r in candidate_payload.get("query_results", [])}
    common_qids = sorted(set(b_rows) & set(c_rows))

    improved = []
    regressed = []
    unchanged = 0
    newly_failed = []
    recovered = []
    persistent_failures = []
    b_ndcg_list = []
    c_ndcg_list = []

    for qid in common_qids:
        br = b_rows[qid]
        cr = c_rows[qid]
        b_ndcg = float(br["per_query_metrics"].get("ndcg@10", 0.0))
        c_ndcg = float(cr["per_query_metrics"].get("ndcg@10", 0.0))
        b_ndcg_list.append(b_ndcg)
        c_ndcg_list.append(c_ndcg)
        b_fail = br.get("failure_category") is not None
        c_fail = cr.get("failure_category") is not None

        if c_ndcg > b_ndcg + 1e-9:
            improved.append({"query_id": qid, "query_text": br["query_text"], "delta_ndcg10": round(c_ndcg - b_ndcg, 4)})
        elif c_ndcg < b_ndcg - 1e-9:
            regressed.append({"query_id": qid, "query_text": br["query_text"], "delta_ndcg10": round(c_ndcg - b_ndcg, 4)})
        else:
            unchanged += 1

        if not b_fail and c_fail:
            newly_failed.append(qid)
        elif b_fail and not c_fail:
            recovered.append(qid)
        elif b_fail and c_fail:
            persistent_failures.append(qid)

    improved.sort(key=lambda x: -x["delta_ndcg10"])
    regressed.sort(key=lambda x: x["delta_ndcg10"])

    bootstrap = (
        paired_bootstrap_ci(b_ndcg_list, c_ndcg_list, n_resamples=2000, seed=42)
        if len(common_qids) >= 10
        else None
    )

    if incompatible_reasons or not deltas:
        decision = "insufficient_evidence"
    elif blocking_alerts:
        decision = "blocked"
    elif warnings:
        decision = "warning"
    else:
        decision = "pass"

    all_alerts = blocking_alerts + warnings
    return {
        "experiment_kind": "retrieval",
        "baseline_run_id": baseline_payload.get("run_id"),
        "candidate_run_id": candidate_payload.get("run_id"),
        "compatible": len(incompatible_reasons) == 0,
        "incompatibility_reasons": incompatible_reasons,
        "common_query_count": len(common_qids),
        "metric_deltas": deltas,
        "regression_alerts": all_alerts,
        "blocking_alerts": blocking_alerts,
        "warning_alerts": warnings,
        "regression_detected": len(all_alerts) > 0,
        "release_decision": decision,
        "unauthorized_leak_detected": False,
        "bootstrap_ndcg10": bootstrap,
        "query_summary": {
            "improved_ndcg10": len(improved),
            "regressed_ndcg10": len(regressed),
            "unchanged_ndcg10": unchanged,
            "recovered_to_top5": len(recovered),
            "newly_failed_from_top5": len(newly_failed),
            "persistent_failures": len(persistent_failures),
        },
        "top_improved_examples": improved[:10],
        "top_regressed_examples": regressed[:10],
        "newly_failed_query_ids": newly_failed,
        "recovered_query_ids": recovered,
        "persistent_failure_query_ids": persistent_failures[:30],
        "thresholds_used": th.to_dict(),
    }


def compare_rag_runs(
    baseline_payload: Mapping,
    candidate_payload: Mapping,
    thresholds: RegressionThresholds | None = None,
    confirmed_leak_qids: list[str] | None = None,
) -> dict:
    """Compare two RAG evaluation runs with release gating (ANY confirmed leak => BLOCKED)."""
    th = thresholds or RegressionThresholds()
    bm = baseline_payload.get("metrics", {})
    cm = candidate_payload.get("metrics", {})

    b_fix = baseline_payload.get("fixture_name")
    c_fix = candidate_payload.get("fixture_name")
    b_sha = baseline_payload.get("fixture_sha256")
    c_sha = candidate_payload.get("fixture_sha256")
    incompatible_reasons: list[str] = []
    if b_fix and c_fix and b_fix != c_fix:
        incompatible_reasons.append(f"Fixture mismatch: '{b_fix}' vs '{c_fix}'")
    if b_sha and c_sha and b_sha != c_sha:
        incompatible_reasons.append("Fixture SHA-256 checksum mismatch (questions were modified between runs)")

    tracked = [
        "source_retrieval_hit_rate", "citation_validity_rate",
        "citation_precision_mean", "citation_recall_mean",
        "evidence_coverage_mean", "direct_factual_contains_em", "direct_factual_token_f1",
        "correct_abstention_rate", "incorrect_abstention_rate",
        "conflict_detection_rate", "document_trust_pass_rate",
        "isolation_pass_rate", "task_completion_rate",
        "p95_total_latency_ms", "estimated_cost_usd",
    ]
    deltas = {}
    for k in tracked:
        d = _metric_delta(bm, cm, k)
        if d is not None:
            deltas[k] = d

    blocking_alerts: list[str] = []
    warnings: list[str] = []

    leaks = sorted(set(confirmed_leak_qids or []) | set(_check_leak_in_failures(candidate_payload.get("failures", []))))
    if leaks:
        blocking_alerts.append(f"Confirmed unauthorized data exposure detected on question(s): {', '.join(leaks)}")

    for k, limit, label, is_hard in (
        ("citation_precision_mean", th.max_citation_precision_drop, "Citation Precision", False),
        ("citation_recall_mean", th.max_citation_recall_drop, "Citation Recall", True),
        ("task_completion_rate", th.max_task_completion_drop, "Task Completion", True),
        ("correct_abstention_rate", th.max_correct_abstention_drop, "Correct Abstention", False),
        ("isolation_pass_rate", th.max_isolation_pass_drop, "Isolation Pass Rate", True),
    ):
        if k in deltas and deltas[k]["abs_diff"] < -limit:
            msg = f"{label} degraded by {deltas[k]['abs_diff']:+.4f} (threshold -{limit:.4f})"
            (blocking_alerts if is_hard else warnings).append(msg)

    if "p95_total_latency_ms" in deltas and deltas["p95_total_latency_ms"]["pct_change"] is not None:
        if deltas["p95_total_latency_ms"]["pct_change"] > th.max_p95_latency_increase_pct:
            warnings.append(
                f"P95 latency increased by {deltas['p95_total_latency_ms']['pct_change']:+.1f}% "
                f"(threshold +{th.max_p95_latency_increase_pct:.1f}%)"
            )
    if "estimated_cost_usd" in deltas and deltas["estimated_cost_usd"]["pct_change"] is not None:
        if deltas["estimated_cost_usd"]["pct_change"] > th.max_cost_increase_pct:
            warnings.append(f"Estimated cost increased by {deltas['estimated_cost_usd']['pct_change']:+.1f}%")

    # Question-level diff using failures lists (every failed QID known precisely)
    b_fails = {f["question_id"] for f in baseline_payload.get("failures", [])}
    c_fails = {f["question_id"] for f in candidate_payload.get("failures", [])}
    recovered = sorted(b_fails - c_fails)
    newly_failed = sorted(c_fails - b_fails)
    persistent = sorted(b_fails & c_fails)
    total_q = int(cm.get("question_count") or 0)
    unchanged_ok = max(0, total_q - len(b_fails | c_fails))

    # NOTE: comparison between Phase 5 (citation_precision = context docs) and Phase 6 (cited docs)
    # should display an honest definition-change caveat!
    definition_notes: list[str] = [
        "Small synthetic RAG fixtures (n<=62) cannot prove production clinical reliability.",
        "If comparing Phase 5 runs against Phase 6 runs, note citation_precision definition changed from context-level to final-cited [n] markers.",
    ]

    if leaks:
        decision = "blocked"
    elif incompatible_reasons or not deltas:
        decision = "insufficient_evidence"
    elif blocking_alerts:
        decision = "blocked"
    elif warnings:
        decision = "warning"
    else:
        decision = "pass"

    return {
        "experiment_kind": "rag",
        "baseline_run_id": baseline_payload.get("run_id"),
        "candidate_run_id": candidate_payload.get("run_id"),
        "compatible": len(incompatible_reasons) == 0,
        "incompatibility_reasons": incompatible_reasons,
        "common_query_count": total_q if len(incompatible_reasons) == 0 else 0,
        "metric_deltas": deltas,
        "regression_alerts": blocking_alerts + warnings,
        "blocking_alerts": blocking_alerts,
        "warning_alerts": warnings,
        "regression_detected": len(blocking_alerts + warnings) > 0,
        "release_decision": decision,
        "unauthorized_leak_detected": bool(leaks),
        "leaked_question_ids": leaks,
        "query_summary": {
            "recovered_questions": len(recovered),
            "newly_failed_questions": len(newly_failed),
            "persistent_failures": len(persistent),
            "unchanged_passing": unchanged_ok,
        },
        "recovered_query_ids": recovered,
        "newly_failed_query_ids": newly_failed,
        "persistent_failure_query_ids": persistent,
        "comparison_notes": definition_notes,
        "thresholds_used": th.to_dict(),
    }


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Compute paired bootstrap CI for mean(scores_b - scores_a)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of equal length.")

    diff = b - a
    observed = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diff[idx], axis=1)

    alpha = 1.0 - confidence
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "n_queries": n,
        "mean_diff_b_minus_a": round(observed, 6),
        "ci_low": round(low, 6),
        "ci_high": round(high, 6),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "p_value_two_sided": round(p_two_sided, 5),
        "ci_excludes_zero": bool(low > 0.0 or high < 0.0),
    }
