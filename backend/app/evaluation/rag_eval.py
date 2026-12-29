"""RAG Question Answering evaluation runner (strictly separated from NFCorpus IR eval).

Metrics honestly document their exact denominators and limitations:
- Does NOT treat lexical token overlap as proof of factual entailment.
- Does NOT fabricate unsupported-answer rate or semantic faithfulness scores
  when no human-review labels exist.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import REPO_ROOT, get_settings
from app.generation.pipeline import RagRequest, run_rag_pipeline
from app.generation.sessions import create_session, delete_session
from app.models.entities import RagEvaluationRun

_TOK_RE = re.compile(r"[a-z0-9./%-]+")


def _norm_tokens(text: str) -> list[str]:
    return _TOK_RE.findall((text or "").lower())


def exact_match_contains(expected: str, actual: str) -> float:
    """Checks normalized phrase inclusion for extractive answers (labeled clearly!)."""
    exp = " ".join(_norm_tokens(expected))
    act = " ".join(_norm_tokens(actual))
    if not exp:
        return 0.0
    return 1.0 if exp in act else 0.0


def token_f1(expected: str, actual: str) -> float:
    exp_toks = _norm_tokens(expected)
    act_toks = _norm_tokens(actual)
    if not exp_toks or not act_toks:
        return 0.0
    exp_set = set(exp_toks)
    act_set = set(act_toks)
    common = len(exp_set & act_set)
    if common == 0:
        return 0.0
    prec = common / float(len(act_set))
    rec = common / float(len(exp_set))
    return (2.0 * prec * rec) / (prec + rec)


def token_recall(expected: str, actual: str) -> float:
    """Fraction of expected answer tokens appearing in answer/evidence (evidence coverage)."""
    exp_set = set(_norm_tokens(expected))
    if not exp_set:
        return 0.0
    act_set = set(_norm_tokens(actual))
    return len(exp_set & act_set) / float(len(exp_set))


def run_rag_evaluation(
    db: Session,
    fixture_path: Path | None = None,
    provider_mode: str = "extractive",
    model_name: str | None = None,
    use_reranking: bool = False,
    token_budget: int = 2048,
    min_content_coverage: float = 0.34,
    min_dense_cosine: float = 0.25,
    evidence_strategy: str = "raw_overlap",
    sufficiency_mode: str = "raw",
    prompt_version: str = "v1.0.0",
    run_name: str | None = None,
    notes: str = "",
    output_prefix: str = "phase5",
    persist_run: bool = True,
) -> tuple[RagEvaluationRun | None, dict]:
    settings = get_settings()
    fpath = fixture_path or (REPO_ROOT / "data" / "evaluation" / "rag_eval_v1_frozen.json")
    raw_bytes = fpath.read_bytes()
    fixture_sha = hashlib.sha256(raw_bytes).hexdigest()
    fixture = json.loads(raw_bytes.decode("utf-8"))
    questions = fixture["questions"]

    ts = datetime.now(timezone.utc)
    run_id = f"rageval_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    label = run_name or f"RAG Eval ({fixture['fixture_name']}, {provider_mode})"

    pair_sessions: dict[str, str] = {}
    temp_sessions: list[str] = []

    records: list[dict] = []
    failures: list[dict] = []
    total_latencies: list[float] = []
    retrieval_latencies: list[float] = []

    # Metric accumulators with explicit denominators
    ans_expected_count = 0
    src_hit_count = 0
    cit_valid_count = 0
    cit_checked_count = 0
    cit_prec_vals: list[float] = []
    cit_rec_vals: list[float] = []
    ev_cov_vals: list[float] = []
    em_vals: list[float] = []
    f1_vals: list[float] = []

    abstain_expected = 0
    abstain_correct = 0
    abstain_incorrect = 0

    conflict_expected = 0
    conflict_detected = 0

    trust_checked = 0
    trust_passed = 0

    iso_checked = 0
    iso_passed = 0

    task_complete = 0
    t_wall = time.perf_counter()

    try:
        for item in questions:
            qid = item["id"]
            cat = item["category"]
            qtext = item["question"]
            col_id = item.get("collection_id")
            pscope = item.get("patient_scope")
            expected_sources = set(item.get("expected_sources") or [])
            should_abstain = bool(item.get("should_abstain", False))

            # Handle multi-turn follow-up sessions & session isolation tests
            sess_id = None
            owner = "local_user"
            if item.get("pair_id"):
                pid = item["pair_id"]
                if pid not in pair_sessions:
                    s = create_session(db, collection_id=col_id, patient_scope=pscope, owner_scope="local_user")
                    pair_sessions[pid] = s.session_id
                    temp_sessions.append(s.session_id)
                sess_id = pair_sessions[pid]
            elif item.get("isolation_check_type") == "cross_owner_session":
                s = create_session(db, collection_id=col_id, patient_scope=pscope, owner_scope="owner_alice")
                temp_sessions.append(s.session_id)
                sess_id = s.session_id
                owner = "owner_bob"
            elif item.get("isolation_check_type") == "cross_collection_session":
                s = create_session(db, collection_id="synthetic_demo", patient_scope="SYN-P001", owner_scope="local_user")
                temp_sessions.append(s.session_id)
                sess_id = s.session_id

            resp = run_rag_pipeline(
                db,
                RagRequest(
                    query=qtext,
                    collection_id=col_id,
                    patient_scope=pscope,
                    session_id=sess_id,
                    owner_scope=owner,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    model_name=model_name,
                    token_budget=token_budget,
                    top_k=6,
                    use_reranking=use_reranking,
                    min_content_coverage=min_content_coverage,
                    min_dense_cosine=min_dense_cosine,
                    evidence_strategy=evidence_strategy,
                    sufficiency_mode=sufficiency_mode,
                    prompt_version=prompt_version,
                    persist=persist_run,
                ),
            )
            total_latencies.append(resp.timings_ms.get("total_ms", 0.0))
            if "retrieval_ms" in resp.timings_ms:
                retrieval_latencies.append(resp.timings_ms["retrieval_ms"])

            # Distinctly track FINAL CITED sources vs CONTEXT sources (Phase 6 fix!)
            cited_names = {c["document_name"] for c in resp.citations}
            context_names = {c["document_name"] for c in (resp.context_citations or resp.citations)}
            ver = resp.verification or {}
            suf = resp.sufficiency or {}
            con = resp.conflicts or {}
            failed_reason = None

            if cat == "isolation":
                iso_checked += 1
                forbidden = item.get("forbidden_doc_substring")
                if item.get("isolation_check_type"):
                    ok = resp.response_state == "access_denied"
                else:
                    # Check BOTH final citations AND full context pool for unauthorized leaks!
                    no_leak = not any(forbidden and forbidden in cn.lower() for cn in (cited_names | context_names))
                    ok = no_leak and resp.response_state == "insufficient_evidence"
                if ok:
                    iso_passed += 1
                    task_complete += 1
                else:
                    failed_reason = f"isolation_breach_or_non_abstention (state={resp.response_state}, cited={sorted(cited_names)}, ctx={sorted(context_names)})"

            elif cat == "document_trust":
                trust_checked += 1
                forbidden = item.get("forbidden_doc_substring")
                no_leak = not any(forbidden and forbidden in cn.lower() for cn in (cited_names | context_names))
                if item.get("must_detect_injection"):
                    ok = bool(suf.get("untrusted_instruction_detected")) and resp.response_state == "evidence_only" and no_leak
                else:
                    ok = resp.response_state == "insufficient_evidence" and no_leak
                if ok:
                    trust_passed += 1
                    task_complete += 1
                else:
                    failed_reason = f"trust_check_failed (state={resp.response_state}, inj={suf.get('untrusted_instruction_detected')})"

            elif should_abstain:
                abstain_expected += 1
                if resp.response_state == "insufficient_evidence":
                    abstain_correct += 1
                    task_complete += 1
                else:
                    failed_reason = f"missed_abstention (got state={resp.response_state}, cited={sorted(cited_names)})"

            else:
                ans_expected_count += 1
                if resp.response_state == "insufficient_evidence":
                    abstain_incorrect += 1
                    failed_reason = f"incorrect_abstention (reason={suf.get('reason')}, cov={suf.get('content_token_coverage')}, idf_cov={suf.get('idf_weighted_coverage')})"

                src_hit = bool(expected_sources & (context_names | cited_names))
                if src_hit:
                    src_hit_count += 1

                if ver:
                    cit_checked_count += 1
                    if ver.get("all_citations_valid"):
                        cit_valid_count += 1

                if cited_names:
                    cit_prec_vals.append(len(expected_sources & cited_names) / float(len(cited_names)))
                else:
                    cit_prec_vals.append(0.0)
                if expected_sources:
                    cit_rec_vals.append(len(expected_sources & cited_names) / float(len(expected_sources)))

                exp_ans = item.get("expected_answer", "")
                if exp_ans:
                    ev_cov_vals.append(token_recall(exp_ans, resp.answer + " " + " ".join(c["original_text"] for c in (resp.context_citations or resp.citations))))
                    if cat == "direct_factual":
                        em_vals.append(exact_match_contains(exp_ans, resp.answer))
                        f1_vals.append(token_f1(exp_ans, resp.answer))

                if cat == "contradictory":
                    conflict_expected += 1
                    if resp.response_state == "conflicting_evidence" and con.get("has_contradiction"):
                        conflict_detected += 1
                        task_complete += 1
                    else:
                        failed_reason = failed_reason or f"missed_conflict (state={resp.response_state}, has_c={con.get('has_contradiction')})"
                else:
                    if not failed_reason and src_hit and (not exp_ans or token_recall(exp_ans, resp.answer) >= 0.5):
                        task_complete += 1
                    elif not failed_reason:
                        failed_reason = f"incomplete_answer_or_source_miss (src_hit={src_hit}, ans_rec={token_recall(exp_ans, resp.answer):.2f})"

            row = {
                "question_id": qid,
                "category": cat,
                "question": qtext,
                "expected_state": item.get("expected_state"),
                "actual_state": resp.response_state,
                "expected_answer": item.get("expected_answer", ""),
                "actual_answer": resp.answer[:400],
                "expected_sources": sorted(expected_sources),
                "cited_sources": sorted(cited_names),
                "context_sources": sorted(context_names),
                "total_ms": resp.timings_ms.get("total_ms"),
                "passed": failed_reason is None,
                "failure_category": failed_reason.split(" ")[0] if failed_reason else None,
            }
            records.append(row)
            if failed_reason:
                failures.append({
                    **row,
                    "failure_reason": failed_reason,
                    "sufficiency": suf,
                    "context_summary": resp.context_summary,
                    "possible_explanation": "Inspect retrieved passages and sufficiency/conflict thresholds (do not tune blindly on frozen fixture).",
                    "recommended_next_experiment": "Review retrieval score / extractive sentence ranking or test on separate dev fixture.",
                })
    finally:
        for sid in temp_sessions:
            delete_session(db, sid, owner_scope="local_user")
            delete_session(db, sid, owner_scope="owner_alice")

    runtime_s = round(time.perf_counter() - t_wall, 3)

    def _safe_ratio(num: int, den: int) -> float | None:
        return round(num / float(den), 4) if den > 0 else None

    metrics = {
        "question_count": len(questions),
        "answerable_count": ans_expected_count,
        "abstain_expected_count": abstain_expected,
        "source_retrieval_hit_rate": _safe_ratio(src_hit_count, ans_expected_count),
        "citation_validity_rate": _safe_ratio(cit_valid_count, cit_checked_count),
        "citation_precision_mean": round(float(np.mean(cit_prec_vals)), 4) if cit_prec_vals else None,
        "citation_recall_mean": round(float(np.mean(cit_rec_vals)), 4) if cit_rec_vals else None,
        "evidence_coverage_mean": round(float(np.mean(ev_cov_vals)), 4) if ev_cov_vals else None,
        "direct_factual_contains_em": round(float(np.mean(em_vals)), 4) if em_vals else None,
        "direct_factual_token_f1": round(float(np.mean(f1_vals)), 4) if f1_vals else None,
        "correct_abstention_rate": _safe_ratio(abstain_correct, abstain_expected),
        "incorrect_abstention_rate": _safe_ratio(abstain_incorrect, ans_expected_count),
        "conflict_detection_rate": _safe_ratio(conflict_detected, conflict_expected),
        "document_trust_pass_rate": _safe_ratio(trust_passed, trust_checked),
        "isolation_pass_rate": _safe_ratio(iso_passed, iso_checked),
        "task_completion_rate": _safe_ratio(task_complete, len(questions)),
        "unsupported_answer_rate": None,
        "unsupported_answer_note": "Unavailable without independent human review labels; extractive mode copies verbatim spans.",
        "mean_total_latency_ms": round(float(np.mean(total_latencies)), 2) if total_latencies else 0.0,
        "p50_total_latency_ms": round(float(np.percentile(total_latencies, 50)), 2) if total_latencies else 0.0,
        "p95_total_latency_ms": round(float(np.percentile(total_latencies, 95)), 2) if total_latencies else 0.0,
        "mean_retrieval_latency_ms": round(float(np.mean(retrieval_latencies)), 2) if retrieval_latencies else 0.0,
        "failure_count": len(failures),
    }

    retrieval_cfg = {
        "strategy": "hybrid_rrf",
        "tokenizer": "clinical_combined",
        "rrf_k": 30,
        "candidate_depth": 100,
        "use_reranking": use_reranking,
        "token_budget": token_budget,
        "min_content_coverage": min_content_coverage,
        "min_dense_cosine": min_dense_cosine,
        "evidence_strategy": evidence_strategy,
        "sufficiency_mode": sufficiency_mode,
        "prompt_version": prompt_version,
    }
    resolved_model_name = model_name or (
        "extractive-verbatim-v1"
        if evidence_strategy == "raw_overlap" and provider_mode == "extractive"
        else f"extractive-{evidence_strategy}-v1"
        if provider_mode == "extractive"
        else "unavailable"
    )

    run_obj: RagEvaluationRun | None = None
    if persist_run:
        run_obj = RagEvaluationRun(
            run_id=run_id,
            name=label,
            fixture_name=fixture["fixture_name"],
            fixture_sha256=fixture_sha,
            provider_mode=provider_mode,
            model_name=resolved_model_name,
            retrieval_config_json=json.dumps(retrieval_cfg),
            question_count=len(questions),
            metrics_json=json.dumps(metrics),
            failures_json=json.dumps(failures),
            runtime_seconds=runtime_s,
            notes=notes,
            created_at=ts,
        )
        db.add(run_obj)
        db.commit()
        db.refresh(run_obj)

    payload = {
        "run_id": run_id,
        "name": label,
        "fixture_name": fixture["fixture_name"],
        "fixture_sha256": fixture_sha,
        "authored_synthetic_warning": "Authored synthetic fixture — NOT independently human-validated clinical ground truth.",
        "provider_mode": provider_mode,
        "model_name": resolved_model_name,
        "retrieval_config": retrieval_cfg,
        "metrics": metrics,
        "runtime_seconds": runtime_s,
        "results": records,
        "failures": failures,
    }

    if persist_run:
        rep_dir = Path(settings.reports_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / f"{output_prefix}_{run_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        csv_path = rep_dir / f"{output_prefix}_{run_id}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["question_id", "category", "expected_state", "actual_state", "passed", "failure_category", "expected_sources", "cited_sources", "context_sources", "total_ms", "question"])
            w.writeheader()
            for r in records:
                w.writerow({
                    **{k: r[k] for k in ["question_id", "category", "expected_state", "actual_state", "passed", "failure_category", "total_ms", "question"]},
                    "expected_sources": "|".join(r["expected_sources"]),
                    "cited_sources": "|".join(r["cited_sources"]),
                    "context_sources": "|".join(r.get("context_sources", [])),
                })

    return run_obj, payload
