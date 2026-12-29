"""Phase 6 unified platform services:
- Persistent SQLite failure-review workflow (with immutable review history)
- Versioned dataset registry (checksums & split locks)
- Unified retrieval + RAG experiment catalog & compatibility-checked comparison
- Configurable regression gating & release decisions persisted to SQLite
- Real database-backed dashboard analytics (zero fake numbers)
- Safe CSV / JSON / Markdown report exports (omitting raw doc bodies by default)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import desc, func, or_, select
from sqlalchemy.orm import Session

from app.core.config import REPO_ROOT
from app.generation.providers import detect_providers
from app.models.entities import (
    Chunk,
    DatasetVersion,
    Document,
    EvaluationJob,
    EvaluationQueryResult,
    EvaluationRun,
    FailureRecord,
    FailureReviewHistory,
    RagEvaluationRun,
    RegressionReport,
)
from app.retrieval.index_manager import unified_index_manager
from app.retrieval.regression import RegressionThresholds, compare_rag_runs, compare_runs

ALLOWED_SEVERITIES = ("critical", "high", "medium", "low")
ALLOWED_REVIEW_STATUSES = (
    "open",
    "investigating",
    "resolved",
    "accepted_limitation",
    "fixture_issue",
)
ALLOWED_FAILURE_CATEGORIES = (
    "retrieval_failure",
    "ranking_failure",
    "evidence_extraction_failure",
    "citation_failure",
    "missing_information",
    "incorrect_abstention",
    "contradiction_handling",
    "document_trust_failure",
    "isolation_failure",
    "provider_failure",
    "latency_regression",
    "evaluation_issue",
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _config_hash(cfg: dict) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def map_rag_failure_classification(failure: dict) -> tuple[str, str]:
    """Deterministically classify a RAG failure into (category, severity)."""
    cat = str(failure.get("category", "")).lower()
    reason = str(failure.get("failure_reason", "")).lower()
    if cat == "isolation" or "isolation_breach" in reason:
        return "isolation_failure", "critical"
    if cat == "document_trust" or "trust_check" in reason:
        return "document_trust_failure", "critical"
    if "missed_conflict" in reason or cat == "contradictory":
        return "contradiction_handling", "high"
    if "incorrect_abstention" in reason:
        return "incorrect_abstention", "high"
    if "missed_abstention" in reason:
        return "missing_information", "high"
    if "src_hit=false" in reason:
        return "retrieval_failure", "high"
    if "citation" in reason:
        return "citation_failure", "high"
    if "incomplete_answer" in reason:
        return "evidence_extraction_failure", "medium"
    return "evaluation_issue", "medium"


def map_ir_failure_classification(raw_category: str) -> tuple[str, str]:
    c = (raw_category or "").lower()
    if "zero" in c or "no_result" in c:
        return "retrieval_failure", "high"
    if "no_relevant" in c:
        return "retrieval_failure", "medium"
    if "low_rank" in c or "rank" in c:
        return "ranking_failure", "low"
    return "retrieval_failure", "medium"


def sync_failures_from_db(db: Session, include_retrieval: bool = True) -> dict:
    """Idempotently populate `failure_records` from real persisted evaluation runs.

    NEVER creates fake human reviews (`human_reviewed` is strictly False on sync).
    """
    existing = set(
        db.execute(select(FailureRecord.experiment_id, FailureRecord.query_id)).all()
    )
    added_rag = 0
    added_ir = 0

    rag_runs = db.execute(select(RagEvaluationRun)).scalars().all()
    for r in rag_runs:
        fails = json.loads(r.failures_json or "[]")
        for fl in fails:
            qid = str(fl.get("question_id", ""))
            if not qid or (r.run_id, qid) in existing:
                continue
            auto_cat, sev = map_rag_failure_classification(fl)
            fid = f"fr_rag_{r.run_id[-10:]}_{qid}"
            db.add(
                FailureRecord(
                    failure_id=fid,
                    experiment_id=r.run_id,
                    experiment_kind="rag",
                    query_id=qid,
                    original_question=str(fl.get("question", "")),
                    expected_result=f"state={fl.get('expected_state')} answer={fl.get('expected_answer', '')}".strip(),
                    actual_result=f"state={fl.get('actual_state')} reason={fl.get('failure_reason', '')}".strip(),
                    retrieved_doc_ids_json=json.dumps(fl.get("cited_sources") or []),
                    expected_doc_ids_json=json.dumps(fl.get("expected_sources") or []),
                    supporting_evidence_json=json.dumps({
                        "context_sources": fl.get("context_sources") or [],
                        "sufficiency": fl.get("sufficiency") or {},
                        "context_summary": fl.get("context_summary") or {},
                        "actual_answer_excerpt": str(fl.get("actual_answer", ""))[:300],
                    }),
                    auto_category=auto_cat,
                    failure_category=auto_cat,
                    severity=sev,
                    review_status="open",
                    suspected_root_cause=str(fl.get("possible_explanation", "")),
                    proposed_experiment=str(fl.get("recommended_next_experiment", "")),
                    human_reviewed=False,
                    created_at=r.created_at or _utcnow(),
                    updated_at=r.created_at or _utcnow(),
                )
            )
            existing.add((r.run_id, qid))
            added_rag += 1

    if include_retrieval:
        ir_rows = db.execute(
            select(EvaluationQueryResult).where(EvaluationQueryResult.failure_category.is_not(None))
        ).scalars().all()
        for qr in ir_rows:
            if (qr.run_id, qr.query_id) in existing:
                continue
            auto_cat, sev = map_ir_failure_classification(qr.failure_category or "")
            fid = f"fr_ir_{qr.run_id[-10:]}_{qr.query_id}"
            exp_map = json.loads(qr.expected_doc_ids_json or "{}")
            ret_list = json.loads(qr.retrieved_doc_ids_json or "[]")
            db.add(
                FailureRecord(
                    failure_id=fid,
                    experiment_id=qr.run_id,
                    experiment_kind="retrieval",
                    query_id=qr.query_id,
                    original_question=qr.query_text,
                    expected_result=f"{len(exp_map)} relevant doc(s) (grades: {sorted(set(exp_map.values()))})",
                    actual_result=f"auto_flag={qr.failure_category} top5={ret_list[:5]}",
                    retrieved_doc_ids_json=json.dumps(ret_list[:10]),
                    expected_doc_ids_json=json.dumps(list(exp_map.keys())[:20]),
                    supporting_evidence_json=json.dumps({
                        "per_query_metrics": json.loads(qr.per_query_metrics_json or "{}"),
                        "latency_ms": qr.latency_ms,
                    }),
                    auto_category=auto_cat,
                    failure_category=auto_cat,
                    severity=sev,
                    review_status="open",
                    suspected_root_cause="",
                    proposed_experiment="",
                    human_reviewed=False,
                    created_at=qr.created_at or _utcnow(),
                    updated_at=qr.created_at or _utcnow(),
                )
            )
            existing.add((qr.run_id, qr.query_id))
            added_ir += 1

    if added_rag or added_ir:
        db.commit()
    return {"added_rag": added_rag, "added_retrieval": added_ir}


def seed_dataset_versions(db: Session) -> int:
    """Idempotently register checksummed benchmark & synthetic fixtures in `dataset_versions`."""
    eval_dir = REPO_ROOT / "data" / "evaluation"
    candidates: list[dict] = []

    nf_manifest = eval_dir / "dataset_manifest.json"
    if nf_manifest.exists():
        m = json.loads(nf_manifest.read_text(encoding="utf-8"))
        candidates.append({
            "dataset_id": "nfcorpus",
            "version": "1.0.0",
            "dataset_kind": "retrieval_benchmark",
            "sha256": str(m.get("archive_sha256") or m.get("sha256") or ""),
            "doc_count": int(m.get("corpus_count") or 3633),
            "query_count": int(m.get("dev_query_count") or 324),
            "split_info": {
                "train_queries": int(m.get("train_query_count") or 2590),
                "dev_queries": int(m.get("dev_query_count") or 324),
                "test_queries_locked": int(m.get("test_query_count") or 323),
                "held_out_touched": False,
            },
            "is_locked": True,
            "source_path": "data/raw/nfcorpus",
            "license_note": "Public BEIR NFCorpus (research/educational use; nutrition & medical literature abstracts).",
            "limitations_note": "Scientific abstracts are NOT equivalent to patient EHR clinical notes.",
        })

    for fname, dsid, ver, kind, locked, note in (
        ("rag_abstention_dev.json", "rag_abstention_dev", "1.0.0", "dev_calibration", False, "12q dev fixture used solely to calibrate abstention thresholds."),
        ("rag_eval_v1_frozen.json", "rag_eval_v1_frozen", "1.0.0", "rag_eval_fixture", True, "62q authored synthetic RAG fixture (frozen; failures inspected in Phase 5 -> treat future comparisons as regression analysis)."),
        ("rag_eval_v2_independent.json", "rag_eval_v2_independent", "2.0.0", "rag_eval_fixture", True, "24q clean unseen synthetic validation fixture using uncontaminated synthetic_demo_v2."),
    ):
        p = eval_dir / fname
        if p.exists():
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            obj = json.loads(raw.decode("utf-8"))
            candidates.append({
                "dataset_id": dsid,
                "version": ver,
                "dataset_kind": kind,
                "sha256": sha,
                "doc_count": 0,
                "query_count": len(obj.get("questions") or []),
                "split_info": obj.get("category_counts") or {},
                "is_locked": locked,
                "source_path": f"data/evaluation/{fname}",
                "license_note": "Authored synthetic fixture created locally for CareTrace AI (no real patient data).",
                "limitations_note": note,
            })

    # Synthetic corpora counts directly from DB
    for col_id, ver, note in (
        ("synthetic_demo", "1.0.0", "Original fictional healthcare docs (preserved; syn_p002_referral_letter.txt contains author meta-comment referencing SYN-P001)."),
        ("synthetic_demo_v2", "2.0.0", "Clean uncontaminated fictional cohort using syn_p002_referral_letter_v2.txt."),
        ("policy_demo", "1.0.0", "Fictional hospital & insurance policy fixtures including defensive prompt-injection text."),
        ("conflict_demo", "1.0.0", "Fictional lab addenda & policy v1/v2 contradiction fixtures."),
    ):
        dcnt = db.execute(
            select(func.count(Document.id)).where(Document.collection_id == col_id, Document.status == "indexed")
        ).scalar_one()
        if dcnt > 0:
            candidates.append({
                "dataset_id": col_id,
                "version": ver,
                "dataset_kind": "synthetic_corpus",
                "sha256": hashlib.sha256(f"{col_id}:{ver}:{dcnt}".encode("utf-8")).hexdigest(),
                "doc_count": dcnt,
                "query_count": 0,
                "split_info": {"collection_id": col_id},
                "is_locked": False,
                "source_path": "data/synthetic",
                "license_note": "Fictional synthetic demo documents (zero real PHI).",
                "limitations_note": note,
            })

    added = 0
    for c in candidates:
        exists = db.execute(
            select(DatasetVersion).where(
                DatasetVersion.dataset_id == c["dataset_id"],
                DatasetVersion.version == c["version"],
            )
        ).scalar_one_or_none()
        if exists is None:
            db.add(
                DatasetVersion(
                    dataset_id=c["dataset_id"],
                    version=c["version"],
                    dataset_kind=c["dataset_kind"],
                    sha256=c["sha256"],
                    doc_count=c["doc_count"],
                    query_count=c["query_count"],
                    split_info_json=json.dumps(c["split_info"]),
                    is_locked=c["is_locked"],
                    source_path=c["source_path"],
                    license_note=c["license_note"],
                    limitations_note=c["limitations_note"],
                )
            )
            added += 1
    if added:
        db.commit()
    return added


def _ir_run_to_dict(r: EvaluationRun, include_details: bool = False) -> dict:
    ret_cfg = json.loads(r.retrieval_config_json or "{}")
    chunk_cfg = json.loads(r.chunk_config_json or "{}")
    out = {
        "run_id": r.run_id,
        "experiment_kind": "retrieval",
        "name": r.name,
        "dataset_name": r.dataset_name,
        "dataset_version": "1.0.0" if "nfcorpus" in r.dataset_name else "unknown",
        "split_name": r.split_name,
        "strategy_name": r.strategy_name,
        "model_version": r.model_version,
        "chunking_strategy": r.chunking_strategy,
        "query_count": r.query_count,
        "corpus_doc_count": r.corpus_doc_count,
        "metrics": json.loads(r.metrics_json or "{}"),
        "config_hash": _config_hash({"ret": ret_cfg, "chunk": chunk_cfg, "model": r.model_version}),
        "indexing_time_ms": r.indexing_time_ms,
        "runtime_seconds": r.runtime_seconds,
        "status": r.status,
        "created_at": r.created_at.isoformat(),
    }
    if include_details:
        out.update({
            "retrieval_config": ret_cfg,
            "chunk_config": chunk_cfg,
            "hardware_info": json.loads(r.hardware_info_json or "{}"),
            "git_commit": r.git_commit,
            "notes": r.notes,
        })
    return out


def _rag_run_to_dict(r: RagEvaluationRun, include_details: bool = False) -> dict:
    ret_cfg = json.loads(r.retrieval_config_json or "{}")
    out = {
        "run_id": r.run_id,
        "experiment_kind": "rag",
        "name": r.name,
        "dataset_name": r.fixture_name,
        "dataset_version": "2.0.0" if "v2" in r.fixture_name else "1.0.0",
        "split_name": "frozen_fixture" if "frozen" in r.fixture_name else "independent_validation",
        "strategy_name": f"{r.provider_mode}/{ret_cfg.get('evidence_strategy', 'raw_overlap')}",
        "model_version": r.model_name,
        "chunking_strategy": ret_cfg.get("strategy", "hybrid_rrf"),
        "query_count": r.question_count,
        "corpus_doc_count": 0,
        "metrics": json.loads(r.metrics_json or "{}"),
        "config_hash": _config_hash({"ret": ret_cfg, "provider": r.provider_mode, "model": r.model_name}),
        "dataset_checksum": r.fixture_sha256,
        "indexing_time_ms": 0.0,
        "runtime_seconds": r.runtime_seconds,
        "status": "completed",
        "created_at": r.created_at.isoformat(),
    }
    if include_details:
        out.update({
            "retrieval_config": ret_cfg,
            "provider_mode": r.provider_mode,
            "failure_count": len(json.loads(r.failures_json or "[]")),
            "notes": r.notes,
        })
    return out


def list_all_experiments(
    db: Session,
    kind: str = "all",
    dataset_name: str | None = None,
) -> list[dict]:
    items: list[dict] = []
    if kind in ("all", "retrieval"):
        stmt = select(EvaluationRun)
        if dataset_name:
            stmt = stmt.where(EvaluationRun.dataset_name == dataset_name)
        for r in db.execute(stmt.order_by(desc(EvaluationRun.created_at))).scalars().all():
            items.append(_ir_run_to_dict(r))
    if kind in ("all", "rag"):
        stmt = select(RagEvaluationRun)
        if dataset_name:
            stmt = stmt.where(RagEvaluationRun.fixture_name == dataset_name)
        for r in db.execute(stmt.order_by(desc(RagEvaluationRun.created_at))).scalars().all():
            items.append(_rag_run_to_dict(r))
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return items


def get_experiment_by_id(db: Session, exp_id: str) -> dict | None:
    ir = db.get(EvaluationRun, exp_id)
    if ir is not None:
        return _ir_run_to_dict(ir, include_details=True)
    rag = db.get(RagEvaluationRun, exp_id)
    if rag is not None:
        return _rag_run_to_dict(rag, include_details=True)
    return None


def _load_experiment_payload(db: Session, run_id: str) -> tuple[str | None, dict | None]:
    ir = db.get(EvaluationRun, run_id)
    if ir is not None:
        qrows = db.execute(select(EvaluationQueryResult).where(EvaluationQueryResult.run_id == run_id)).scalars().all()
        return "retrieval", {
            "run_id": ir.run_id,
            "dataset_name": ir.dataset_name,
            "split_name": ir.split_name,
            "metrics": json.loads(ir.metrics_json or "{}"),
            "query_results": [
                {
                    "query_id": r.query_id,
                    "query_text": r.query_text,
                    "per_query_metrics": json.loads(r.per_query_metrics_json or "{}"),
                    "failure_category": r.failure_category,
                }
                for r in qrows
            ],
        }
    rag = db.get(RagEvaluationRun, run_id)
    if rag is not None:
        return "rag", {
            "run_id": rag.run_id,
            "fixture_name": rag.fixture_name,
            "fixture_sha256": rag.fixture_sha256,
            "metrics": json.loads(rag.metrics_json or "{}"),
            "failures": json.loads(rag.failures_json or "[]"),
        }
    return None, None


def compare_any_experiments(
    db: Session,
    baseline_run_id: str,
    candidate_run_id: str,
    thresholds: RegressionThresholds | None = None,
) -> dict:
    b_kind, b_pl = _load_experiment_payload(db, baseline_run_id)
    c_kind, c_pl = _load_experiment_payload(db, candidate_run_id)
    if b_pl is None:
        raise KeyError(f"Baseline run '{baseline_run_id}' not found.")
    if c_pl is None:
        raise KeyError(f"Candidate run '{candidate_run_id}' not found.")
    if b_kind != c_kind:
        return {
            "experiment_kind": "incompatible",
            "baseline_run_id": baseline_run_id,
            "candidate_run_id": candidate_run_id,
            "compatible": False,
            "incompatibility_reasons": [
                f"Cannot compare a '{b_kind}' benchmark run against a '{c_kind}' RAG evaluation run."
            ],
            "release_decision": "insufficient_evidence",
            "regression_detected": False,
            "regression_alerts": [],
            "metric_deltas": {},
        }
    if b_kind == "retrieval":
        return compare_runs(b_pl, c_pl, thresholds=thresholds)
    return compare_rag_runs(b_pl, c_pl, thresholds=thresholds)


def create_and_persist_regression_report(
    db: Session,
    baseline_run_id: str,
    candidate_run_id: str,
    thresholds: RegressionThresholds | None = None,
    name: str | None = None,
) -> dict:
    th = thresholds or RegressionThresholds()
    rep = compare_any_experiments(db, baseline_run_id, candidate_run_id, thresholds=th)
    report_id = f"reg_{_utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    rep["report_id"] = report_id

    b_kind, b_pl = _load_experiment_payload(db, baseline_run_id)
    ds_name = (b_pl or {}).get("dataset_name") or (b_pl or {}).get("fixture_name") or "unknown"
    rec = RegressionReport(
        report_id=report_id,
        name=name or f"Regression Check: {baseline_run_id} -> {candidate_run_id}",
        experiment_kind=str(b_kind or rep.get("experiment_kind", "unknown")),
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        dataset_name=str(ds_name),
        release_decision=str(rep.get("release_decision", "insufficient_evidence")),
        unauthorized_leak_detected=bool(rep.get("unauthorized_leak_detected", False)),
        thresholds_json=json.dumps(th.to_dict()),
        report_json=json.dumps(rep),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    rep["created_at"] = rec.created_at.isoformat()
    rep["name"] = rec.name
    return rep


def failure_to_dict(f: FailureRecord, include_history: bool = False) -> dict:
    out = {
        "failure_id": f.failure_id,
        "experiment_id": f.experiment_id,
        "experiment_kind": f.experiment_kind,
        "query_id": f.query_id,
        "original_question": f.original_question,
        "expected_result": f.expected_result,
        "actual_result": f.actual_result,
        "retrieved_doc_ids": json.loads(f.retrieved_doc_ids_json or "[]"),
        "expected_doc_ids": json.loads(f.expected_doc_ids_json or "[]"),
        "supporting_evidence": json.loads(f.supporting_evidence_json or "{}"),
        "auto_category": f.auto_category,
        "failure_category": f.failure_category,
        "severity": f.severity,
        "review_status": f.review_status,
        "reviewer_notes": f.reviewer_notes,
        "suspected_root_cause": f.suspected_root_cause,
        "proposed_experiment": f.proposed_experiment,
        "resolution": f.resolution,
        "human_reviewed": f.human_reviewed,
        "created_at": f.created_at.isoformat(),
        "updated_at": f.updated_at.isoformat(),
    }
    if include_history:
        out["history"] = [
            {
                "id": h.id,
                "reviewer": h.reviewer,
                "previous_status": h.previous_status,
                "new_status": h.new_status,
                "previous_severity": h.previous_severity,
                "new_severity": h.new_severity,
                "previous_category": h.previous_category,
                "new_category": h.new_category,
                "notes": h.notes,
                "suspected_root_cause": h.suspected_root_cause,
                "proposed_experiment": h.proposed_experiment,
                "resolution": h.resolution,
                "created_at": h.created_at.isoformat(),
            }
            for h in f.history
        ]
    return out


def compute_dashboard_summary(db: Session) -> dict:
    """Real database-backed summary preserving legacy Phase 2 keys + adding Phase 6 analytics."""
    indexed_docs = db.execute(select(func.count(Document.id)).where(Document.status == "indexed")).scalar_one()
    total_chunks = db.execute(select(func.count(Chunk.chunk_id))).scalar_one()
    ir_runs_cnt = db.execute(select(func.count(EvaluationRun.run_id))).scalar_one()
    rag_runs_cnt = db.execute(select(func.count(RagEvaluationRun.run_id))).scalar_one()
    syn_docs = db.execute(select(func.count(Document.id)).where(Document.source_type == "synthetic_demo")).scalar_one()
    nf_docs = db.execute(select(func.count(Document.id)).where(Document.source_type == "nfcorpus")).scalar_one()
    up_docs = db.execute(select(func.count(Document.id)).where(Document.source_type == "uploaded")).scalar_one()
    err_docs = db.execute(
        select(func.count(Document.id)).where(Document.status.in_(["failed", "ocr_unavailable"]))
    ).scalar_one()

    dataset_cnt = db.execute(select(func.count(DatasetVersion.id))).scalar_one()
    eval_queries_sum = (
        db.execute(select(func.coalesce(func.sum(EvaluationRun.query_count), 0))).scalar_one()
        + db.execute(select(func.coalesce(func.sum(RagEvaluationRun.question_count), 0))).scalar_one()
    )

    latest_ir = db.execute(select(EvaluationRun).order_by(desc(EvaluationRun.created_at)).limit(1)).scalar_one_or_none()
    latest_ir_metrics = json.loads(latest_ir.metrics_json or "{}") if latest_ir else {}
    latest_run_summary = _ir_run_to_dict(latest_ir) if latest_ir else None

    latest_rag = db.execute(select(RagEvaluationRun).order_by(desc(RagEvaluationRun.created_at)).limit(1)).scalar_one_or_none()
    latest_rag_metrics = json.loads(latest_rag.metrics_json or "{}") if latest_rag else {}

    open_failures = db.execute(
        select(func.count(FailureRecord.failure_id)).where(FailureRecord.review_status.in_(["open", "investigating"]))
    ).scalar_one()
    critical_failures = db.execute(
        select(func.count(FailureRecord.failure_id)).where(
            FailureRecord.severity == "critical",
            FailureRecord.review_status.in_(["open", "investigating"]),
        )
    ).scalar_one()
    resolved_failures = db.execute(
        select(func.count(FailureRecord.failure_id)).where(FailureRecord.review_status == "resolved")
    ).scalar_one()
    reg_cnt = db.execute(select(func.count(RegressionReport.report_id))).scalar_one()
    latest_reg = db.execute(select(RegressionReport).order_by(desc(RegressionReport.created_at)).limit(1)).scalar_one_or_none()

    return {
        # Legacy Phase 2-5 compatible fields
        "indexed_documents": indexed_docs,
        "total_chunks": total_chunks,
        "evaluation_runs": ir_runs_cnt,
        "latest_run": latest_run_summary,
        "latest_recall_at_5": latest_ir_metrics.get("recall@5"),
        "latest_mrr": latest_ir_metrics.get("mrr"),
        "latest_p95_latency_ms": latest_ir_metrics.get("p95_latency_ms"),
        "synthetic_documents": syn_docs,
        "nfcorpus_documents": nf_docs,
        "uploaded_documents": up_docs,
        "failed_or_ocr_unavailable_documents": err_docs,
        # Phase 6 additions
        "benchmark_datasets": dataset_cnt,
        "total_experiments": ir_runs_cnt + rag_runs_cnt,
        "rag_evaluation_runs": rag_runs_cnt,
        "total_evaluated_queries_across_runs": int(eval_queries_sum),
        "latest_retrieval_metrics": latest_ir_metrics,
        "latest_rag_run": _rag_run_to_dict(latest_rag) if latest_rag else None,
        "latest_rag_metrics": latest_rag_metrics,
        "open_failures": open_failures,
        "critical_failures": critical_failures,
        "resolved_failures": resolved_failures,
        "regression_reports_count": reg_cnt,
        "latest_release_decision": latest_reg.release_decision if latest_reg else None,
        "providers": [p.to_dict() for p in detect_providers()],
        "indexing_status": unified_index_manager.health_snapshot(),
        "data_distinction_note": "Strictly separates BEIR NFCorpus benchmark documents, authored synthetic demos, and user-uploaded documents.",
    }


def compute_dashboard_trends(db: Session) -> dict:
    ir_runs = db.execute(select(EvaluationRun).order_by(EvaluationRun.created_at)).scalars().all()
    rag_runs = db.execute(select(RagEvaluationRun).order_by(RagEvaluationRun.created_at)).scalars().all()
    regs = db.execute(select(RegressionReport).order_by(RegressionReport.created_at)).scalars().all()

    retrieval_series = []
    for r in ir_runs:
        m = json.loads(r.metrics_json or "{}")
        retrieval_series.append({
            "run_id": r.run_id,
            "label": r.strategy_name,
            "dataset_name": r.dataset_name,
            "created_at": r.created_at.isoformat(),
            "ndcg_at_10": m.get("ndcg@10"),
            "mrr_at_10": m.get("mrr@10"),
            "recall_at_10": m.get("recall@10"),
            "p95_latency_ms": m.get("p95_latency_ms"),
        })

    rag_series = []
    for r in rag_runs:
        m = json.loads(r.metrics_json or "{}")
        rag_series.append({
            "run_id": r.run_id,
            "label": r.name[:36],
            "fixture_name": r.fixture_name,
            "created_at": r.created_at.isoformat(),
            "task_completion_rate": m.get("task_completion_rate"),
            "citation_precision_mean": m.get("citation_precision_mean"),
            "correct_abstention_rate": m.get("correct_abstention_rate"),
            "isolation_pass_rate": m.get("isolation_pass_rate"),
            "p95_total_latency_ms": m.get("p95_total_latency_ms"),
        })

    regression_history = [
        {
            "report_id": rr.report_id,
            "name": rr.name,
            "experiment_kind": rr.experiment_kind,
            "release_decision": rr.release_decision,
            "unauthorized_leak_detected": rr.unauthorized_leak_detected,
            "created_at": rr.created_at.isoformat(),
        }
        for rr in regs
    ]
    return {
        "retrieval_trends": retrieval_series,
        "rag_trends": rag_series,
        "regression_history": regression_history,
    }


def compute_dashboard_activity(db: Session, limit: int = 20) -> list[dict]:
    events: list[dict] = []
    for r in db.execute(select(EvaluationRun).order_by(desc(EvaluationRun.created_at)).limit(limit)).scalars().all():
        events.append({"kind": "retrieval_eval", "id": r.run_id, "title": r.name, "status": r.status, "created_at": r.created_at.isoformat()})
    for r in db.execute(select(RagEvaluationRun).order_by(desc(RagEvaluationRun.created_at)).limit(limit)).scalars().all():
        events.append({"kind": "rag_eval", "id": r.run_id, "title": r.name, "status": "completed", "created_at": r.created_at.isoformat()})
    for rr in db.execute(select(RegressionReport).order_by(desc(RegressionReport.created_at)).limit(limit)).scalars().all():
        events.append({"kind": "regression_check", "id": rr.report_id, "title": rr.name, "status": rr.release_decision, "created_at": rr.created_at.isoformat()})
    for h in db.execute(select(FailureReviewHistory).order_by(desc(FailureReviewHistory.created_at)).limit(limit)).scalars().all():
        events.append({"kind": "failure_review", "id": h.failure_id, "title": f"Status {h.previous_status} -> {h.new_status} by {h.reviewer}", "status": h.new_status, "created_at": h.created_at.isoformat()})
    events.sort(key=lambda x: x["created_at"], reverse=True)
    return events[:limit]


def compute_failure_distribution(db: Session, experiment_kind: str | None = None) -> dict:
    stmt_cat = select(FailureRecord.failure_category, func.count(FailureRecord.failure_id)).group_by(FailureRecord.failure_category)
    stmt_sev = select(FailureRecord.severity, func.count(FailureRecord.failure_id)).group_by(FailureRecord.severity)
    stmt_st = select(FailureRecord.review_status, func.count(FailureRecord.failure_id)).group_by(FailureRecord.review_status)
    if experiment_kind:
        stmt_cat = stmt_cat.where(FailureRecord.experiment_kind == experiment_kind)
        stmt_sev = stmt_sev.where(FailureRecord.experiment_kind == experiment_kind)
        stmt_st = stmt_st.where(FailureRecord.experiment_kind == experiment_kind)

    return {
        "by_category": {k: v for k, v in db.execute(stmt_cat).all()},
        "by_severity": {k: v for k, v in db.execute(stmt_sev).all()},
        "by_status": {k: v for k, v in db.execute(stmt_st).all()},
        "total": sum(v for _, v in db.execute(stmt_st).all()),
        "human_reviewed_count": db.execute(
            select(func.count(FailureRecord.failure_id)).where(FailureRecord.human_reviewed.is_(True))
        ).scalar_one(),
    }


def export_report_content(
    db: Session,
    target_id: str,
    fmt: str = "json",
    include_evidence: bool = False,
) -> tuple[str, str, str]:
    """Generate (content_str, media_type, filename) from a real DB experiment or regression report.

    Omits raw document text/passages by default (`include_evidence=False`) for safe sharing.
    """
    fmt_low = fmt.lower()
    if fmt_low not in ("json", "csv", "markdown", "md"):
        raise ValueError("Format must be one of: json, csv, markdown")

    # Resolve target record
    data: dict | None = None
    reg = db.get(RegressionReport, target_id)
    rag = db.get(RagEvaluationRun, target_id) if reg is None else None
    ir = db.get(EvaluationRun, target_id) if (reg is None and rag is None) else None

    if reg is not None:
        rep_body = json.loads(reg.report_json or "{}")
        data = {
            "report_type": "regression_report",
            "report_id": reg.report_id,
            "name": reg.name,
            "dataset_name": reg.dataset_name,
            "release_decision": reg.release_decision,
            "unauthorized_leak_detected": reg.unauthorized_leak_detected,
            "baseline_run_id": reg.baseline_run_id,
            "candidate_run_id": reg.candidate_run_id,
            "thresholds": json.loads(reg.thresholds_json or "{}"),
            "details": rep_body,
            "created_at": reg.created_at.isoformat(),
            "limitations": "Automated regression gating supplements, and does not replace, clinical/human verification.",
            "raw_document_text_included": False,
        }
    elif rag is not None:
        fails = json.loads(rag.failures_json or "[]")
        safe_fails = []
        for f in fails:
            entry = {
                "question_id": f.get("question_id"),
                "category": f.get("category"),
                "expected_state": f.get("expected_state"),
                "actual_state": f.get("actual_state"),
                "failure_reason": f.get("failure_reason"),
                "expected_sources": f.get("expected_sources"),
                "cited_sources": f.get("cited_sources"),
            }
            if include_evidence:
                entry["actual_answer_excerpt"] = f.get("actual_answer")
                entry["question"] = f.get("question")
            safe_fails.append(entry)
        data = {
            "report_type": "rag_evaluation",
            "run_id": rag.run_id,
            "name": rag.name,
            "dataset_name": rag.fixture_name,
            "dataset_sha256": rag.fixture_sha256,
            "provider_mode": rag.provider_mode,
            "model_name": rag.model_name,
            "config": json.loads(rag.retrieval_config_json or "{}"),
            "metrics": json.loads(rag.metrics_json or "{}"),
            "failures": safe_fails,
            "runtime_seconds": rag.runtime_seconds,
            "created_at": rag.created_at.isoformat(),
            "limitations": "Authored synthetic fixture — NOT clinically validated; raw document bodies omitted by default.",
            "raw_document_text_included": include_evidence,
        }
    elif ir is not None:
        fails_q = db.execute(
            select(EvaluationQueryResult).where(
                EvaluationQueryResult.run_id == ir.run_id,
                EvaluationQueryResult.failure_category.is_not(None),
            ).limit(100)
        ).scalars().all()
        safe_fails = [
            {
                "query_id": fq.query_id,
                "failure_category": fq.failure_category,
                "latency_ms": fq.latency_ms,
                **({"query_text": fq.query_text} if include_evidence else {}),
            }
            for fq in fails_q
        ]
        data = {
            "report_type": "retrieval_evaluation",
            "run_id": ir.run_id,
            "name": ir.name,
            "dataset_name": ir.dataset_name,
            "split_name": ir.split_name,
            "strategy_name": ir.strategy_name,
            "model_version": ir.model_version,
            "config": json.loads(ir.retrieval_config_json or "{}"),
            "metrics": json.loads(ir.metrics_json or "{}"),
            "failure_samples_capped_100": safe_fails,
            "runtime_seconds": ir.runtime_seconds,
            "created_at": ir.created_at.isoformat(),
            "limitations": "Scientific abstracts (NFCorpus) differ from private clinical EHR records; raw document text omitted.",
            "raw_document_text_included": include_evidence,
        }
    else:
        raise KeyError(f"Report target '{target_id}' not found.")

    if fmt_low == "json":
        return json.dumps(data, indent=2), "application/json", f"{target_id}.json"

    if fmt_low == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["section", "key", "value"])
        for k, v in data.items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    writer.writerow([k, sk, json.dumps(sv) if isinstance(sv, (dict, list)) else sv])
            elif isinstance(v, list):
                writer.writerow([k, "count", len(v)])
            else:
                writer.writerow(["summary", k, v])
        return buf.getvalue(), "text/csv", f"{target_id}.csv"

    # Markdown
    md_lines = [
        f"# CareTrace AI Export — {data.get('name', target_id)}",
        "",
        f"- **Report Type:** `{data['report_type']}`",
        f"- **ID:** `{target_id}`",
        f"- **Dataset:** `{data.get('dataset_name')}`",
        f"- **Raw Document Text Included:** `{data['raw_document_text_included']}`",
        f"- **Limitations:** {data['limitations']}",
        "",
    ]
    if "metrics" in data:
        md_lines.extend(["## Metrics", "| Metric | Value |", "| --- | ---: |"])
        for k, v in data["metrics"].items():
            md_lines.append(f"| `{k}` | `{v}` |")
        md_lines.append("")
    if "release_decision" in data:
        md_lines.extend([
            f"## Release Decision: `{data['release_decision'].upper()}`",
            f"- Unauthorized Leak Detected: `{data['unauthorized_leak_detected']}`",
            "",
        ])
    if "failures" in data and data["failures"]:
        md_lines.extend([f"## Failures ({len(data['failures'])})", "| QID | Category | Expected | Actual | Reason |", "| --- | --- | --- | --- | --- |"])
        for fl in data["failures"]:
            md_lines.append(f"| `{fl['question_id']}` | `{fl['category']}` | `{fl['expected_state']}` | `{fl['actual_state']}` | `{fl['failure_reason']}` |")
    return "\n".join(md_lines), "text/markdown", f"{target_id}.md"
