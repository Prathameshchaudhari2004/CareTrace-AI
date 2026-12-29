"""Phase 6 FastAPI platform routes:
Dashboard analytics, failure review workflow, versioned datasets,
unified experiments, background evaluation jobs, regression gating, and report exports.

Static routes are deliberately registered BEFORE parameterized routes.
"""

from __future__ import annotations

import json
import threading
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.orm import Session

from app.core.config import REPO_ROOT
from app.database.session import SessionLocal, get_db
from app.evaluation.rag_eval import run_rag_evaluation
from app.models.entities import (
    DatasetVersion,
    EvaluationJob,
    EvaluationRun,
    FailureRecord,
    FailureReviewHistory,
    RagEvaluationRun,
    RegressionReport,
)
from app.retrieval.regression import RegressionThresholds
from app.services.platform import (
    ALLOWED_FAILURE_CATEGORIES,
    ALLOWED_REVIEW_STATUSES,
    ALLOWED_SEVERITIES,
    compare_any_experiments,
    compute_dashboard_activity,
    compute_dashboard_summary,
    compute_dashboard_trends,
    compute_failure_distribution,
    create_and_persist_regression_report,
    export_report_content,
    failure_to_dict,
    get_experiment_by_id,
    list_all_experiments,
    seed_dataset_versions,
    sync_failures_from_db,
)

platform_router = APIRouter()


class FailureReviewUpdateIn(BaseModel):
    review_status: Literal["open", "investigating", "resolved", "accepted_limitation", "fixture_issue"]
    severity: Literal["critical", "high", "medium", "low"] | None = None
    failure_category: str | None = None
    reviewer: str = Field(default="local_reviewer", min_length=1, max_length=128)
    reviewer_notes: str = Field(default="", max_length=4000)
    suspected_root_cause: str | None = Field(default=None, max_length=2000)
    proposed_experiment: str | None = Field(default=None, max_length=2000)
    resolution: str | None = Field(default=None, max_length=2000)


class RegressionCheckIn(BaseModel):
    baseline_run_id: str = Field(..., min_length=1)
    candidate_run_id: str = Field(..., min_length=1)
    name: str | None = None
    max_precision5_drop: float = Field(default=0.01, ge=0.0, le=1.0)
    max_recall_drop: float = Field(default=0.01, ge=0.0, le=1.0)
    max_mrr_drop: float = Field(default=0.01, ge=0.0, le=1.0)
    max_ndcg_drop: float = Field(default=0.01, ge=0.0, le=1.0)
    max_hit_rate10_drop: float = Field(default=0.01, ge=0.0, le=1.0)
    max_citation_precision_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_citation_recall_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_task_completion_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_correct_abstention_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_isolation_pass_drop: float = Field(default=0.0, ge=0.0, le=1.0)
    max_p95_latency_increase_pct: float = Field(default=50.0, ge=0.0, le=1000.0)
    max_cost_increase_pct: float = Field(default=25.0, ge=0.0, le=1000.0)


class EvaluationJobRunIn(BaseModel):
    job_type: Literal["rag_eval"] = "rag_eval"
    fixture_name: Literal["rag_eval_v1_frozen", "rag_eval_v2_independent", "rag_abstention_dev"] = "rag_eval_v2_independent"
    provider_mode: Literal["extractive", "ollama", "gemini"] = "extractive"
    evidence_strategy: Literal["raw_overlap", "idf_weighted", "bm25_sentence", "semantic_sentence", "hybrid_sentence"] = "hybrid_sentence"
    sufficiency_mode: Literal["raw", "informative_idf"] = "informative_idf"
    prompt_version: str = "v1.0.0"
    min_content_coverage: float = Field(default=0.34, ge=0.0, le=1.0)
    min_dense_cosine: float = Field(default=0.25, ge=-1.0, le=1.0)
    run_name: str | None = None
    run_async: bool = True


# ---------------------------------------------------------------------------
# Dashboard Analytics
# ---------------------------------------------------------------------------

@platform_router.get("/dashboard/summary", tags=["Dashboard"])
def dashboard_summary(db: Session = Depends(get_db)) -> dict:
    return compute_dashboard_summary(db)


@platform_router.get("/dashboard/trends", tags=["Dashboard"])
def dashboard_trends(db: Session = Depends(get_db)) -> dict:
    return compute_dashboard_trends(db)


@platform_router.get("/dashboard/activity", tags=["Dashboard"])
def dashboard_activity(limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)) -> dict:
    return {"items": compute_dashboard_activity(db, limit=limit)}


@platform_router.get("/dashboard/failure-distribution", tags=["Dashboard"])
def dashboard_failure_distribution(
    experiment_kind: Literal["rag", "retrieval"] | None = Query(None),
    db: Session = Depends(get_db),
) -> dict:
    return compute_failure_distribution(db, experiment_kind=experiment_kind)


# ---------------------------------------------------------------------------
# Failure Review System
# ---------------------------------------------------------------------------

@platform_router.get("/failures", tags=["Failures"])
def list_failures(
    experiment_id: str | None = Query(None, alias="run_id"),
    experiment_kind: Literal["rag", "retrieval"] | None = Query(None),
    category: str | None = Query(None),
    severity: str | None = Query(None),
    review_status: str | None = Query(None),
    q: str | None = Query(None),
    sort_by: Literal["created_at", "severity", "updated_at", "query_id"] = Query("created_at"),
    sort_order: Literal["asc", "desc"] = Query("desc"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    sync_failures_from_db(db, include_retrieval=True)
    stmt = select(FailureRecord)
    cnt_stmt = select(func.count(FailureRecord.failure_id))
    filters = []
    if experiment_id:
        filters.append(FailureRecord.experiment_id == experiment_id)
    if experiment_kind:
        filters.append(FailureRecord.experiment_kind == experiment_kind)
    if category:
        filters.append(FailureRecord.failure_category == category)
    if severity:
        filters.append(FailureRecord.severity == severity)
    if review_status:
        filters.append(FailureRecord.review_status == review_status)
    if q:
        like = f"%{q}%"
        filters.append(or_(FailureRecord.original_question.ilike(like), FailureRecord.query_id.ilike(like), FailureRecord.actual_result.ilike(like)))
    if filters:
        stmt = stmt.where(*filters)
        cnt_stmt = cnt_stmt.where(*filters)

    col_map = {
        "created_at": FailureRecord.created_at,
        "updated_at": FailureRecord.updated_at,
        "severity": FailureRecord.severity,
        "query_id": FailureRecord.query_id,
    }
    order_fn = asc if sort_order == "asc" else desc
    total = db.execute(cnt_stmt).scalar_one()
    rows = db.execute(stmt.order_by(order_fn(col_map[sort_by])).limit(limit).offset(offset)).scalars().all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [failure_to_dict(r) for r in rows],
    }


@platform_router.get("/failures/{failure_id}/history", tags=["Failures"])
def get_failure_history(failure_id: str, db: Session = Depends(get_db)) -> dict:
    rec = db.get(FailureRecord, failure_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Failure '{failure_id}' not found.")
    return {"failure_id": failure_id, "history": failure_to_dict(rec, include_history=True)["history"]}


@platform_router.get("/failures/{failure_id}", tags=["Failures"])
def get_failure_detail(failure_id: str, db: Session = Depends(get_db)) -> dict:
    rec = db.get(FailureRecord, failure_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Failure '{failure_id}' not found.")
    return failure_to_dict(rec, include_history=True)


@platform_router.post("/failures/{failure_id}/review", tags=["Failures"])
def review_failure(failure_id: str, body: FailureReviewUpdateIn, db: Session = Depends(get_db)) -> dict:
    rec = db.get(FailureRecord, failure_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Failure '{failure_id}' not found.")
    if body.failure_category and body.failure_category not in ALLOWED_FAILURE_CATEGORIES:
        raise HTTPException(status_code=422, detail=f"Invalid failure_category. Allowed: {list(ALLOWED_FAILURE_CATEGORIES)}")

    prev_status, prev_sev, prev_cat = rec.review_status, rec.severity, rec.failure_category
    rec.review_status = body.review_status
    if body.severity:
        rec.severity = body.severity
    if body.failure_category:
        rec.failure_category = body.failure_category
    rec.reviewer_notes = body.reviewer_notes
    if body.suspected_root_cause is not None:
        rec.suspected_root_cause = body.suspected_root_cause
    if body.proposed_experiment is not None:
        rec.proposed_experiment = body.proposed_experiment
    if body.resolution is not None:
        rec.resolution = body.resolution
    rec.human_reviewed = True

    db.add(
        FailureReviewHistory(
            failure_id=rec.failure_id,
            reviewer=body.reviewer,
            previous_status=prev_status,
            new_status=rec.review_status,
            previous_severity=prev_sev,
            new_severity=rec.severity,
            previous_category=prev_cat,
            new_category=rec.failure_category,
            notes=body.reviewer_notes,
            suspected_root_cause=rec.suspected_root_cause,
            proposed_experiment=rec.proposed_experiment,
            resolution=rec.resolution,
        )
    )
    db.commit()
    db.refresh(rec)
    return failure_to_dict(rec, include_history=True)


# ---------------------------------------------------------------------------
# Unified Experiments & Comparison (static `/compare` BEFORE `/{exp_id}`!)
# ---------------------------------------------------------------------------

@platform_router.get("/experiments", tags=["Experiments"])
def list_experiments(
    kind: Literal["all", "retrieval", "rag"] = Query("all"),
    dataset_name: str | None = Query(None),
    db: Session = Depends(get_db),
) -> list[dict]:
    return list_all_experiments(db, kind=kind, dataset_name=dataset_name)


@platform_router.get("/experiments/compare", tags=["Experiments"])
def compare_experiments(
    baseline_run_id: str = Query(...),
    candidate_run_id: str = Query(...),
    max_recall_drop: float = Query(0.01, ge=0.0, le=1.0),
    max_mrr_drop: float = Query(0.01, ge=0.0, le=1.0),
    max_ndcg_drop: float = Query(0.01, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
) -> dict:
    try:
        return compare_any_experiments(
            db,
            baseline_run_id,
            candidate_run_id,
            thresholds=RegressionThresholds(
                max_recall_drop=max_recall_drop,
                max_mrr_drop=max_mrr_drop,
                max_ndcg_drop=max_ndcg_drop,
            ),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@platform_router.get("/experiments/{exp_id}", tags=["Experiments"])
def get_experiment_detail(exp_id: str, db: Session = Depends(get_db)) -> dict:
    item = get_experiment_by_id(db, exp_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    return item


# ---------------------------------------------------------------------------
# Background Evaluations & Progress
# ---------------------------------------------------------------------------

def _execute_rag_job_bg(job_id: str, req_cfg: dict) -> None:
    fpath = REPO_ROOT / "data" / "evaluation" / f"{req_cfg['fixture_name']}.json"
    with SessionLocal() as db:
        job = db.get(EvaluationJob, job_id)
        if job is None:
            return
        job.status = "running"
        job.progress_pct = 15.0
        job.current_step = f"Running {req_cfg['fixture_name']} ({req_cfg['evidence_strategy']})"
        db.commit()
        try:
            run_obj, _pl = run_rag_evaluation(
                db=db,
                fixture_path=fpath,
                provider_mode=req_cfg["provider_mode"],
                evidence_strategy=req_cfg["evidence_strategy"],
                sufficiency_mode=req_cfg["sufficiency_mode"],
                prompt_version=req_cfg["prompt_version"],
                min_content_coverage=req_cfg["min_content_coverage"],
                min_dense_cosine=req_cfg["min_dense_cosine"],
                run_name=req_cfg.get("run_name"),
                output_prefix="phase6_job",
                persist_run=True,
            )
            sync_failures_from_db(db, include_retrieval=False)
            job.status = "completed"
            job.progress_pct = 100.0
            job.current_step = "Completed"
            job.run_id = run_obj.run_id if run_obj else None
            db.commit()
        except Exception as exc:
            job.status = "failed"
            job.error_message = f"{type(exc).__name__}: {exc}"
            job.current_step = "Failed"
            db.commit()


@platform_router.post("/evaluations/run", status_code=status.HTTP_202_ACCEPTED, tags=["Evaluation"])
def start_evaluation_job(body: EvaluationJobRunIn, db: Session = Depends(get_db)) -> dict:
    fpath = REPO_ROOT / "data" / "evaluation" / f"{body.fixture_name}.json"
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Fixture '{body.fixture_name}' not found.")

    job_id = f"job_{uuid.uuid4().hex[:12]}"
    cfg = body.model_dump()
    job = EvaluationJob(
        job_id=job_id,
        job_type=body.job_type,
        status="queued",
        progress_pct=0.0,
        current_step="Queued",
        config_json=json.dumps(cfg),
    )
    db.add(job)
    db.commit()

    if body.run_async:
        t = threading.Thread(target=_execute_rag_job_bg, args=(job_id, cfg), daemon=True)
        t.start()
        return {"job_id": job_id, "status": "queued", "progress_url": f"/evaluations/{job_id}/progress"}

    _execute_rag_job_bg(job_id, cfg)
    db.refresh(job)
    return {"job_id": job_id, "status": job.status, "run_id": job.run_id, "progress_pct": job.progress_pct}


@platform_router.get("/evaluations/{target_id}/progress", tags=["Evaluation"])
def get_evaluation_progress(target_id: str, db: Session = Depends(get_db)) -> dict:
    job = db.get(EvaluationJob, target_id)
    if job is not None:
        return {
            "job_id": job.job_id,
            "status": job.status,
            "progress_pct": job.progress_pct,
            "current_step": job.current_step,
            "run_id": job.run_id,
            "error_message": job.error_message,
            "created_at": job.created_at.isoformat(),
            "updated_at": job.updated_at.isoformat(),
        }
    exp = get_experiment_by_id(db, target_id)
    if exp is not None:
        return {"run_id": target_id, "status": exp["status"], "progress_pct": 100.0, "current_step": "Completed"}
    raise HTTPException(status_code=404, detail=f"Job or evaluation run '{target_id}' not found.")


# ---------------------------------------------------------------------------
# Regression Monitoring & Release Gating
# ---------------------------------------------------------------------------

@platform_router.post("/regressions/check", status_code=status.HTTP_201_CREATED, tags=["Regressions"])
def check_regression(body: RegressionCheckIn, db: Session = Depends(get_db)) -> dict:
    th = RegressionThresholds(
        max_precision5_drop=body.max_precision5_drop,
        max_recall_drop=body.max_recall_drop,
        max_mrr_drop=body.max_mrr_drop,
        max_ndcg_drop=body.max_ndcg_drop,
        max_hit_rate10_drop=body.max_hit_rate10_drop,
        max_citation_precision_drop=body.max_citation_precision_drop,
        max_citation_recall_drop=body.max_citation_recall_drop,
        max_task_completion_drop=body.max_task_completion_drop,
        max_correct_abstention_drop=body.max_correct_abstention_drop,
        max_isolation_pass_drop=body.max_isolation_pass_drop,
        max_p95_latency_increase_pct=body.max_p95_latency_increase_pct,
        max_cost_increase_pct=body.max_cost_increase_pct,
    )
    try:
        return create_and_persist_regression_report(db, body.baseline_run_id, body.candidate_run_id, thresholds=th, name=body.name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@platform_router.get("/regressions", tags=["Regressions"])
def list_regressions(limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)) -> list[dict]:
    rows = db.execute(select(RegressionReport).order_by(desc(RegressionReport.created_at)).limit(limit)).scalars().all()
    return [
        {
            "report_id": r.report_id,
            "name": r.name,
            "experiment_kind": r.experiment_kind,
            "baseline_run_id": r.baseline_run_id,
            "candidate_run_id": r.candidate_run_id,
            "dataset_name": r.dataset_name,
            "release_decision": r.release_decision,
            "unauthorized_leak_detected": r.unauthorized_leak_detected,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@platform_router.get("/regressions/{report_id}", tags=["Regressions"])
def get_regression_detail(report_id: str, db: Session = Depends(get_db)) -> dict:
    r = db.get(RegressionReport, report_id)
    if r is None:
        raise HTTPException(status_code=404, detail=f"Regression report '{report_id}' not found.")
    return {
        "report_id": r.report_id,
        "name": r.name,
        "experiment_kind": r.experiment_kind,
        "baseline_run_id": r.baseline_run_id,
        "candidate_run_id": r.candidate_run_id,
        "dataset_name": r.dataset_name,
        "release_decision": r.release_decision,
        "unauthorized_leak_detected": r.unauthorized_leak_detected,
        "thresholds": json.loads(r.thresholds_json or "{}"),
        "report": json.loads(r.report_json or "{}"),
        "created_at": r.created_at.isoformat(),
    }


# ---------------------------------------------------------------------------
# Versioned Datasets
# ---------------------------------------------------------------------------

@platform_router.get("/datasets", tags=["Datasets"])
def list_datasets(db: Session = Depends(get_db)) -> list[dict]:
    seed_dataset_versions(db)
    rows = db.execute(select(DatasetVersion).order_by(DatasetVersion.dataset_id, DatasetVersion.version)).scalars().all()
    grouped: dict[str, dict] = {}
    for r in rows:
        entry = grouped.setdefault(r.dataset_id, {
            "dataset_id": r.dataset_id,
            "dataset_kind": r.dataset_kind,
            "latest_version": r.version,
            "version_count": 0,
            "is_locked": r.is_locked,
            "doc_count": r.doc_count,
            "query_count": r.query_count,
            "sha256": r.sha256,
            "limitations_note": r.limitations_note,
        })
        entry["version_count"] += 1
        entry["latest_version"] = r.version
        entry["sha256"] = r.sha256
    return list(grouped.values())


@platform_router.get("/datasets/{dataset_id}/versions", tags=["Datasets"])
def get_dataset_versions(dataset_id: str, db: Session = Depends(get_db)) -> list[dict]:
    seed_dataset_versions(db)
    rows = db.execute(
        select(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id).order_by(desc(DatasetVersion.version))
    ).scalars().all()
    if not rows:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return [
        {
            "dataset_id": r.dataset_id,
            "version": r.version,
            "dataset_kind": r.dataset_kind,
            "sha256": r.sha256,
            "doc_count": r.doc_count,
            "query_count": r.query_count,
            "split_info": json.loads(r.split_info_json or "{}"),
            "is_locked": r.is_locked,
            "source_path": r.source_path,
            "license_note": r.license_note,
            "limitations_note": r.limitations_note,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Report Exports (static `/reports/export` BEFORE `/reports/{report_id}`!)
# ---------------------------------------------------------------------------

@platform_router.get("/reports/export", tags=["Reports"])
def export_report(
    id: str = Query(..., description="Evaluation run ID or regression report ID"),
    format: Literal["json", "csv", "markdown", "md"] = Query("json"),
    include_evidence: bool = Query(False, description="Include raw question/answer excerpts (disabled by default for privacy)"),
    db: Session = Depends(get_db),
) -> Response:
    try:
        content, media_type, fname = export_report_content(db, target_id=id, fmt=format, include_evidence=include_evidence)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@platform_router.get("/reports/{report_id}", tags=["Reports"])
def get_report_json(report_id: str, include_evidence: bool = Query(False), db: Session = Depends(get_db)) -> dict:
    try:
        content, _media, _fname = export_report_content(db, target_id=report_id, fmt="json", include_evidence=include_evidence)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return json.loads(content)
