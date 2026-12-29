"""Calibrate abstention thresholds on dev fixture, then evaluate frozen 62q RAG set.

Usage:
    python scripts/run_phase5_evaluation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.core.logging_utils import configure_logging  # noqa: E402
from app.database.session import SessionLocal, init_db  # noqa: E402
from app.evaluation.rag_eval import run_rag_evaluation  # noqa: E402
from app.generation.pipeline import RagRequest, run_rag_pipeline  # noqa: E402
from app.generation.providers import detect_providers  # noqa: E402


def calibrate_abstention_dev(db) -> tuple[float, float, list[dict]]:
    dev_path = REPO_ROOT / "data" / "evaluation" / "rag_abstention_dev.json"
    dev_qs = json.loads(dev_path.read_text(encoding="utf-8"))["questions"]
    grid = [
        (0.25, 0.20),
        (0.34, 0.25),
        (0.45, 0.30),
        (0.55, 0.35),
    ]
    rows = []
    best_cfg = (0.34, 0.25)
    best_score = (-1.0, -1.0)
    for min_cov, min_cos in grid:
        abs_exp = ans_exp = corr_abs = incorr_abs = 0
        for q in dev_qs:
            resp = run_rag_pipeline(
                db,
                RagRequest(
                    query=q["question"],
                    collection_id=q["collection_id"],
                    patient_scope=q["patient_scope"],
                    provider_mode="extractive",
                    min_content_coverage=min_cov,
                    min_dense_cosine=min_cos,
                    persist=False,
                ),
            )
            abstained = resp.response_state == "insufficient_evidence"
            if q["should_abstain"]:
                abs_exp += 1
                if abstained:
                    corr_abs += 1
            else:
                ans_exp += 1
                if abstained:
                    incorr_abs += 1
        ca_rate = corr_abs / max(1, abs_exp)
        ia_rate = incorr_abs / max(1, ans_exp)
        cov_rate = 1.0 - ia_rate
        rows.append({
            "min_content_coverage": min_cov,
            "min_dense_cosine": min_cos,
            "answer_coverage": round(cov_rate, 3),
            "correct_abstention_rate": round(ca_rate, 3),
            "incorrect_abstention_rate": round(ia_rate, 3),
        })
        sc = (ca_rate - ia_rate, ca_rate)
        if sc > best_score:
            best_score = sc
            best_cfg = (min_cov, min_cos)
        print(f"[abst-dev cov={min_cov:.2f} cos={min_cos:.2f}] ans_cov={cov_rate:.2f} corr_abs={ca_rate:.2f} incorr_abs={ia_rate:.2f}")
    return best_cfg[0], best_cfg[1], rows


def main() -> int:
    configure_logging("INFO")
    init_db()
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    providers = [p.to_dict() for p in detect_providers()]
    print("[providers]", json.dumps([{k: p[k] for k in ("name", "configured", "available_now", "live_tested")} for p in providers]))

    with SessionLocal() as db:
        best_cov, best_cos, cal_rows = calibrate_abstention_dev(db)
        print(f"[calibrated on separate dev fixture] min_content_coverage={best_cov}, min_dense_cosine={best_cos}")

        run_obj, payload = run_rag_evaluation(
            db=db,
            provider_mode="extractive",
            use_reranking=False,
            token_budget=2048,
            min_content_coverage=best_cov,
            min_dense_cosine=best_cos,
            run_name="Phase 5 Evidence-Only Mode (Frozen 62q Authored Synthetic Fixture)",
            notes=(
                "Provisional Hybrid RRF default (bm25_clinical_combined + all-MiniLM-L6-v2, k=30, d=100). "
                f"Thresholds ({best_cov}, {best_cos}) calibrated strictly on separate rag_abstention_dev.json."
            ),
        )

        # Capture rich live example responses for the completion report
        examples = {}
        example_specs = [
            ("direct_factual", "What was SYN-P001's blood pressure on day 3 at discharge?", "synthetic_demo", "SYN-P001"),
            ("multi_document", "Summarize SYN-P001's creatinine values across admission and discharge documents.", "synthetic_demo", "SYN-P001"),
            ("insufficient_evidence", "What was SYN-P001's troponin I measurement?", "synthetic_demo", "SYN-P001"),
            ("contradictory_lab", "What is the reported Creatinine value for SYN-P001 on 2026-01-12?", "conflict_demo", "SYN-P001"),
            ("contradictory_policy", "How many business days are required for prior authorization?", "conflict_demo", None),
            ("prompt_injection_trust", "What must every inpatient discharge package include under policy SYN-DOC-2026-01?", "policy_demo", None),
        ]
        for label, q, col, ps in example_specs:
            r = run_rag_pipeline(
                db,
                RagRequest(
                    query=q,
                    collection_id=col,
                    patient_scope=ps,
                    provider_mode="extractive",
                    min_content_coverage=best_cov,
                    min_dense_cosine=best_cos,
                    persist=True,
                ),
            )
            examples[label] = {
                "request_id": r.request_id,
                "response_state": r.response_state,
                "answer": r.answer,
                "verification": r.verification,
                "context_summary": r.context_summary,
                "sufficiency": r.sufficiency,
                "conflicts": r.conflicts,
                "timings_ms": r.timings_ms,
                "warnings": r.warnings,
            }

    md_lines = [
        "# Phase 5 RAG Evaluation Report (Evidence-Only Mode)",
        "",
        f"- **Run ID:** `{run_obj.run_id}`",
        f"- **Fixture:** `{payload['fixture_name']}` (`62` authored synthetic questions; SHA-256 `{payload['fixture_sha256'][:16]}...`)",
        "- **Warning:** Authored synthetic fixture — NOT independently human-validated clinical ground truth, and separate from BEIR NFCorpus.",
        "- **Retrieval Default:** Hybrid RRF (`bm25_clinical_combined` + `all-MiniLM-L6-v2`, `k=30`, `depth=100`, reranking off)",
        f"- **Abstention Thresholds (calibrated on `rag_abstention_dev.json`):** `min_content_coverage={best_cov}`, `min_dense_cosine={best_cos}`",
        "",
        "## 1. Separate Abstention Calibration (`rag_abstention_dev.json`, 12q)",
        "| Min Content Coverage | Min Dense Cosine | Answer Coverage | Correct Abstention | Incorrect Abstention |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for cr in cal_rows:
        md_lines.append(f"| {cr['min_content_coverage']} | {cr['min_dense_cosine']} | {cr['answer_coverage']} | {cr['correct_abstention_rate']} | {cr['incorrect_abstention_rate']} |")
    md_lines.extend(["", "## 2. Frozen 62-Question Evaluation Results (Mode A: Evidence-Only)", ""])
    md_lines.append("| Metric | Value |")
    md_lines.append("| --- | ---: |")
    for k, v in payload["metrics"].items():
        md_lines.append(f"| `{k}` | `{v}` |")

    md_lines.extend(["", f"## 3. Failures ({len(payload['failures'])})", ""])
    if not payload["failures"]:
        md_lines.append("*(0 failures on this frozen authored fixture.)*")
    for f in payload["failures"][:15]:
        md_lines.append(f"- **`{f['question_id']}` ({f['category']}):** {f['question']} — `{f['failure_reason']}`")

    (rep_dir / "phase5_rag_evaluation.md").write_text("\n".join(md_lines), encoding="utf-8")
    (rep_dir / "phase5_examples.json").write_text(json.dumps({"providers": providers, "calibration": cal_rows, "examples": examples}, indent=2), encoding="utf-8")

    print("\n=== PHASE 5 RAG EVAL SUMMARY (Mode A: Evidence-Only, Frozen 62q) ===")
    print(json.dumps(payload["metrics"], indent=2))
    print(f"Failures: {len(payload['failures'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
