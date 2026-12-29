"""Controlled Phase 6 experiments:
1. Calibrate `sufficiency_mode` (`raw` vs `informative_idf`) strictly on `rag_abstention_dev.json` (12q).
2. One-variable-at-a-time regression ablations on `rag_eval_v1_frozen.json` (62q, preserved untouched):
   - 6.0: `raw_overlap` + `raw` sufficiency (isolates citation-precision-only-cited fix + override guard)
   - 6.1A-E: `raw_overlap`, `idf_weighted`, `bm25_sentence`, `semantic_sentence`, `hybrid_sentence`
   - 6.2: Best 6.1 evidence selector + `informative_idf` sufficiency (dev-calibrated threshold)
3. Unbiased single-pass validation on UNSEEN `rag_eval_v2_independent.json` (24q, clean `synthetic_demo_v2`).
   (Winner is locked from step 1+2 BEFORE touching v2!)

Never modifies Phase 2-5 database records or `rag_eval_v1_frozen.json`.
"""

from __future__ import annotations

import csv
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


def calibrate_dev(db, mode: str) -> tuple[float, float, list[dict]]:
    dev_qs = json.loads((REPO_ROOT / "data" / "evaluation" / "rag_abstention_dev.json").read_text(encoding="utf-8"))["questions"]
    grid = [(0.25, 0.20), (0.34, 0.25), (0.45, 0.30), (0.55, 0.35), (0.65, 0.30)]
    rows = []
    best_cfg = (0.34, 0.25)
    best_key = (-9.0, -9.0)
    for min_cov, min_cos in grid:
        abs_exp = ans_exp = ca = ia = 0
        for q in dev_qs:
            r = run_rag_pipeline(
                db,
                RagRequest(
                    query=q["question"],
                    collection_id=q["collection_id"],
                    patient_scope=q["patient_scope"],
                    provider_mode="extractive",
                    min_content_coverage=min_cov,
                    min_dense_cosine=min_cos,
                    sufficiency_mode=mode,
                    persist=False,
                ),
            )
            ab = r.response_state == "insufficient_evidence"
            if q["should_abstain"]:
                abs_exp += 1
                ca += int(ab)
            else:
                ans_exp += 1
                ia += int(ab)
        ca_r = ca / max(1, abs_exp)
        ia_r = ia / max(1, ans_exp)
        rows.append({
            "scoring_mode": mode,
            "min_content_coverage": min_cov,
            "min_dense_cosine": min_cos,
            "answer_coverage": round(1.0 - ia_r, 4),
            "correct_abstention_rate": round(ca_r, 4),
            "incorrect_abstention_rate": round(ia_r, 4),
        })
        key = (ca_r - ia_r, ca_r)
        if key > best_key:
            best_key = key
            best_cfg = (min_cov, min_cos)
        print(f"[dev:{mode} cov={min_cov:.2f} cos={min_cos:.2f}] ans_cov={1.0-ia_r:.2f} corr_abs={ca_r:.2f} incorr_abs={ia_r:.2f}")
    return best_cfg[0], best_cfg[1], rows


def main() -> int:
    configure_logging("WARNING")
    init_db()
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    v1_path = REPO_ROOT / "data" / "evaluation" / "rag_eval_v1_frozen.json"
    v2_path = REPO_ROOT / "data" / "evaluation" / "rag_eval_v2_independent.json"

    with SessionLocal() as db:
        print("=== 1. Abstention Threshold Calibration on Separate Dev Fixture (12q) ===")
        _raw_cov, _raw_cos, dev_raw = calibrate_dev(db, "raw")
        idf_cov, idf_cos, dev_idf = calibrate_dev(db, "informative_idf")
        print(f"[selected on dev] informative_idf: min_cov={idf_cov}, min_cos={idf_cos}")

        print("\n=== 2. Controlled Evidence-Selection Ablation A-E (v1 frozen REGRESSION ANALYSIS, raw sufficiency cov=0.45 cos=0.30) ===")
        strategies = ["raw_overlap", "idf_weighted", "bm25_sentence", "semantic_sentence", "hybrid_sentence"]
        ablation_rows: list[dict] = []
        best_ev_strat = "raw_overlap"
        best_ev_key = (-1.0, -1.0, -1.0)

        for strat in strategies:
            # Persist baseline 6.0 (`raw_overlap`) for exact Phase 5 vs Phase 6 citation fix comparison
            persist_this = strat == "raw_overlap"
            run_obj, pl = run_rag_evaluation(
                db=db,
                fixture_path=v1_path,
                provider_mode="extractive",
                min_content_coverage=0.45,
                min_dense_cosine=0.30,
                evidence_strategy=strat,
                sufficiency_mode="raw",
                run_name=f"Phase 6 Ablation 6.1 ({strat}, raw suff, citation fix)",
                notes="Controlled single-variable regression analysis on v1 frozen (failures previously inspected).",
                output_prefix="phase6",
                persist_run=persist_this,
            )
            m = pl["metrics"]
            row = {
                "strategy": strat,
                "run_id": run_obj.run_id if run_obj else None,
                "task_completion": m["task_completion_rate"],
                "citation_precision": m["citation_precision_mean"],
                "citation_recall": m["citation_recall_mean"],
                "direct_factual_contains_em": m["direct_factual_contains_em"],
                "direct_factual_token_f1": m["direct_factual_token_f1"],
                "evidence_coverage": m["evidence_coverage_mean"],
                "correct_abstention": m["correct_abstention_rate"],
                "incorrect_abstention": m["incorrect_abstention_rate"],
                "document_trust": m["document_trust_pass_rate"],
                "isolation": m["isolation_pass_rate"],
                "failure_count": m["failure_count"],
                "mean_latency_ms": m["mean_total_latency_ms"],
                "p95_latency_ms": m["p95_total_latency_ms"],
            }
            ablation_rows.append(row)
            print(f"[6.1 {strat:18s}] task={row['task_completion']:.4f} citP={row['citation_precision']:.4f} citR={row['citation_recall']:.4f} em={row['direct_factual_contains_em']:.4f} f1={row['direct_factual_token_f1']:.4f} fails={row['failure_count']:2d} p95={row['p95_latency_ms']:.1f}ms")
            key = (row["task_completion"] or 0.0, row["citation_precision"] or 0.0, -(row["p95_latency_ms"] or 0.0))
            if key > best_ev_key:
                best_ev_key = key
                best_ev_strat = strat

        print(f"\n[locked evidence selector from 6.1] {best_ev_strat}")

        # Persist winning 6.1 run (if not already raw_overlap)
        best61_run, best61_pl = run_rag_evaluation(
            db=db,
            fixture_path=v1_path,
            provider_mode="extractive",
            min_content_coverage=0.45,
            min_dense_cosine=0.30,
            evidence_strategy=best_ev_strat,
            sufficiency_mode="raw",
            run_name=f"Phase 6.1 Best Evidence Selector ({best_ev_strat}, raw suff)",
            notes=f"Regression run on v1 frozen isolating evidence selector `{best_ev_strat}` + citation-only-cited fix.",
            output_prefix="phase6",
            persist_run=True,
        )

        # 6.2: Winning evidence selector + dev-calibrated informative_idf sufficiency
        print(f"\n=== 3. Phase 6.2 Combined ({best_ev_strat} + informative_idf cov={idf_cov} cos={idf_cos}) on v1 frozen (Regression) ===")
        run62, pl62 = run_rag_evaluation(
            db=db,
            fixture_path=v1_path,
            provider_mode="extractive",
            min_content_coverage=idf_cov,
            min_dense_cosine=idf_cos,
            evidence_strategy=best_ev_strat,
            sufficiency_mode="informative_idf",
            run_name=f"Phase 6.2 Final ({best_ev_strat} + informative_idf, v1 Regression)",
            notes=(
                "Regression comparison on v1 frozen (already inspected!). "
                f"Evidence={best_ev_strat}, sufficiency=informative_idf ({idf_cov}, {idf_cos}) calibrated on rag_abstention_dev.json."
            ),
            output_prefix="phase6",
            persist_run=True,
        )
        m62 = pl62["metrics"]
        print(f"[6.2 {run62.run_id}] task={m62['task_completion_rate']:.4f} citP={m62['citation_precision_mean']:.4f} citR={m62['citation_recall_mean']:.4f} em={m62['direct_factual_contains_em']:.4f} corr_abs={m62['correct_abstention_rate']:.4f} incorr_abs={m62['incorrect_abstention_rate']:.4f} trust={m62['document_trust_pass_rate']:.4f} iso={m62['isolation_pass_rate']:.4f} fails={m62['failure_count']} p95={m62['p95_total_latency_ms']:.1f}ms")

        # 4. UNBIASED single-pass validation on UNSEEN v2 independent (24q, clean synthetic_demo_v2)
        print("\n=== 4. Unseen Independent Validation (`rag_eval_v2_independent.json`, 24q, clean `synthetic_demo_v2`) ===")
        v2_base_run, v2_base_pl = run_rag_evaluation(
            db=db,
            fixture_path=v2_path,
            provider_mode="extractive",
            min_content_coverage=0.45,
            min_dense_cosine=0.30,
            evidence_strategy="raw_overlap",
            sufficiency_mode="raw",
            run_name="Phase 6 Unseen v2 Reference (raw_overlap + raw suff)",
            notes="Reference baseline on unseen clean 24q synthetic_demo_v2 (no tuning performed on v2).",
            output_prefix="phase6_v2",
            persist_run=True,
        )
        v2_win_run, v2_win_pl = run_rag_evaluation(
            db=db,
            fixture_path=v2_path,
            provider_mode="extractive",
            min_content_coverage=idf_cov,
            min_dense_cosine=idf_cos,
            evidence_strategy=best_ev_strat,
            sufficiency_mode="informative_idf",
            run_name=f"Phase 6 Unseen v2 Validation ({best_ev_strat} + informative_idf)",
            notes="Locked Phase 6 configuration evaluated ONCE on unseen clean 24q synthetic_demo_v2.",
            output_prefix="phase6_v2",
            persist_run=True,
        )
        mv2b = v2_base_pl["metrics"]
        mv2w = v2_win_pl["metrics"]
        print(f"[v2 base {v2_base_run.run_id}] task={mv2b['task_completion_rate']:.4f} citP={mv2b['citation_precision_mean']:.4f} corr_abs={mv2b['correct_abstention_rate']:.4f} trust={mv2b['document_trust_pass_rate']:.4f} iso={mv2b['isolation_pass_rate']:.4f} fails={mv2b['failure_count']}")
        print(f"[v2 win  {v2_win_run.run_id}] task={mv2w['task_completion_rate']:.4f} citP={mv2w['citation_precision_mean']:.4f} corr_abs={mv2w['correct_abstention_rate']:.4f} trust={mv2w['document_trust_pass_rate']:.4f} iso={mv2w['isolation_pass_rate']:.4f} fails={mv2w['failure_count']}")

    # Save structured ablation reports (JSON, CSV, Markdown)
    summary = {
        "dev_calibration": {"raw": dev_raw, "informative_idf": dev_idf, "selected_idf_thresholds": {"min_content_coverage": idf_cov, "min_dense_cosine": idf_cos}},
        "evidence_ablation_v1_regression": ablation_rows,
        "selected_evidence_strategy": best_ev_strat,
        "persisted_runs": {
            "v1_best_61": best61_run.run_id,
            "v1_final_62": run62.run_id,
            "v2_reference": v2_base_run.run_id,
            "v2_final": v2_win_run.run_id,
        },
        "v1_final_62_metrics": m62,
        "v1_final_62_failures": pl62["failures"],
        "v2_reference_metrics": mv2b,
        "v2_final_metrics": mv2w,
        "v2_final_failures": v2_win_pl["failures"],
    }
    (rep_dir / "phase6_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = rep_dir / "phase6_evidence_ablation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    md = [
        "# Phase 6 Controlled Ablations & Validation Report",
        "",
        "> **Note:** `rag_eval_v1_frozen.json` (62q) failures were inspected during the Phase 5 audit, so all v1 numbers below represent **regression analysis**, not an unbiased test. Unbiased single-pass validation uses the clean unseen `rag_eval_v2_independent.json` (24q, `synthetic_demo_v2`).",
        "",
        "## 1. Abstention Threshold Calibration (`rag_abstention_dev.json`, 12q)",
        "| Mode | Min Cov | Min Cos | Answer Coverage | Correct Abstention | Incorrect Abstention |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dr in dev_raw + dev_idf:
        md.append(f"| `{dr['scoring_mode']}` | {dr['min_content_coverage']} | {dr['min_dense_cosine']} | {dr['answer_coverage']} | {dr['correct_abstention_rate']} | {dr['incorrect_abstention_rate']} |")
    md.extend([
        "",
        f"**Selected dev thresholds (`informative_idf`):** `min_content_coverage={idf_cov}`, `min_dense_cosine={idf_cos}`",
        "",
        "## 2. Evidence Selection Ablation A-E (v1 frozen Regression Analysis, `raw` sufficiency + citation fix)",
        "| Strategy | Task Comp | Cit Prec | Cit Rec | DF EM | DF F1 | Ev Cov | Corr Abs | Inc Abs | Trust | Iso | Fails | Mean ms | P95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in ablation_rows:
        md.append(
            f"| `{r['strategy']}` | {r['task_completion']} | {r['citation_precision']} | {r['citation_recall']} | "
            f"{r['direct_factual_contains_em']} | {r['direct_factual_token_f1']} | {r['evidence_coverage']} | "
            f"{r['correct_abstention']} | {r['incorrect_abstention']} | {r['document_trust']} | {r['isolation']} | "
            f"{r['failure_count']} | {r['mean_latency_ms']} | {r['p95_latency_ms']} |"
        )
    md.extend([
        "",
        f"## 3. Phase 6.2 Final (`{best_ev_strat}` + `informative_idf`, v1 Regression) — `{run62.run_id}`",
        f"- Task Completion: `{m62['task_completion_rate']}` (`{m62['failure_count']}` fails)",
        f"- Citation Precision / Recall / Validity: `{m62['citation_precision_mean']}` / `{m62['citation_recall_mean']}` / `{m62['citation_validity_rate']}`",
        f"- Direct Factual Contains EM / Token F1: `{m62['direct_factual_contains_em']}` / `{m62['direct_factual_token_f1']}`",
        f"- Correct / Incorrect Abstention: `{m62['correct_abstention_rate']}` / `{m62['incorrect_abstention_rate']}`",
        f"- Document Trust / Isolation: `{m62['document_trust_pass_rate']}` / `{m62['isolation_pass_rate']}`",
        "",
        f"### Remaining v1 Failures ({len(pl62['failures'])})",
    ])
    for fl in pl62["failures"]:
        md.append(f"- **`{fl['question_id']}` ({fl['category']}):** `{fl['failure_reason']}`")
    md.extend([
        "",
        "## 4. Unseen Clean Validation (`rag_eval_v2_independent.json`, 24q, `synthetic_demo_v2`)",
        "| Config | Run ID | Task Comp | Cit Prec | Cit Rec | DF EM | Corr Abs | Inc Abs | Trust | Iso | Fails | P95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Reference (`raw_overlap` + `raw`) | `{v2_base_run.run_id}` | {mv2b['task_completion_rate']} | {mv2b['citation_precision_mean']} | {mv2b['citation_recall_mean']} | {mv2b['direct_factual_contains_em']} | {mv2b['correct_abstention_rate']} | {mv2b['incorrect_abstention_rate']} | {mv2b['document_trust_pass_rate']} | {mv2b['isolation_pass_rate']} | {mv2b['failure_count']} | {mv2b['p95_total_latency_ms']} |",
        f"| Final (`{best_ev_strat}` + `informative_idf`) | `{v2_win_run.run_id}` | {mv2w['task_completion_rate']} | {mv2w['citation_precision_mean']} | {mv2w['citation_recall_mean']} | {mv2w['direct_factual_contains_em']} | {mv2w['correct_abstention_rate']} | {mv2w['incorrect_abstention_rate']} | {mv2w['document_trust_pass_rate']} | {mv2w['isolation_pass_rate']} | {mv2w['failure_count']} | {mv2w['p95_total_latency_ms']} |",
        "",
        f"### Remaining v2 Failures ({len(v2_win_pl['failures'])})",
    ])
    for fl in v2_win_pl["failures"]:
        md.append(f"- **`{fl['question_id']}` ({fl['category']}):** `{fl['failure_reason']}`")

    (rep_dir / "phase6_ablation_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n[done] Saved phase6_ablation_summary.{json,md} and phase6_evidence_ablation.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
