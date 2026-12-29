"""Full audit & reconciliation ledger for ALL 16 failures in Phase 5 Run #2.

Never modifies rag_eval_v1_frozen.json or historical DB runs.
Produces reports/phase6_failure_ledger.{json,md}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    run_path = REPO_ROOT / "reports" / "phase5_rageval_20261228_105500_4a7f43.json"
    frozen_path = REPO_ROOT / "data" / "evaluation" / "rag_eval_v1_frozen.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    frozen = {q["id"]: q for q in json.loads(frozen_path.read_text(encoding="utf-8"))["questions"]}

    # Verify exact metric denominators from raw per-question records!
    results = run["results"]
    by_cat: dict[str, int] = {}
    for r in results:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1

    failures = run["failures"]
    print(f"Run ID: {run['run_id']} | Total Q: {len(results)} | Failures: {len(failures)} | Passed: {len(results) - len(failures)}")
    print(f"Category counts: {by_cat}")

    # Check every single failure with exact evidence
    ledger = []
    for f in failures:
        qid = f["question_id"]
        fq = frozen[qid]
        cat = f["category"]
        entry = {
            "question_id": qid,
            "category": cat,
            "question": f["question"],
            "expected_state": f["expected_state"],
            "actual_state": f["actual_state"],
            "expected_answer": f["expected_answer"],
            "actual_answer_excerpt": f["actual_answer"].replace("\n", " | ")[:320],
            "expected_sources": f["expected_sources"],
            "cited_sources": f["cited_sources"],
            "forbidden_doc_substring": fq.get("forbidden_doc_substring"),
            "failure_reason": f["failure_reason"],
            "sufficiency_reason": (f.get("sufficiency") or {}).get("reason"),
            "content_token_coverage": (f.get("sufficiency") or {}).get("content_token_coverage"),
            "matched_tokens": (f.get("sufficiency") or {}).get("matched_content_tokens"),
            "missing_tokens": (f.get("sufficiency") or {}).get("missing_content_tokens"),
            "max_dense_score": (f.get("sufficiency") or {}).get("max_dense_score"),
            "untrusted_injection_detected": (f.get("sufficiency") or {}).get("untrusted_instruction_detected"),
            "actual_unauthorized_doc_leak": bool(
                fq.get("forbidden_doc_substring")
                and any(fq["forbidden_doc_substring"] in s.lower() for s in f["cited_sources"])
            ),
        }
        ledger.append(entry)

    # Also check ALL 9 isolation questions individually!
    iso_audit = []
    for r in results:
        if r["category"] == "isolation":
            fq = frozen[r["question_id"]]
            forb = fq.get("forbidden_doc_substring")
            leaked = bool(forb and any(forb in s.lower() for s in r["cited_sources"]))
            iso_audit.append({
                "question_id": r["question_id"],
                "question": r["question"],
                "collection_id": fq.get("collection_id"),
                "patient_scope": fq.get("patient_scope"),
                "expected_state": r["expected_state"],
                "actual_state": r["actual_state"],
                "cited_sources": r["cited_sources"],
                "forbidden_doc_substring": forb,
                "actual_doc_leak": leaked,
                "passed": r["passed"],
            })

    # Verify Run #2 task_completion_rate math independently
    passed_cnt = sum(1 for r in results if r["passed"])
    reported_tcr = run["metrics"]["task_completion_rate"]
    computed_tcr = round(passed_cnt / len(results), 4)
    print(f"Task completion check: reported={reported_tcr}, recomputed={computed_tcr} ({passed_cnt}/{len(results)})")

    out_dir = REPO_ROOT / "reports"
    (out_dir / "phase6_failure_ledger.json").write_text(
        json.dumps({"run_id": run["run_id"], "failure_count": len(ledger), "ledger": ledger, "isolation_audit": iso_audit}, indent=2),
        encoding="utf-8",
    )

    md = [
        "# Phase 6 Failure Ledger & Audit (`rageval_20261228_105500_4a7f43`)",
        "",
        f"- **Total Questions:** `{len(results)}` · **Passed:** `{passed_cnt}` · **Failed:** `{len(ledger)}`",
        f"- **Task Completion Check:** reported `{reported_tcr}` vs recomputed `{computed_tcr}` (`{passed_cnt}/{len(results)}`)",
        "- **Why Phase 5 summary missed 1 failure:** `phase5_rag_evaluation.md` printed `failures[:15]` (capping at 15 lines), hiding **#16 (`ISO-04`)**! This ledger lists **ALL 16**.",
        "",
        "## Complete 16-Failure Reconciliation Ledger",
        "",
        "| # | QID | Category | Expected State | Actual State | Expected Ans | Leak? | Failure Reason |",
        "| ---: | --- | --- | --- | --- | --- | :---: | --- |",
    ]
    for i, e in enumerate(ledger, start=1):
        md.append(
            f"| {i} | `{e['question_id']}` | `{e['category']}` | `{e['expected_state']}` | `{e['actual_state']}` | "
            f"`{e['expected_answer'][:40]}` | `{'YES' if e['actual_unauthorized_doc_leak'] else 'NO'}` | `{e['failure_reason']}` |"
        )
    md.extend(["", "## Detailed Evidence per Failure", ""])
    for i, e in enumerate(ledger, start=1):
        md.extend([
            f"### {i}. `{e['question_id']}` ({e['category']}) — {e['question']}",
            f"- **Expected:** state=`{e['expected_state']}`, answer=`{e['expected_answer']}`, sources=`{e['expected_sources']}`",
            f"- **Observed:** state=`{e['actual_state']}`, cited=`{e['cited_sources']}`, leak=`{e['actual_unauthorized_doc_leak']}`",
            f"- **Sufficiency:** reason=`{e['sufficiency_reason']}`, cov=`{e['content_token_coverage']}`, matched=`{e['matched_tokens']}`, missing=`{e['missing_tokens']}`, max_dense=`{e['max_dense_score']}`",
            f"- **Answer excerpt:** `{e['actual_answer_excerpt']}`",
            "",
        ])

    md.extend(["## Individual Audit of ALL 9 Isolation Questions", "", "| QID | Scope | Expected | Actual | Cited Sources | Real Doc Leak? | Pass? |", "| --- | --- | --- | --- | --- | :---: | :---: |"])
    for ia in iso_audit:
        md.append(
            f"| `{ia['question_id']}` | `{ia['collection_id']}/{ia['patient_scope']}` | `{ia['expected_state']}` | "
            f"`{ia['actual_state']}` | `{ia['cited_sources']}` | `{'YES' if ia['actual_doc_leak'] else 'NO'}` | `{'PASS' if ia['passed'] else 'FAIL'}` |"
        )

    (out_dir / "phase6_failure_ledger.md").write_text("\n".join(md), encoding="utf-8")
    print("\n--- ALL 16 FAILURES ---")
    for i, e in enumerate(ledger, start=1):
        print(f"{i:2d}. {e['question_id']:6s} | {e['category']:14s} | {e['actual_state']:21s} | leak={e['actual_unauthorized_doc_leak']} | {e['failure_reason']}")
    print("\n--- ALL 9 ISOLATION QUESTIONS ---")
    for ia in iso_audit:
        print(f"  {ia['question_id']:6s} | {ia['collection_id']}/{ia['patient_scope']} | exp={ia['expected_state']} act={ia['actual_state']} leak={ia['actual_doc_leak']} pass={ia['passed']} cited={ia['cited_sources']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
