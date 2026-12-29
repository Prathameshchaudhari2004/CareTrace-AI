"""Compute factual diagnostic statistics on the latest saved BM25 evaluation JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    exp_dir = REPO_ROOT / "experiments"
    files = sorted(exp_dir.glob("run_*.json"))
    if not files:
        print("No evaluation JSON files found.")
        return 1
    latest = files[-1]
    data = json.loads(latest.read_text(encoding="utf-8"))
    qres = data["query_results"]

    ceilings_5 = []
    ceilings_10 = []
    zero_hits = []
    partial_failures = 0
    lens = {1: 0, 2: 0, 3: 0}
    dr_failures = []
    grade2_total = 0
    grade2_hit_top10 = 0

    for q in qres:
        exp = q["expected_doc_ids"]
        n_rel = sum(1 for v in exp.values() if v > 0)
        ceilings_5.append(min(5, n_rel) / n_rel)
        ceilings_10.append(min(10, n_rel) / n_rel)
        g2 = {d for d, v in exp.items() if v == 2}
        grade2_total += len(g2)
        ret_set = set(q["retrieved_doc_ids"])
        grade2_hit_top10 += len(g2 & ret_set)

        if not q["retrieved_doc_ids"]:
            zero_hits.append((q["query_id"], q["query_text"], n_rel))
        elif len(q["retrieved_doc_ids"]) < 10 and q["failure_category"]:
            partial_failures += 1

        if q["failure_category"]:
            wc = len(q["query_text"].split())
            bucket = 1 if wc == 1 else (2 if wc == 2 else 3)
            lens[bucket] += 1
            ql = q["query_text"].lower()
            if "dr." in ql or ql.startswith("dr "):
                dr_failures.append((q["query_id"], q["query_text"], q["retrieved_doc_ids"][:2]))

    c5 = sum(ceilings_5) / len(ceilings_5)
    c10 = sum(ceilings_10) / len(ceilings_10)
    r5 = data["metrics"]["recall@5"]
    r10 = data["metrics"]["recall@10"]

    print(f"File: {latest.name}")
    print(f"Oracle Recall@5 ceiling  : {c5:.4f} (actual {r5:.4f} = {r5 / c5:.1%} of ceiling)")
    print(f"Oracle Recall@10 ceiling : {c10:.4f} (actual {r10:.4f} = {r10 / c10:.1%} of ceiling)")
    print(f"Grade-2 docs retrieved in top-10: {grade2_hit_top10} / {grade2_total} ({grade2_hit_top10 / max(1, grade2_total):.1%})")
    print(f"Queries returning 0 hits : {len(zero_hits)} / {len(qres)}")
    print(f"Failure queries with 1-9 hits: {partial_failures}")
    print(f"Failures by query length : 1-word={lens[1]}, 2-word={lens[2]}, 3+-word={lens[3]}")
    print(f"Dr./abbreviation-collision candidates ({len(dr_failures)}): {dr_failures}")
    print("First 15 zero-hit queries:")
    for qid, qt, nr in zero_hits[:15]:
        print(f"  {qid} ({nr} rel): {qt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
