"""Run safe idempotent Phase 6 DB migration, seed datasets/failures, store real regression checks, and export OpenAPI spec."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.database.migrate import run_migrations  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.models.entities import EvaluationRun, RagEvaluationRun  # noqa: E402
from app.services.platform import (  # noqa: E402
    create_and_persist_regression_report,
    seed_dataset_versions,
    sync_failures_from_db,
)
from sqlalchemy import select  # noqa: E402


def main() -> int:
    mig = run_migrations()
    print("[migrate]", json.dumps(mig))

    with SessionLocal() as db:
        ds_added = seed_dataset_versions(db)
        print(f"[datasets] added={ds_added}")
        fail_sync = sync_failures_from_db(db, include_retrieval=True)
        print("[failures-synced]", json.dumps(fail_sync))

        # Run real persisted regression checks comparing preserved historical runs!
        ir_runs = {r.run_id: r for r in db.execute(select(EvaluationRun)).scalars().all()}
        rag_runs = {r.run_id: r for r in db.execute(select(RagEvaluationRun)).scalars().all()}
        print(f"[db-counts] ir_runs={len(ir_runs)} rag_runs={len(rag_runs)}")

        # 1) Retrieval: Phase 3 isolated BM25 -> Phase 4 approved Hybrid RRF (PASS expected)
        if "run_20261228_094617_c67ab9" in ir_runs and "run_20261228_100705_31cfa9" in ir_runs:
            r1 = create_and_persist_regression_report(
                db,
                "run_20261228_094617_c67ab9",
                "run_20261228_100705_31cfa9",
                name="Phase 3 Isolated BM25 -> Phase 4 Hybrid RRF (NFCorpus dev)",
            )
            print(f"[reg-ir-1] {r1['report_id']} decision={r1['release_decision']} alerts={r1['regression_alerts']}")

        # 2) Retrieval: Phase 4 Hybrid RRF -> Hybrid RRF + Cross-Encoder (latency warning expected!)
        if "run_20261228_100705_31cfa9" in ir_runs and "run_20261228_102823_bf65c2" in ir_runs:
            r2 = create_and_persist_regression_report(
                db,
                "run_20261228_100705_31cfa9",
                "run_20261228_102823_bf65c2",
                name="Phase 4 Hybrid RRF -> Hybrid RRF + Cross-Encoder pool=10",
            )
            print(f"[reg-ir-2] {r2['report_id']} decision={r2['release_decision']} alerts={r2['regression_alerts']}")

        # 3) RAG: Phase 5 Run #2 -> Phase 6.2 Final (v1 frozen regression)
        if "rageval_20261228_105500_4a7f43" in rag_runs and "rageval_20261228_111040_d63990" in rag_runs:
            r3 = create_and_persist_regression_report(
                db,
                "rageval_20261228_105500_4a7f43",
                "rageval_20261228_111040_d63990",
                name="Phase 5 Run #2 -> Phase 6.2 (bm25_sentence + informative_idf, v1 regression)",
            )
            print(f"[reg-rag-1] {r3['report_id']} decision={r3['release_decision']} alerts={r3['regression_alerts']}")

    # Export canonical live OpenAPI spec
    spec = app.openapi()
    spec_path = REPO_ROOT / "docs" / "openapi.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"[openapi] Exported {len(spec.get('paths', {}))} paths to {spec_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
