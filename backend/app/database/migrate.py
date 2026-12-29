"""Safe, idempotent SQLite schema migration and backup utility for Phase 6.

Preserves ALL existing Phase 2-5 rows without modifying or dropping tables.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.core.config import REPO_ROOT
from app.database.session import engine as default_engine
from app.database.session import init_db

_SAFE_INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS ix_eval_runs_dataset_created ON evaluation_runs (dataset_name, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_eval_runs_strategy ON evaluation_runs (strategy_name)",
    "CREATE INDEX IF NOT EXISTS ix_rag_eval_fixture_created ON rag_evaluation_runs (fixture_name, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_failure_records_status_sev ON failure_records (review_status, severity)",
    "CREATE INDEX IF NOT EXISTS ix_failure_records_cat_exp ON failure_records (failure_category, experiment_id)",
    "CREATE INDEX IF NOT EXISTS ix_failure_records_created ON failure_records (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_regression_reports_decision ON regression_reports (release_decision, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_evaluation_jobs_status ON evaluation_jobs (status)",
)


def backup_sqlite_db(db_path: Path | None = None, backup_dir: Path | None = None) -> Path | None:
    """Create a timestamped backup copy of SQLite DB before schema migration."""
    src = db_path or (REPO_ROOT / "data" / "caretrace.db")
    if not src.exists():
        return None
    bdir = backup_dir or (REPO_ROOT / "data" / "backups")
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dst = bdir / f"{src.stem}_backup_{ts}.db"
    shutil.copy2(src, dst)
    return dst


def run_migrations(target_engine: Engine | None = None) -> dict:
    """Idempotently create new Phase 6 tables, add performance indexes, and mark stale running jobs."""
    eng = target_engine or default_engine
    init_db(eng)
    created_indexes: list[str] = []
    recovered_jobs = 0

    with eng.begin() as conn:
        for stmt in _SAFE_INDEX_STATEMENTS:
            conn.execute(text(stmt))
            created_indexes.append(stmt.split("IF NOT EXISTS ")[1].split(" ON ")[0])

        # Mark any jobs left in `running` from a crashed/restarted server as `interrupted`
        res = conn.execute(
            text("UPDATE evaluation_jobs SET status='interrupted', current_step='Interrupted by restart' WHERE status='running'")
        )
        recovered_jobs = res.rowcount or 0

    return {"indexes_ensured": created_indexes, "interrupted_jobs_recovered": recovered_jobs}
