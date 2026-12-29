"""Shared pytest fixtures with isolated temporary database and storage dirs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_caretrace.db"
    upload_dir = tmp_path / "uploads"
    index_dir = tmp_path / "processed"
    exp_dir = tmp_path / "experiments"
    rep_dir = tmp_path / "reports"
    for d in (upload_dir, index_dir, exp_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("INDEX_DIR", str(index_dir))
    monkeypatch.setenv("EXPERIMENTS_DIR", str(exp_dir))
    monkeypatch.setenv("REPORTS_DIR", str(rep_dir))

    from app.core.config import get_settings
    from app.database import session as db_session
    from app.retrieval.bm25 import bm25_manager

    get_settings.cache_clear()
    settings = get_settings()
    test_engine = db_session._build_engine(settings.database_url)
    db_session.engine = test_engine
    db_session.SessionLocal.configure(bind=test_engine)
    db_session.init_db(test_engine)
    bm25_manager._retriever = None

    yield {
        "tmp_path": tmp_path,
        "engine": test_engine,
        "SessionLocal": db_session.SessionLocal,
    }

    test_engine.dispose()
    get_settings.cache_clear()
    bm25_manager._retriever = None
