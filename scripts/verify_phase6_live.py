"""Live uvicorn HTTP verification for Phase 6 platform endpoints (read-only against real DB)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
PORT = 8011
BASE = f"http://127.0.0.1:{PORT}"


def wait_ready(timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("uvicorn server did not become ready within timeout")


def main() -> int:
    py = str(REPO_ROOT / ".venv" / "Scripts" / "python.exe")
    proc = subprocess.Popen(
        [py, "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_ready()
        with httpx.Client(base_url=BASE, timeout=15.0) as c:
            checks = [
                ("GET /health", c.get("/health")),
                ("GET /rag/health", c.get("/rag/health")),
                ("GET /dashboard/summary", c.get("/dashboard/summary")),
                ("GET /dashboard/trends", c.get("/dashboard/trends")),
                ("GET /dashboard/activity", c.get("/dashboard/activity")),
                ("GET /dashboard/failure-distribution", c.get("/dashboard/failure-distribution")),
                ("GET /failures?experiment_kind=rag&limit=5", c.get("/failures?experiment_kind=rag&limit=5")),
                ("GET /experiments", c.get("/experiments")),
                ("GET /experiments/compare (IR)", c.get("/experiments/compare?baseline_run_id=run_20261228_094617_c67ab9&candidate_run_id=run_20261228_100705_31cfa9")),
                ("GET /experiments/compare (incompat)", c.get("/experiments/compare?baseline_run_id=run_20261228_094617_c67ab9&candidate_run_id=rageval_20261228_105500_4a7f43")),
                ("GET /regressions", c.get("/regressions")),
                ("GET /datasets", c.get("/datasets")),
                ("GET /datasets/nfcorpus/versions", c.get("/datasets/nfcorpus/versions")),
                ("GET /reports/export (json)", c.get("/reports/export?id=rageval_20261228_111040_d63990&format=json")),
                ("GET /reports/export (csv)", c.get("/reports/export?id=rageval_20261228_111040_d63990&format=csv")),
                ("GET /reports/export (md)", c.get("/reports/export?id=rageval_20261228_111040_d63990&format=markdown")),
                ("GET /openapi.json", c.get("/openapi.json")),
            ]
            for label, resp in checks:
                assert resp.status_code == 200, f"{label} -> HTTP {resp.status_code}: {resp.text[:200]}"
                print(f"[PASS] {label} -> {resp.status_code} ({len(resp.content)} bytes)")

            ds = c.get("/dashboard/summary").json()
            print("[summary-snapshot]", json.dumps({
                "indexed_documents": ds["indexed_documents"],
                "total_chunks": ds["total_chunks"],
                "nfcorpus_documents": ds["nfcorpus_documents"],
                "synthetic_documents": ds["synthetic_documents"],
                "uploaded_documents": ds["uploaded_documents"],
                "benchmark_datasets": ds["benchmark_datasets"],
                "total_experiments": ds["total_experiments"],
                "open_failures": ds["open_failures"],
                "critical_failures": ds["critical_failures"],
                "resolved_failures": ds["resolved_failures"],
                "regression_reports_count": ds["regression_reports_count"],
                "latest_release_decision": ds["latest_release_decision"],
            }))
            inc = c.get("/experiments/compare?baseline_run_id=run_20261228_094617_c67ab9&candidate_run_id=rageval_20261228_105500_4a7f43").json()
            assert inc["compatible"] is False and inc["release_decision"] == "insufficient_evidence"
            fd = c.get("/dashboard/failure-distribution").json()
            print("[failure-dist]", json.dumps(fd))
            oa = c.get("/openapi.json").json()
            print(f"[openapi-paths] {len(oa['paths'])} paths")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
