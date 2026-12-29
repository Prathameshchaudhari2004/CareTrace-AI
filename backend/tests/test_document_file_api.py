"""Security & functional tests for GET /documents/{doc_id}/file read-only preview endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.ingestion.service import ingest_bytes


def test_document_file_preview_scope_and_traversal_safety(isolated_env):
    from app.main import create_app

    SessionLocal = isolated_env["SessionLocal"]
    with SessionLocal() as db:
        out = ingest_bytes(
            db,
            "note.txt",
            b"Synthetic patient lab follow-up note.",
            source_type="uploaded",
            collection_id="clinic_a",
            patient_scope="SYN-1",
            save_file=True,
        )
        doc_id = out.document.id

        # Simulate traversal attempt stored maliciously in DB file_path
        evil = ingest_bytes(
            db,
            "evil.txt",
            b"hello",
            source_type="uploaded",
            collection_id="clinic_a",
            patient_scope="SYN-1",
            save_file=False,
        )
        evil.document.file_path = "../../../../etc/passwd"
        db.commit()
        evil_id = evil.document.id

    app = create_app()
    with TestClient(app) as client:
        # Authorized scope succeeds with nosniff header
        ok = client.get(f"/documents/{doc_id}/file?collection_id=clinic_a&patient_scope=SYN-1")
        assert ok.status_code == 200
        assert b"Synthetic patient lab follow-up note." in ok.content
        assert ok.headers.get("x-content-type-options") == "nosniff"

        # Detail payload advertises original_file_available=True
        det = client.get(f"/documents/{doc_id}").json()
        assert det["raw_metadata"]["original_file_available"] is True

        # Wrong collection or patient scope denied (403)
        assert client.get(f"/documents/{doc_id}/file?collection_id=clinic_b").status_code == 403
        assert client.get(f"/documents/{doc_id}/file?patient_scope=SYN-2").status_code == 403

        # Missing doc returns 404
        assert client.get("/documents/does_not_exist/file").status_code == 404

        # Path traversal outside allowed roots rejected (404)
        assert client.get(f"/documents/{evil_id}/file").status_code == 404
