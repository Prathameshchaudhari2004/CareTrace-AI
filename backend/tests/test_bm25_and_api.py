"""Tests for BM25 retriever, scope isolation, persistence, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.retrieval.bm25 import BM25Retriever, ChunkRecord, bm25_manager


def _sample_records() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="c1", document_id="d_p1", document_name="p1_discharge.pdf",
            title="Discharge P1", page_number=1,
            text="Patient SYN-P001 admitted for acute ankle edema and elevated BNP.",
            source_type="synthetic_demo", collection_id="synthetic_demo", patient_scope="SYN-P001",
        ),
        ChunkRecord(
            chunk_id="c2", document_id="d_p1", document_name="p1_discharge.pdf",
            title="Discharge P1", page_number=2,
            text="Patient SYN-P001 BNP improved after loop diuretic adjustment.",
            source_type="synthetic_demo", collection_id="synthetic_demo", patient_scope="SYN-P001",
        ),
        ChunkRecord(
            chunk_id="c3", document_id="d_p2", document_name="p2_referral.txt",
            title="Referral P2", page_number=1,
            text="Patient SYN-P002 referred for persistent dry nocturnal cough and spirometry.",
            source_type="synthetic_demo", collection_id="synthetic_demo", patient_scope="SYN-P002",
        ),
        ChunkRecord(
            chunk_id="c4", document_id="d_nf", document_name="MED-1.json",
            title="Vitamin D Study", page_number=1,
            text="Vitamin D supplementation reduced seasonal respiratory infections in trial.",
            source_type="nfcorpus", collection_id="nfcorpus", patient_scope=None,
        ),
    ]


def test_bm25_ranking_dedup_and_scope_isolation(tmp_path: Path):
    r = BM25Retriever()
    r.build(_sample_records())

    res = r.search("BNP edema", top_k=5, deduplicate_by_document=True)
    assert len(res.hits) == 1
    assert res.hits[0].document_id == "d_p1"

    # Patient scope isolation: searching SYN-P001 must NEVER return SYN-P002 or nfcorpus
    iso = r.search("cough vitamin", top_k=5, collection_id="synthetic_demo", patient_scope="SYN-P001")
    assert all(h.patient_scope == "SYN-P001" for h in iso.hits)
    assert iso.hits == []

    # Persistence round-trip
    pkl = tmp_path / "bm25.pkl"
    r.save(pkl)
    loaded = BM25Retriever.load(pkl)
    res2 = loaded.search("nocturnal cough", top_k=3)
    assert res2.hits[0].document_id == "d_p2"


def test_bm25_tiny_corpus_positive_idf_fix():
    tiny = [
        ChunkRecord(
            chunk_id="t1", document_id="a", document_name="a.txt", title="A", page_number=1,
            text="Elevated hemoglobin A1c and fasting glucose.", source_type="uploaded",
            collection_id="c", patient_scope="SYN-A",
        ),
        ChunkRecord(
            chunk_id="t2", document_id="b", document_name="b.txt", title="B", page_number=1,
            text="Chronic migraine prophylaxis with beta blocker.", source_type="uploaded",
            collection_id="c", patient_scope="SYN-B",
        ),
    ]
    r_raw = BM25Retriever(variant="okapi")
    r_raw.build(tiny)
    # Known BM25Okapi math limitation: when N=2, df=1 -> IDF = log(1.5/1.5) = 0.0
    assert r_raw.search("migraine", top_k=5).hits == []

    r_pos = BM25Retriever(variant="okapi_positive_idf")
    r_pos.build(tiny)
    hits = r_pos.search("migraine", top_k=5).hits
    assert [h.document_id for h in hits] == ["b"]
    # Zero term overlap must still score 0 and not appear
    assert r_pos.search("migraine", top_k=5, patient_scope="SYN-A").hits == []


def test_api_end_to_end_lifecycle(isolated_env):
    from app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["database_connected"] is True

        # Upload TXT doc for SYN-A
        resp = client.post(
            "/documents/upload",
            files={"file": ("p_a.txt", b"Elevated hemoglobin A1c and fasting glucose monitored.", "text/plain")},
            data={"collection_id": "clinic", "patient_scope": "SYN-A", "document_type": "lab_report"},
        )
        assert resp.status_code == 201
        doc_a_id = resp.json()["document"]["id"]
        assert resp.json()["duplicate_detected"] is False

        # Upload TXT doc for SYN-B
        resp_b = client.post(
            "/documents/upload",
            files={"file": ("p_b.txt", b"Chronic migraine prophylaxis with beta blocker.", "text/plain")},
            data={"collection_id": "clinic", "patient_scope": "SYN-B", "document_type": "referral"},
        )
        assert resp_b.status_code == 201

        # Search scoped to SYN-A must not return SYN-B
        s_resp = client.post(
            "/search",
            json={"query": "migraine beta blocker", "strategy": "bm25", "collection_id": "clinic", "patient_scope": "SYN-A"},
        )
        assert s_resp.status_code == 200
        assert s_resp.json()["results"] == []

        # Search scoped to SYN-B finds SYN-B
        s_resp_b = client.post(
            "/search",
            json={"query": "migraine", "strategy": "bm25", "collection_id": "clinic", "patient_scope": "SYN-B"},
        )
        assert s_resp_b.status_code == 200
        assert len(s_resp_b.json()["results"]) == 1

        # Phase 4 retrieval config & experiment endpoints respond cleanly
        assert client.get("/retrieval/configurations").status_code == 200
        assert client.get("/retrieval/health").status_code == 200
        assert client.get("/experiments").status_code == 200

        # Chunks & doc detail endpoints
        assert len(client.get(f"/documents/{doc_a_id}/chunks").json()) >= 1
        assert client.get(f"/documents/{doc_a_id}").status_code == 200

        # Dashboard summary matches real DB counts
        summary = client.get("/dashboard/summary").json()
        assert summary["indexed_documents"] == 2

        # Delete syncs BM25 index
        assert client.delete(f"/documents/{doc_a_id}").status_code == 200
        assert client.get(f"/documents/{doc_a_id}").status_code == 404
        assert client.post("/search", json={"query": "hemoglobin A1c", "strategy": "bm25"}).json()["results"] == []
