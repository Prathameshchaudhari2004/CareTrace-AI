"""Comprehensive Phase 4 tests: tokenizers, RRF, reranker, index sync, OCR, regression, API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ingestion.service import delete_document, ingest_bytes
from app.models.entities import DocumentPage
from app.retrieval.bm25 import ChunkRecord, RetrievalHit
from app.retrieval.hybrid import HybridHit, reciprocal_rank_fusion
from app.retrieval.regression import RegressionThresholds, compare_runs, paired_bootstrap_ci
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.tokenizers import (
    tokenize_abbreviation_norm,
    tokenize_clinical_stopwords,
    tokenize_stemming,
)


def _hit(doc_id: str, rank: int, score: float, text: str = "passage") -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        document_id=doc_id,
        chunk_id=f"{doc_id}::0",
        document_name=f"{doc_id}.txt",
        title=f"Title {doc_id}",
        page_number=1,
        passage=text,
        score=score,
        score_type="test",
        source_type="test",
        collection_id="nfcorpus",
        patient_scope=None,
    )


def test_tokenizer_negation_and_honorific_rules():
    neg = "Patient has no fever, not diabetic, without edema, negative culture, positive test."
    toks = set(tokenize_clinical_stopwords(neg))
    for protected in ("no", "not", "without", "negative", "positive"):
        assert protected in toks
    assert "has" not in toks

    # Honorific Dr. before capitalized name is stripped; standalone acronym DR stays!
    assert tokenize_abbreviation_norm("Dr. David Spence") == ["david", "spence"]
    assert "dr" in tokenize_abbreviation_norm("Dietary restriction (DR) lowers IGF-1")
    # Hyphenated medical compounds emit split + joined forms
    hyp = tokenize_abbreviation_norm("anti-inflammatory")
    assert "anti" in hyp and "inflammatory" in hyp and "antiinflammatory" in hyp

    # Stemmer collapses morphological variants
    stems = tokenize_stemming("cannabinoids receptors")
    assert stems[0].startswith("cannabinoid")


def test_rrf_math_missing_docs_weights_dedup_and_ties():
    bm25 = [_hit("d1", 1, 20.0), _hit("d1", 2, 18.0), _hit("d2", 3, 10.0)]  # duplicate d1!
    dense = [_hit("d3", 1, 0.9), _hit("d2", 2, 0.8)]

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60, bm25_weight=1.0, dense_weight=1.0, top_k=10)
    by_id = {h.document_id: h for h in fused}
    assert len(fused) == 3  # d1 deduplicated!
    # d2 has rank 2 in deduped bm25 AND rank 2 in dense -> 1/62 + 1/62
    assert by_id["d2"].bm25_rank == 2
    assert by_id["d2"].dense_rank == 2
    assert by_id["d2"].rrf_score == pytest.approx(2.0 / 62.0, abs=1e-7)
    # d1 missing from dense -> only 1/61
    assert by_id["d1"].dense_rank is None
    assert by_id["d1"].rrf_score == pytest.approx(1.0 / 61.0, abs=1e-7)
    # d3 missing from bm25 -> only 1/61; deterministic tie-break d1 < d3
    assert by_id["d3"].bm25_rank is None
    assert fused[0].document_id == "d2"
    assert fused[1].document_id == "d1"
    assert fused[2].document_id == "d3"

    # Weighted fusion flips preference toward Dense when dense_weight=3.0
    weighted = reciprocal_rank_fusion(bm25, dense, rrf_k=60, bm25_weight=1.0, dense_weight=3.0, top_k=10)
    assert weighted[0].document_id == "d2"
    assert weighted[1].document_id == "d3"


class _FakeCrossEncoder:
    max_length = 512
    tokenizer = None

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        out = []
        for q, p in pairs:
            score = 0.0
            for tok in q.lower().split():
                if tok in p.lower():
                    score += 2.0
            if "exact_match" in p.lower():
                score += 10.0
            out.append(score)
        return out


def test_cross_encoder_max_window_and_cache(tmp_path: Path):
    cache_file = tmp_path / "rr_cache.json"
    reranker = CrossEncoderReranker(model_name="fake-ce", batch_size=2, cache_path=cache_file)
    reranker._model = _FakeCrossEncoder()

    cands = [
        HybridHit(1, "d1", "c1", "d1.txt", "T1", 1, "unrelated intro", 0.03, 1, 1, 10.0, 0.8, "nf", "nf", None),
        HybridHit(2, "d2", "c2", "d2.txt", "T2", 1, "other text", 0.02, 2, 2, 9.0, 0.7, "nf", "nf", None),
    ]
    # d1's second window contains exact_match -> must beat d2 via max pooling!
    doc_windows = {
        "d1": ["intro text", "second window exact_match target"],
        "d2": ["methylmalonic acid note"],
    }
    res1 = reranker.rerank("methylmalonic", cands, top_k=2, doc_windows_map=doc_windows, use_cache=True)
    assert res1.hits[0].document_id == "d1"
    assert "exact_match" in res1.hits[0].passage
    assert res1.hits[0].windows_scored == 2
    assert res1.pairs_scored == 3
    assert res1.cache_hits == 0
    reranker.flush_cache()

    # Second pass hits cache completely!
    reranker2 = CrossEncoderReranker(model_name="fake-ce", batch_size=2, cache_path=cache_file)
    reranker2._model = _FakeCrossEncoder()
    res2 = reranker2.rerank("methylmalonic", cands, top_k=2, doc_windows_map=doc_windows, use_cache=True)
    assert res2.pairs_scored == 0
    assert res2.cache_hits == 3
    assert res2.hits[0].document_id == "d1"


def test_unified_index_incremental_delete_recovery_and_isolation(isolated_env):
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from app.retrieval.index_manager import UnifiedIndexManager
    from tests.test_dense_and_ranx import _FakeSentenceTransformer

    mgr = UnifiedIndexManager()
    mgr._shared_model = _FakeSentenceTransformer(max_seq_length=256)

    SessionLocal = isolated_env["SessionLocal"]
    with SessionLocal() as db:
        # Ingest 2 user docs in different patient scopes + 1 nfcorpus doc
        o1 = ingest_bytes(db, "p1.txt", b"Elevated BNP indicates heart overload.", collection_id="clinic", patient_scope="P1")
        v1 = mgr.add_document_incrementally(db, o1.document.id)
        assert v1["state"] == "ready"
        assert v1["doc_count"] == 1

        o2 = ingest_bytes(db, "p2.txt", b"Persistent dry cough in pulmonary referral.", collection_id="clinic", patient_scope="P2")
        v2 = mgr.add_document_incrementally(db, o2.document.id)
        assert v2["version"] == v1["version"] + 1
        assert v2["doc_count"] == 2

        # Collection/patient isolation on BOTH BM25 and Dense
        bm, dn, ns = mgr.get_retrievers_for_collection(db, "clinic")
        assert ns == "user_docs"
        assert [h.document_id for h in bm.search("cough", collection_id="clinic", patient_scope="P1").hits] == []
        assert all(h.patient_scope == "P1" for h in dn.search("cough", collection_id="clinic", patient_scope="P1").hits)

        # Simulate interrupted indexing crash marker -> must recover cleanly from SQLite!
        mgr._write_version_meta(99, state="building", note="simulated_crash")
        mgr._user_dense = None
        mgr._user_bm25 = None
        recovered = mgr.recover_user_index_if_needed(db)
        assert recovered is True
        assert mgr.health_snapshot()["user_index_state"] == "ready"
        assert mgr.health_snapshot()["user_doc_count"] == 2

        # Deletion rebuilds user index cleanly
        assert delete_document(db, o2.document.id) is True
        v3 = mgr.rebuild_user_indexes(db, reason="test_delete")
        assert v3["doc_count"] == 1
        assert [h.document_id for h in mgr.get_user_bm25(db).search("cough").hits] == []


def test_multipage_scanned_pdf_real_tesseract_ocr(isolated_env):
    from app.ingestion.ocr import detect_tesseract

    if not detect_tesseract().available:
        pytest.skip("Tesseract OCR not available.")

    pdf_path = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "syn_p002_multipage_scanned_report.pdf"
    if not pdf_path.exists():
        pytest.skip("Synthetic multi-page scanned PDF fixture missing.")

    SessionLocal = isolated_env["SessionLocal"]
    with SessionLocal() as db:
        out = ingest_bytes(db, pdf_path.name, pdf_path.read_bytes(), collection_id="ocr_mp", patient_scope="SYN-P002")
        assert out.document.status == "indexed"
        assert out.document.ocr_used is True
        assert out.document.page_count == 2
        pages = db.execute(
            __import__("sqlalchemy").select(DocumentPage).where(DocumentPage.document_id == out.document.id).order_by(DocumentPage.page_number)
        ).scalars().all()
        assert len(pages) == 2
        assert all(p.extraction_method == "ocr" for p in pages)
        assert "FEV1" in pages[0].normalized_text or "84" in pages[0].normalized_text
        assert "MULTIPAGE-OCR-PAGE-TWO-COMPLETE" in pages[1].normalized_text


def test_regression_detection_and_paired_bootstrap():
    base = {
        "run_id": "r_base",
        "metrics": {"recall@10": 0.20, "mrr@10": 0.50, "ndcg@10": 0.30, "p95_latency_ms": 100.0},
        "query_results": [
            {"query_id": "q1", "query_text": "alpha", "per_query_metrics": {"ndcg@10": 0.6}, "failure_category": None},
            {"query_id": "q2", "query_text": "beta", "per_query_metrics": {"ndcg@10": 0.0}, "failure_category": "no_relevant_in_top_10"},
        ],
    }
    cand = {
        "run_id": "r_cand",
        "metrics": {"recall@10": 0.15, "mrr@10": 0.45, "ndcg@10": 0.25, "p95_latency_ms": 200.0},
        "query_results": [
            {"query_id": "q1", "query_text": "alpha", "per_query_metrics": {"ndcg@10": 0.1}, "failure_category": "no_relevant_in_top_10"},
            {"query_id": "q2", "query_text": "beta", "per_query_metrics": {"ndcg@10": 0.4}, "failure_category": None},
        ],
    }
    rep = compare_runs(base, cand, RegressionThresholds(max_recall_drop=0.01, max_mrr_drop=0.01, max_ndcg_drop=0.01, max_p95_latency_increase_pct=50.0))
    assert rep["regression_detected"] is True
    assert len(rep["regression_alerts"]) == 4
    assert rep["newly_failed_query_ids"] == ["q1"]
    assert rep["recovered_query_ids"] == ["q2"]

    ci_sig = paired_bootstrap_ci([0.1, 0.2, 0.15, 0.12, 0.18], [0.5, 0.6, 0.55, 0.52, 0.58], n_resamples=2000, seed=42)
    assert ci_sig["ci_excludes_zero"] is True
    assert ci_sig["mean_diff_b_minus_a"] == pytest.approx(0.4, abs=1e-4)

    ci_tie = paired_bootstrap_ci([0.3, 0.3, 0.3], [0.3, 0.3, 0.3], n_resamples=1000, seed=42)
    assert ci_tie["ci_excludes_zero"] is False


def test_phase4_api_endpoints(isolated_env):
    from app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        cfg = client.get("/retrieval/configurations")
        assert cfg.status_code == 200
        assert "hybrid_rerank" in cfg.json()["strategies"]
        assert "clinical_stopwords" in cfg.json()["tokenizers"]

        hlth = client.get("/retrieval/health")
        assert hlth.status_code == 200
        assert hlth.json()["indexes"]["benchmark_namespace"] == "nfcorpus"

        exps = client.get("/experiments")
        assert exps.status_code == 200

        # Invalid strategy validation returns 422
        bad = client.post("/search", json={"query": "test", "strategy": "magic_ai"})
        assert bad.status_code == 422
