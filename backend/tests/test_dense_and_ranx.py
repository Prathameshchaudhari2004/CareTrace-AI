"""Unit and integration tests for DenseRetriever (FAISS + normalized embeddings).

Uses a tiny deterministic fake encoder for fast lightweight unit testing without
requiring repeated model loads during CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.retrieval.bm25 import ChunkRecord


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False, truncation: bool = False) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        # Just return placeholder tokens proportional to length for window-splitting tests
        return " ".join(f"w{i}" for i in ids)


class _FakeSentenceTransformer:
    def __init__(self, max_seq_length: int = 10) -> None:
        self.max_seq_length = max_seq_length
        self.tokenizer = _FakeTokenizer()

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True):
        vecs = []
        for t in texts:
            tl = t.lower()
            if "heart" in tl or "cardiac" in tl or "bnp" in tl:
                v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "cough" in tl or "lung" in tl or "pulmonary" in tl:
                v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            elif "kidney" in tl or "renal" in tl:
                v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(v)
                if norm > 0:
                    v = v / norm
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)


def test_dense_normalized_cosine_scope_and_persistence(tmp_path: Path):
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from app.retrieval.dense import DenseRetriever

    records = [
        ChunkRecord(
            chunk_id="c1", document_id="d1", document_name="d1.txt", title="Cardiac Note",
            page_number=1, text="Elevated BNP indicates cardiac volume overload.",
            source_type="synthetic_demo", collection_id="clinic", patient_scope="P1",
        ),
        ChunkRecord(
            chunk_id="c2", document_id="d2", document_name="d2.txt", title="Pulmonary Note",
            page_number=1, text="Persistent dry cough evaluated in pulmonary clinic.",
            source_type="synthetic_demo", collection_id="clinic", patient_scope="P2",
        ),
        ChunkRecord(
            chunk_id="c3", document_id="d3", document_name="d3.txt", title="Renal Note",
            page_number=1, text="Mild renal elevation monitored.",
            source_type="nfcorpus", collection_id="nfcorpus", patient_scope=None,
        ),
    ]

    retriever = DenseRetriever(model_name="fake-unit-test", batch_size=2, overflow_strategy="sliding_window", window_stride=64)
    retriever._model = _FakeSentenceTransformer(max_seq_length=256)
    retriever.max_seq_length = 256
    retriever.embedding_dim = 4

    save_dir = tmp_path / "dense_idx"
    retriever.build(records, cache_dir=save_dir)
    assert (save_dir / "index.faiss").exists()
    assert (save_dir / "embeddings.npy").exists()
    assert (save_dir / "records.json").exists()
    assert (save_dir / "meta.json").exists()

    # Cosine similarity of exact direction match = 1.0
    res = retriever.search("heart failure", top_k=2, collection_id="clinic", patient_scope="P1")
    assert [h.document_id for h in res.hits] == ["d1"]
    assert res.hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert res.query_encoding_ms >= 0.0
    assert res.faiss_search_ms >= 0.0

    # Strict scope isolation: P1 cannot retrieve P2 or nfcorpus
    iso = retriever.search("cough pulmonary", top_k=3, collection_id="clinic", patient_scope="P1")
    assert all(h.patient_scope == "P1" for h in iso.hits)
    assert all(h.document_id != "d2" and h.document_id != "d3" for h in iso.hits)

    # Reload from disk and verify identical search
    reloaded = DenseRetriever(model_name="fake-unit-test")
    reloaded._model = _FakeSentenceTransformer(max_seq_length=256)
    reloaded.load(save_dir)
    res_reloaded = reloaded.search("lung cough", top_k=1, collection_id="clinic")
    assert res_reloaded.hits[0].document_id == "d2"


def test_dense_sliding_window_prevents_silent_truncation():
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from app.retrieval.dense import DenseRetriever

    long_text = " ".join(f"tok{i}" for i in range(100))
    rec = ChunkRecord(
        chunk_id="lc1", document_id="ld1", document_name="long.txt", title="",
        page_number=1, text=long_text, source_type="nfcorpus", collection_id="nfcorpus", patient_scope=None,
    )
    retriever = DenseRetriever(model_name="fake-sw", overflow_strategy="sliding_window", window_stride=32)
    retriever._model = _FakeSentenceTransformer(max_seq_length=40)
    dense_recs, texts, report = retriever._expand_windows([rec])
    assert report.exceeding_count == 1
    assert report.total_indexed_windows > 1
    assert len(dense_recs) == len(texts) == report.total_indexed_windows
