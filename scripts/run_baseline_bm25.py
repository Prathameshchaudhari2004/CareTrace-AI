"""Ingest NFCorpus + synthetic demo fixtures and run the BM25 baseline evaluation.

Evaluates strictly on the NFCorpus `dev` split. The `test` split remains locked
until a final configuration is selected in later phases.

Usage:
    python scripts/run_baseline_bm25.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.logging_utils import configure_logging  # noqa: E402
from app.database.session import SessionLocal, init_db  # noqa: E402
from app.evaluation.runner import run_bm25_evaluation  # noqa: E402
from app.ingestion.service import ingest_bytes, ingest_structured_text_record  # noqa: E402
from app.models.entities import Document, EvaluationQueryResult  # noqa: E402
from app.retrieval.bm25 import bm25_manager  # noqa: E402


def ingest_nfcorpus(db) -> int:
    corpus_path = REPO_ROOT / "data" / "raw" / "nfcorpus" / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"NFCorpus corpus not found at {corpus_path}. Run scripts/download_nfcorpus.py first."
        )

    existing = set(
        db.execute(select(Document.id).where(Document.collection_id == "nfcorpus")).scalars().all()
    )
    added = 0
    t0 = time.perf_counter()
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            did = row["_id"]
            if did in existing:
                continue
            doc = ingest_structured_text_record(
                db=db,
                doc_id=did,
                title=row.get("title", ""),
                body_text=row.get("text", ""),
                source_type="nfcorpus",
                collection_id="nfcorpus",
                document_type="scientific_abstract",
                extra_metadata=row.get("metadata", {}),
            )
            if doc is not None:
                added += 1
            if added % 500 == 0 and added > 0:
                db.commit()
    db.commit()
    elapsed = time.perf_counter() - t0
    print(f"[nfcorpus] Added {added} new documents ({len(existing)} already present) in {elapsed:.2f}s")
    return added


def ingest_synthetic_demo(db) -> None:
    syn_dir = REPO_ROOT / "data" / "synthetic"
    manifest_path = syn_dir / "synthetic_manifest.json"
    if not manifest_path.exists():
        print("[synthetic] Manifest missing; run scripts/generate_synthetic_docs.py first.")
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        fpath = syn_dir / entry["filename"]
        if not fpath.exists():
            continue
        outcome = ingest_bytes(
            db=db,
            filename=entry["filename"],
            data=fpath.read_bytes(),
            source_type="synthetic_demo",
            collection_id=entry["collection_id"],
            patient_scope=entry.get("patient_scope"),
            document_type=entry["document_type"],
            chunking_strategy="recursive",
            chunk_size_tokens=200,
            chunk_overlap_tokens=30,
            save_file=False,
            extra_metadata={"synthetic": True, "warning": manifest["warning"]},
        )
        status_label = "duplicate-skipped" if outcome.duplicate_detected else outcome.document.status
        print(f"[synthetic] {entry['filename']} -> {status_label}: {outcome.message}")


def main() -> int:
    configure_logging("INFO")
    settings = get_settings()
    settings.ensure_directories()
    init_db()

    with SessionLocal() as db:
        ingest_nfcorpus(db)
        ingest_synthetic_demo(db)
        retriever = bm25_manager.rebuild(db, variant="okapi")

        eval_run = run_bm25_evaluation(
            db=db,
            retriever=retriever,
            dataset_name="nfcorpus",
            split_name="dev",
            collection_id="nfcorpus",
            top_k=10,
            run_name="BM25 Baseline v0.1 (NFCorpus dev)",
            notes=(
                "Initial unmodified baseline using rank-bm25 BM25Okapi (k1=1.5, b=0.75), "
                "simple lowercase [a-z0-9]+ tokenizer (no stemming, no stopwords), "
                "full title+abstract documents. Evaluated on dev split only; test split locked."
            ),
        )
        metrics = json.loads(eval_run.metrics_json)
        print("\n=== BM25 Baseline Evaluation Results (NFCorpus DEV) ===")
        print(f"Run ID:            {eval_run.run_id}")
        print(f"Corpus Docs:       {eval_run.corpus_doc_count}")
        print(f"Dev Queries:       {eval_run.query_count}")
        print(f"Indexing Time:     {eval_run.indexing_time_ms:.2f} ms")
        print(f"Eval Wall Time:    {eval_run.runtime_seconds:.3f} s ({metrics.get('queries_per_second')} q/s)")
        for key in (
            "precision@1", "precision@3", "precision@5", "precision@10",
            "recall@1", "recall@3", "recall@5", "recall@10",
            "hit_rate@1", "hit_rate@3", "hit_rate@5", "hit_rate@10",
            "mrr", "mrr@10", "ndcg@5", "ndcg@10",
            "mean_latency_ms", "p50_latency_ms", "p95_latency_ms",
            "failure_count_total", "no_relevant_in_top_10", "ranked_too_low_6_to_10",
        ):
            print(f"  {key:24s}: {metrics.get(key)}")

        # Print 10 sample factual failures (with titles) for collaborative inspection
        failures = (
            db.execute(
                select(EvaluationQueryResult)
                .where(
                    EvaluationQueryResult.run_id == eval_run.run_id,
                    EvaluationQueryResult.failure_category.is_not(None),
                )
                .limit(10)
            )
            .scalars()
            .all()
        )
        all_titles = {
            d.id: d.title
            for d in db.execute(select(Document.id, Document.title).where(Document.collection_id == "nfcorpus")).all()
        }
        print(f"\n=== Sample Actual Failures ({len(failures)} shown) ===")
        for i, fr in enumerate(failures, start=1):
            exp = json.loads(fr.expected_doc_ids_json)
            ret = json.loads(fr.retrieved_doc_ids_json)
            exp_ids = [did for did, s in sorted(exp.items(), key=lambda x: -x[1]) if s > 0][:3]
            print(f"\n[{i}] {fr.query_id} | {fr.failure_category} | Query: {fr.query_text}")
            print(f"    Expected ({sum(1 for v in exp.values() if v > 0)} rel): " + "; ".join(f"{d} ({all_titles.get(d,'')[:55]})" for d in exp_ids))
            print(f"    Top-3 Ret: " + "; ".join(f"{d} ({all_titles.get(d,'')[:55]})" for d in ret[:3]))

        print(f"\nArtifacts saved:")
        print(f"  SQLite DB : {settings.database_url}")
        print(f"  JSON Run  : {Path(settings.experiments_dir) / (eval_run.run_id + '.json')}")
        print(f"  Query CSV : {Path(settings.reports_dir) / (eval_run.run_id + '_queries.csv')}")
        print(f"  Summary   : {Path(settings.reports_dir) / 'evaluation_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
