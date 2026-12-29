"""Single, final, frozen evaluation on the untouched BEIR NFCorpus test split (323 queries).

Governance rules enforced by this script:
1. Refuses to run if any completed `test` evaluation run already exists in SQLite
   (prevents accidental repeated test evaluation or tuning).
2. Computes and logs the canonical frozen configuration, model versions, index
   checksums, and dataset checksums BEFORE reading test queries/qrels.
3. Executes Hybrid RRF (`clinical_combined` BM25 + `all-MiniLM-L6-v2` FAISS,
   `rrf_k=30`, `bm25_depth=100`, `dense_depth=100`, equal weights, Cross-Encoder
   disabled) exactly ONCE over the 323 test queries.
4. Cross-checks returned top-10 metrics against `ranx` (Burges nDCG) without
   re-running retrieval.
5. Writes privacy- and portability-safe reports (relative paths only) to:
   - reports/final_test_evaluation.json
   - reports/final_test_evaluation.csv
   - reports/final_test_evaluation.md
   and persists the run in SQLite + `experiments/<run_id>.json`.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.database.session import SessionLocal  # noqa: E402
from app.evaluation.runner import load_eval_split, run_retriever_evaluation  # noqa: E402
from app.models.entities import EvaluationRun  # noqa: E402
from app.retrieval.bm25 import BM25Retriever  # noqa: E402
from app.retrieval.dense import DenseRetriever  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402


FROZEN_CONFIG: dict[str, Any] = {
    "strategy": "hybrid_rrf",
    "bm25_index_relpath": "data/processed/bm25_nfcorpus_clinical_combined.pkl",
    "bm25_tokenizer": "clinical_combined",
    "bm25_variant": "okapi",
    "dense_index_relpath": "data/processed/dense_nfcorpus_minilm_l6_v2_sw",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "dense_overflow_strategy": "sliding_window",
    "dense_window_stride": 192,
    "rrf_k": 30,
    "bm25_depth": 100,
    "dense_depth": 100,
    "bm25_weight": 1.0,
    "dense_weight": 1.0,
    "cross_encoder_enabled": False,
    "top_k": 10,
    "collection_id": "nfcorpus",
    "dataset_name": "nfcorpus",
    "split_name": "test",
    "dev_reference_run_id": "run_20261228_100705_31cfa9",
    "ndcg_gain_convention": "burges_exponential_(2^rel-1)/log2(rank+1)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def oracle_recall(qrels: dict[str, dict[str, int]], k: int) -> float:
    vals = []
    for qrel in qrels.values():
        n_rel = sum(1 for g in qrel.values() if g > 0)
        if n_rel > 0:
            vals.append(min(k, n_rel) / float(n_rel))
    return round(float(np.mean(vals)), 6) if vals else 0.0


def grade2_stats(per_query_rows: list[dict[str, Any]], k: int = 10) -> dict[str, Any]:
    total_g2 = 0
    hits_g2 = 0
    per_q_g2_recalls: list[float] = []
    for row in per_query_rows:
        g2_docs = {d for d, g in row["expected_doc_ids"].items() if g >= 2}
        if not g2_docs:
            continue
        top_ids = set(row["retrieved_doc_ids"][:k])
        hit_cnt = len(g2_docs & top_ids)
        total_g2 += len(g2_docs)
        hits_g2 += hit_cnt
        per_q_g2_recalls.append(hit_cnt / float(len(g2_docs)))
    return {
        "queries_with_grade2": len(per_q_g2_recalls),
        "total_grade2_docs": total_g2,
        "grade2_hits_at_k": hits_g2,
        "grade2_micro_recall_at_k": round(hits_g2 / max(1, total_g2), 6),
        "grade2_macro_recall_at_k": round(float(np.mean(per_q_g2_recalls)), 6) if per_q_g2_recalls else 0.0,
    }


def cross_validate_with_ranx(per_query_rows: list[dict[str, Any]]) -> dict[str, float]:
    from ranx import Qrels, Run, evaluate

    qrels_dict: dict[str, dict[str, int]] = {}
    run_dict: dict[str, dict[str, float]] = {}
    for row in per_query_rows:
        qid = row["query_id"]
        qrels_dict[qid] = {d: int(g) for d, g in row["expected_doc_ids"].items()}
        # Use strict descending rank-based scores matching retrieved_doc_ids order
        run_dict[qid] = {
            d: float(len(row["retrieved_doc_ids"]) - idx)
            for idx, d in enumerate(row["retrieved_doc_ids"])
        }
    qrels_obj = Qrels(qrels_dict)
    run_obj = Run(run_dict)
    metrics = [
        "precision@1",
        "precision@5",
        "precision@10",
        "recall@5",
        "recall@10",
        "hit_rate@5",
        "hit_rate@10",
        "mrr@10",
        "ndcg_burges@5",
        "ndcg_burges@10",
    ]
    res = evaluate(qrels_obj, run_obj, metrics)
    return {k: round(float(v), 6) for k, v in res.items()}


def main() -> None:
    db = SessionLocal()
    try:
        # Step 0: Guard against accidental repeated test evaluation
        existing_test = db.scalars(
            select(EvaluationRun).where(
                EvaluationRun.dataset_name == "nfcorpus",
                EvaluationRun.split_name == "test",
            )
        ).all()
        if existing_test:
            ids = [r.run_id for r in existing_test]
            raise SystemExit(
                f"Refusing to re-run locked test split: existing test run(s) found in DB: {ids}"
            )

        # Step 1: Load and verify isolated NFCorpus indexes BEFORE reading test split
        bm25_path = REPO_ROOT / FROZEN_CONFIG["bm25_index_relpath"]
        dense_dir = REPO_ROOT / FROZEN_CONFIG["dense_index_relpath"]
        if not bm25_path.exists() or not dense_dir.exists():
            raise SystemExit(f"Missing required prebuilt index(es): {bm25_path}, {dense_dir}")

        bm25 = BM25Retriever.load(bm25_path)
        bm25_docs = {r.document_id for r in bm25.records}
        bm25_cols = {r.collection_id for r in bm25.records}
        bm25_types = {r.source_type for r in bm25.records}
        assert len(bm25_docs) == 3633, f"Expected 3633 BM25 docs, got {len(bm25_docs)}"
        assert bm25_cols == {"nfcorpus"}, f"Unexpected BM25 collections: {bm25_cols}"
        assert bm25.tokenizer_name == "clinical_combined", f"Unexpected tokenizer: {bm25.tokenizer_name}"

        dense = DenseRetriever(
            model_name=FROZEN_CONFIG["embedding_model"],
            overflow_strategy=FROZEN_CONFIG["dense_overflow_strategy"],
            window_stride=FROZEN_CONFIG["dense_window_stride"],
            device="cpu",
        )
        dense.load(dense_dir)
        dense_docs = {r.document_id for r in dense.records}
        dense_cols = {r.collection_id for r in dense.records}
        assert len(dense_docs) == 3633, f"Expected 3633 Dense docs, got {len(dense_docs)}"
        assert dense_cols == {"nfcorpus"}, f"Unexpected Dense collections: {dense_cols}"
        assert dense.model_name == FROZEN_CONFIG["embedding_model"]

        # Step 2: Compute frozen hashes BEFORE accessing test queries
        eval_dir = REPO_ROOT / "data" / "evaluation"
        checksums = {
            "bm25_index_sha256": sha256_file(bm25_path),
            "dense_index_faiss_sha256": sha256_file(dense_dir / "index.faiss"),
            "dense_meta_json_sha256": sha256_file(dense_dir / "meta.json"),
            "dataset_manifest_sha256": sha256_file(eval_dir / "dataset_manifest.json"),
            "test_queries_sha256": sha256_file(eval_dir / "nfcorpus_test_queries.jsonl"),
            "test_qrels_sha256": sha256_file(eval_dir / "nfcorpus_test_qrels.tsv"),
        }
        freeze_payload = {
            "frozen_config": FROZEN_CONFIG,
            "checksums": checksums,
            "dense_model_versions": dense.model_versions,
            "bm25_variant": bm25.variant,
            "bm25_k1": bm25.k1,
            "bm25_b": bm25.b,
            "bm25_chunk_count": len(bm25.records),
            "dense_vector_count": len(dense.records),
        }
        config_hash = hashlib.sha256(
            json.dumps(freeze_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        frozen_at = datetime.now(timezone.utc).isoformat()
        print("=== FROZEN CONFIGURATION (BEFORE TEST EXECUTION) ===")
        print(f"Frozen At (UTC): {frozen_at}")
        print(f"Config Hash (SHA-256): {config_hash}")
        print(f"BM25: variant={bm25.variant}, tokenizer={bm25.tokenizer_name}, docs={len(bm25_docs)}, cols={bm25_cols}, types={bm25_types}")
        print(f"Dense: model={dense.model_name}, docs={len(dense_docs)}, vectors={len(dense.records)}, cols={dense_cols}")
        print(f"RRF: k={FROZEN_CONFIG['rrf_k']}, bm25_depth={FROZEN_CONFIG['bm25_depth']}, dense_depth={FROZEN_CONFIG['dense_depth']}, weights=(1.0, 1.0), cross_encoder=False")
        print(f"Test queries SHA-256: {checksums['test_queries_sha256']}")
        print(f"Test qrels SHA-256:   {checksums['test_qrels_sha256']}")

        # Step 3: Warm up encoder + FAISS + BM25 using a non-test dummy query
        hybrid = HybridRetriever(
            bm25_retriever=bm25,
            dense_retriever=dense,
            rrf_k=FROZEN_CONFIG["rrf_k"],
            bm25_depth=FROZEN_CONFIG["bm25_depth"],
            dense_depth=FROZEN_CONFIG["dense_depth"],
            bm25_weight=FROZEN_CONFIG["bm25_weight"],
            dense_weight=FROZEN_CONFIG["dense_weight"],
        )
        hybrid.warmup("warmup medical retrieval query")
        gc.collect()
        proc = psutil.Process()
        rss_before_mb = proc.memory_info().rss / (1024 * 1024)

        disk_bytes = bm25_path.stat().st_size + DenseRetriever.disk_usage_bytes(dense_dir)

        # Step 4: Execute untouched test split EXACTLY ONCE
        eval_run, payload = run_retriever_evaluation(
            db=db,
            retriever=hybrid,
            strategy_name="hybrid",
            model_version="RRF(BM25[clinical_combined] + all-MiniLM-L6-v2)",
            chunking_strategy="bm25_clinical_combined+dense_sw_256_s192",
            chunk_config={"bm25": "clinical_combined", "dense": "sliding_window_256_s192"},
            retrieval_config={
                "strategy": "hybrid",
                "bm25_variant": bm25.variant,
                "bm25_tokenizer": bm25.tokenizer_name,
                "bm25_k1": bm25.k1,
                "bm25_b": bm25.b,
                "embedding_model": dense.model_name,
                "rrf_k": FROZEN_CONFIG["rrf_k"],
                "bm25_depth": FROZEN_CONFIG["bm25_depth"],
                "dense_depth": FROZEN_CONFIG["dense_depth"],
                "bm25_weight": FROZEN_CONFIG["bm25_weight"],
                "dense_weight": FROZEN_CONFIG["dense_weight"],
                "cross_encoder_enabled": False,
                "frozen_config_hash": config_hash,
                "frozen_at_utc": frozen_at,
                "note": "Single final untouched held-out test split evaluation. Top-K=10 online retrieval shape; MRR=MRR@10.",
            },
            dataset_name="nfcorpus",
            split_name="test",
            collection_id="nfcorpus",
            top_k=10,
            full_ranking_for_mrr=False,
            run_name="FINAL FROZEN TEST: Hybrid RRF (k=30, d=100, CE=off)",
            notes=f"Single final independent evaluation on untouched BEIR NFCorpus test split (323q). Frozen config SHA-256: {config_hash}. Zero parameter tuning performed after execution.",
            disk_usage_bytes=disk_bytes,
            peak_rss_mb=getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024 * 1024),
        )
        rss_after_mb = proc.memory_info().rss / (1024 * 1024)

        per_query_rows = payload["query_results"]
        test_metrics = dict(payload["metrics"])

        # Step 5: Compute additional descriptive stats from returned rows (NO re-querying)
        test_queries, test_qrels = load_eval_split("nfcorpus", "test")
        dev_queries, dev_qrels = load_eval_split("nfcorpus", "dev")
        active_test_qrels = {q["_id"]: test_qrels[q["_id"]] for q in test_queries}
        active_dev_qrels = {q["_id"]: dev_qrels[q["_id"]] for q in dev_queries}

        test_g2 = grade2_stats(per_query_rows, k=10)
        ranx_check = cross_validate_with_ranx(per_query_rows)

        # Max absolute diff between CareTrace metrics and ranx
        ranx_map = {
            "precision@1": "precision@1",
            "precision@5": "precision@5",
            "precision@10": "precision@10",
            "recall@5": "recall@5",
            "recall@10": "recall@10",
            "hit_rate@5": "hit_rate@5",
            "hit_rate@10": "hit_rate@10",
            "mrr@10": "mrr@10",
            "ndcg@5": "ndcg_burges@5",
            "ndcg@10": "ndcg_burges@10",
        }
        ranx_diffs = {
            ct_k: round(abs(float(test_metrics[ct_k]) - float(ranx_check[rx_k])), 6)
            for ct_k, rx_k in ranx_map.items()
        }

        # Load dev reference run
        dev_path = REPO_ROOT / "experiments" / f"{FROZEN_CONFIG['dev_reference_run_id']}.json"
        dev_payload = json.loads(dev_path.read_text(encoding="utf-8"))
        dev_metrics = dev_payload["metrics"]
        dev_g2 = grade2_stats(dev_payload["query_results"], k=10)

        # Descriptive dataset characteristics (dev vs test)
        def _split_stats(qs: list[dict], qr: dict[str, dict[str, int]]) -> dict[str, Any]:
            rel_counts = [sum(1 for g in qr[q["_id"]].values() if g > 0) for q in qs]
            q_lens = [len(q["text"].split()) for q in qs]
            g2_total = sum(sum(1 for g in qr[q["_id"]].values() if g >= 2) for q in qs)
            return {
                "query_count": len(qs),
                "avg_relevant_docs_per_query": round(float(np.mean(rel_counts)), 2),
                "median_relevant_docs_per_query": round(float(np.median(rel_counts)), 2),
                "min_relevant_docs": int(np.min(rel_counts)),
                "max_relevant_docs": int(np.max(rel_counts)),
                "total_grade2_pairs": g2_total,
                "avg_query_words": round(float(np.mean(q_lens)), 2),
                "oracle_recall@5": oracle_recall(qr, 5),
                "oracle_recall@10": oracle_recall(qr, 10),
            }

        dev_dist = _split_stats(dev_queries, active_dev_qrels)
        test_dist = _split_stats(test_queries, active_test_qrels)

        # Dev vs Test comparison rows
        compare_keys = [
            ("precision@1", "Precision@1", "quality"),
            ("precision@5", "Precision@5", "quality"),
            ("precision@10", "Precision@10", "quality"),
            ("recall@5", "Recall@5", "quality"),
            ("recall@10", "Recall@10", "quality"),
            ("hit_rate@5", "Hit Rate@5", "quality"),
            ("hit_rate@10", "Hit Rate@10", "quality"),
            ("mrr@10", "MRR@10", "quality"),
            ("ndcg@5", "nDCG@5", "quality"),
            ("ndcg@10", "nDCG@10", "quality"),
            ("grade2_micro_recall@10", "Grade-2 Micro Recall@10", "quality"),
            ("mean_latency_ms", "Mean Latency (ms)", "latency"),
            ("p50_latency_ms", "P50 Latency (ms)", "latency"),
            ("p95_latency_ms", "P95 Latency (ms)", "latency"),
            ("queries_per_second", "Throughput (queries/s)", "throughput"),
        ]
        dev_lookup = dict(dev_metrics)
        dev_lookup["grade2_micro_recall@10"] = dev_g2["grade2_micro_recall_at_k"]
        test_lookup = dict(test_metrics)
        test_lookup["grade2_micro_recall@10"] = test_g2["grade2_micro_recall_at_k"]

        comparison_rows: list[dict[str, Any]] = []
        for key, label, kind in compare_keys:
            d_val = float(dev_lookup[key])
            t_val = float(test_lookup[key])
            abs_diff = round(t_val - d_val, 6)
            rel_pct = round(((t_val - d_val) / d_val) * 100.0, 2) if d_val != 0 else None
            comparison_rows.append(
                {
                    "metric_key": key,
                    "metric_label": label,
                    "kind": kind,
                    "dev_324q": d_val,
                    "test_323q": t_val,
                    "abs_diff_test_minus_dev": abs_diff,
                    "rel_pct_change": rel_pct,
                }
            )

        # Latency breakdown on test
        enc_arr = np.asarray([r["query_encoding_ms"] for r in per_query_rows], dtype=np.float64)
        srch_arr = np.asarray([r["faiss_search_ms"] for r in per_query_rows], dtype=np.float64)

        # Check installed snowballstemmer version safely
        try:
            import importlib.metadata as importlib_meta

            snowball_ver = importlib_meta.version("snowballstemmer")
            ranx_ver = importlib_meta.version("ranx")
        except Exception:
            snowball_ver = "unknown"
            ranx_ver = "unknown"

        # Save structured JSON report (strictly relative paths, no local machine paths)
        reports_dir = REPO_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_json = {
            "report_title": "CareTrace AI - Final Independent Held-Out Test Evaluation",
            "disclaimer": (
                "Educational research prototype evaluating document retrieval on BEIR NFCorpus "
                "(PubMed/NutritionFacts abstracts). Retrieval metrics are NOT clinical accuracy, "
                "medical diagnosis accuracy, or evidence of clinical validation / HIPAA compliance."
            ),
            "executed_at_utc": frozen_at,
            "run_id": eval_run.run_id,
            "dev_reference_run_id": FROZEN_CONFIG["dev_reference_run_id"],
            "frozen_config_hash_sha256": config_hash,
            "frozen_config": FROZEN_CONFIG,
            "checksums": checksums,
            "model_and_library_versions": {
                **dense.model_versions,
                "snowballstemmer": snowball_ver,
                "ranx": ranx_ver,
            },
            "hardware_info": payload["hardware_info"],
            "memory_and_storage": {
                "rss_before_eval_mb": round(rss_before_mb, 2),
                "rss_after_eval_mb": round(rss_after_mb, 2),
                "peak_rss_mb": test_metrics.get("peak_rss_mb"),
                "combined_index_disk_mb": round(disk_bytes / (1024 * 1024), 2),
            },
            "split_characteristics": {
                "dev": dev_dist,
                "test": test_dist,
            },
            "test_metrics": test_metrics,
            "test_grade2_stats": test_g2,
            "dev_grade2_stats": dev_g2,
            "test_timing_breakdown_ms": {
                "mean_query_encoding_ms": round(float(np.mean(enc_arr)), 4),
                "p50_query_encoding_ms": round(float(np.percentile(enc_arr, 50)), 4),
                "p95_query_encoding_ms": round(float(np.percentile(enc_arr, 95)), 4),
                "mean_faiss_search_ms": round(float(np.mean(srch_arr)), 4),
                "p50_faiss_search_ms": round(float(np.percentile(srch_arr, 50)), 4),
                "p95_faiss_search_ms": round(float(np.percentile(srch_arr, 95)), 4),
                "target_p95_under_2000ms_met": bool(test_metrics["p95_latency_ms"] < 2000.0),
            },
            "ranx_cross_validation": {
                "ranx_metrics": ranx_check,
                "max_abs_diff": max(ranx_diffs.values()) if ranx_diffs else 0.0,
                "per_metric_abs_diff": ranx_diffs,
            },
            "dev_vs_test_comparison": comparison_rows,
            "dev_online_p95_reference_ms": 46.8,
            "notes": [
                "Untouched 323-query BEIR NFCorpus test split executed exactly once.",
                "Zero hyperparameter tuning or alternative configuration runs performed on test.",
                "Cross-Encoder reranking remained disabled as approved after Phase 4 dev analysis.",
                "Query encoding & FAISS warm-up used a non-test dummy query prior to timing.",
                "BM25/Dense candidate depths=100, top_k=10; MRR equals MRR@10 over returned top-10.",
                "Dev full-loop P95 in SQLite was 53.4 ms; separate Phase 4 online benchmark recorded 46.8 ms.",
            ],
        }
        (reports_dir / "final_test_evaluation.json").write_text(
            json.dumps(report_json, indent=2), encoding="utf-8"
        )

        # Save CSV comparison
        with (reports_dir / "final_test_evaluation.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "metric_key",
                "metric_label",
                "kind",
                "dev_324q",
                "test_323q",
                "abs_diff_test_minus_dev",
                "rel_pct_change",
            ])
            for r in comparison_rows:
                writer.writerow([
                    r["metric_key"],
                    r["metric_label"],
                    r["kind"],
                    r["dev_324q"],
                    r["test_323q"],
                    r["abs_diff_test_minus_dev"],
                    "" if r["rel_pct_change"] is None else r["rel_pct_change"],
                ])

        # Save Markdown report
        md_lines = [
            "# Final Independent Retrieval Evaluation — BEIR NFCorpus Held-Out Test Split",
            "",
            "> **Research Prototype Notice:** Metrics below evaluate scientific-abstract document retrieval on the public BEIR NFCorpus benchmark (3,633 isolated PubMed/NutritionFacts abstracts). They are **not** medical diagnosis accuracy, clinical validation, or HIPAA compliance.",
            "",
            "## 1. Frozen Configuration (Recorded Before Test Execution)",
            "",
            "| Parameter | Frozen Value |",
            "| --- | --- |",
            f"| Run ID | `{eval_run.run_id}` |",
            f"| Executed (UTC) | `{frozen_at}` |",
            f"| Frozen Config SHA-256 | `{config_hash}` |",
            "| Retrieval Strategy | Hybrid Reciprocal Rank Fusion (equal weight) |",
            f"| BM25 Tokenizer & Variant | `{bm25.tokenizer_name}` / `{bm25.variant}` (`k1={bm25.k1}`, `b={bm25.b}`) |",
            f"| Dense Model | `{dense.model_name}` (sliding window `256/192`, `7,358` vectors) |",
            f"| RRF Parameters | `rrf_k=30`, `bm25_depth=100`, `dense_depth=100`, `weights=(1.0, 1.0)` |",
            "| Cross-Encoder Reranking | **Disabled** (approved after Phase 4 dev analysis) |",
            f"| Top-K Evaluated | `10` (`MRR = MRR@10`) |",
            f"| Test Split | `nfcorpus/test` (`{test_dist['query_count']}` queries, untouched prior to this run) |",
            f"| Test Queries SHA-256 | `{checksums['test_queries_sha256']}` |",
            f"| Test Qrels SHA-256 | `{checksums['test_qrels_sha256']}` |",
            f"| BM25 Index SHA-256 | `{checksums['bm25_index_sha256']}` |",
            f"| FAISS Index SHA-256 | `{checksums['dense_index_faiss_sha256']}` |",
            "",
            "## 2. Held-Out Test Metrics (Single Shot, 323 Queries) vs Development (324 Queries)",
            "",
            "| Metric | Dev (`324q`, `31cfa9`) | Held-Out Test (`323q`) | Abs Diff (Test − Dev) | Rel Change |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for r in comparison_rows:
            rel_str = "—" if r["rel_pct_change"] is None else f"{r['rel_pct_change']:+.2f}%"
            if r["kind"] == "quality":
                md_lines.append(
                    f"| {r['metric_label']} | {r['dev_324q']:.4f} | {r['test_323q']:.4f} | {r['abs_diff_test_minus_dev']:+.4f} | {rel_str} |"
                )
            else:
                md_lines.append(
                    f"| {r['metric_label']} | {r['dev_324q']:.2f} | {r['test_323q']:.2f} | {r['abs_diff_test_minus_dev']:+.2f} | {rel_str} |"
                )

        md_lines.extend([
            "",
            f"- **Top-5 failures (no relevant doc in top 5):** `{test_metrics['failure_count_total']}` / `{test_dist['query_count']}` (`{test_metrics['failure_count_total']/test_dist['query_count']*100:.1f}%`; dev: `115 / 324 = 35.5%`)",
            f"- **No relevant doc in top 10:** `{test_metrics['no_relevant_in_top_10']}` / `{test_dist['query_count']}` (dev: `91 / 324`)",
            f"- **Relevant doc ranked 6–10:** `{test_metrics['ranked_too_low_6_to_10']}` / `{test_dist['query_count']}` (dev: `24 / 324`)",
            f"- **Zero-hit queries:** `{test_metrics['zero_hit_queries']}` (dev: `0`)",
            f"- **Grade-2 hits@10:** `{test_g2['grade2_hits_at_k']}` / `{test_g2['total_grade2_docs']}` (`micro R@10 = {test_g2['grade2_micro_recall_at_k']:.4f}`, `macro R@10 = {test_g2['grade2_macro_recall_at_k']:.4f}` across `{test_g2['queries_with_grade2']}` queries with grade-2 judgments)",
            f"- **Latency target (< 2000 ms P95):** `{'MET' if test_metrics['p95_latency_ms'] < 2000 else 'NOT MET'}` (test P95 = `{test_metrics['p95_latency_ms']:.2f} ms`, mean query encoding = `{float(np.mean(enc_arr)):.2f} ms`, mean FAISS search = `{float(np.mean(srch_arr)):.2f} ms`)",
            f"- **Note on Dev P95 reference:** In-run evaluator dev P95 was `53.44 ms` (`run_20261228_100705_31cfa9`); the separate Phase 4 steady-state online `top_k=10` latency benchmark recorded `46.8 ms`.",
            "",
            "## 3. Split Characteristics Explaining Generalization",
            "",
            "| Characteristic | Dev (`324q`) | Held-Out Test (`323q`) |",
            "| --- | ---: | ---: |",
            f"| Avg relevant docs / query | {dev_dist['avg_relevant_docs_per_query']} | {test_dist['avg_relevant_docs_per_query']} |",
            f"| Median relevant docs / query | {dev_dist['median_relevant_docs_per_query']} | {test_dist['median_relevant_docs_per_query']} |",
            f"| Min / Max relevant docs | {dev_dist['min_relevant_docs']} / {dev_dist['max_relevant_docs']} | {test_dist['min_relevant_docs']} / {test_dist['max_relevant_docs']} |",
            f"| Total grade-2 pairs | {dev_dist['total_grade2_pairs']} | {test_dist['total_grade2_pairs']} |",
            f"| Avg query length (words) | {dev_dist['avg_query_words']} | {test_dist['avg_query_words']} |",
            f"| Oracle Recall@5 ceiling | {dev_dist['oracle_recall@5']:.4f} | {test_dist['oracle_recall@5']:.4f} |",
            f"| Oracle Recall@10 ceiling | {dev_dist['oracle_recall@10']:.4f} | {test_dist['oracle_recall@10']:.4f} |",
            "",
            "## 4. Metric Cross-Validation (`ranx` Burges nDCG)",
            "",
            f"- Max absolute discrepancy across all 10 checked metrics: **`{max(ranx_diffs.values()):.6f}`**",
            "- Gain convention: exponential Burges gain `(2^rel - 1) / log2(rank + 1)` matching BEIR / `trec_eval` / `ranx` `ndcg_burges@K`.",
            "",
            "## 5. Runtime, Memory & Disk Footprint",
            "",
            f"- Hardware: `{payload['hardware_info']['os']}`, `{payload['hardware_info']['cpu_count_logical']}` logical cores, `{payload['hardware_info']['ram_total_gb']} GB` RAM, Python `{payload['hardware_info']['python_version']}`",
            f"- RSS before / after eval: `{rss_before_mb:.1f} MB` / `{rss_after_mb:.1f} MB` (peak RSS: `{test_metrics.get('peak_rss_mb', 'n/a')} MB`)",
            f"- Combined isolated index disk size (BM25 pickle + FAISS dir): `{disk_bytes / (1024 * 1024):.2f} MB`",
            f"- Wall runtime for 323 queries: `{payload['runtime_seconds']:.2f} s` (`{test_metrics['queries_per_second']:.2f}` queries/s)",
            "",
            "## 6. Governance Statement",
            "",
            "- This test split was **never** read during Phases 1–9 hyperparameter selection, tokenizer design, RRF tuning, or model selection.",
            "- Exactly one evaluation run was executed against the frozen configuration above.",
            "- No parameter adjustments or alternative system evaluations were performed after observing these test scores.",
        ])
        (reports_dir / "final_test_evaluation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        print("\n=== FINAL TEST EVALUATION COMPLETE ===")
        print(f"Run ID: {eval_run.run_id}")
        print(f"nDCG@5={test_metrics['ndcg@5']:.4f} | nDCG@10={test_metrics['ndcg@10']:.4f} | MRR@10={test_metrics['mrr@10']:.4f}")
        print(f"P@1={test_metrics['precision@1']:.4f} | P@5={test_metrics['precision@5']:.4f} | P@10={test_metrics['precision@10']:.4f}")
        print(f"R@5={test_metrics['recall@5']:.4f} | R@10={test_metrics['recall@10']:.4f} | HR@5={test_metrics['hit_rate@5']:.4f} | HR@10={test_metrics['hit_rate@10']:.4f}")
        print(f"Latency: mean={test_metrics['mean_latency_ms']:.2f}ms | P50={test_metrics['p50_latency_ms']:.2f}ms | P95={test_metrics['p95_latency_ms']:.2f}ms")
        print(f"Top-5 fails={test_metrics['failure_count_total']}/323 | Top-10 fails={test_metrics['no_relevant_in_top_10']}/323 | Zero hits={test_metrics['zero_hit_queries']}")
        print(f"Grade-2 micro R@10={test_g2['grade2_micro_recall_at_k']:.4f} ({test_g2['grade2_hits_at_k']}/{test_g2['total_grade2_docs']})")
        print(f"ranx max abs diff: {max(ranx_diffs.values()):.6f}")
        print(f"Reports written: reports/final_test_evaluation.{{json,csv,md}}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
