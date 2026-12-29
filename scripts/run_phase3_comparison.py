"""Phase 3 Controlled Experiment: Isolated BM25 vs Dense FAISS (all-MiniLM-L6-v2).

1. Preserves Phase 2 global run (run_20261228_090232_fc8b86).
2. Builds an ISOLATED NFCorpus-only BM25 index (3,633 docs, 0 synthetic chunks),
   evaluates with full-ranking MRR + MRR@10, and compares against Phase 2 global BM25.
3. Cross-validates evaluation metrics with `ranx` (if installed) using matching
   exponential gain nDCG and binary MRR/Recall/Precision conventions.
4. Builds an ISOLATED NFCorpus-only DenseRetriever (all-MiniLM-L6-v2, CPU,
   normalized embeddings, FAISS IndexFlatIP, sliding window overflow handling).
5. Warms up Dense encoder + FAISS, records separate encoding vs search latency,
   index disk usage, and peak process RSS memory.
6. Produces query-level regression analysis and saves JSON, CSV, and Markdown reports.

Test split (`nfcorpus/test`) remains completely untouched.

Usage:
    python scripts/run_phase3_comparison.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.logging_utils import configure_logging  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.evaluation.metrics import evaluate_query  # noqa: E402
from app.evaluation.runner import load_eval_split, run_retriever_evaluation  # noqa: E402
from app.models.entities import Document, DocumentPage  # noqa: E402
from app.retrieval.bm25 import BM25Retriever, ChunkRecord, build_bm25_from_db  # noqa: E402
from app.retrieval.dense import DEFAULT_EMBEDDING_MODEL, DenseRetriever  # noqa: E402

TARGET_QUERIES = [
    "Dr. David Spence",
    "Dr. Walter Kempner",
    "dulse",
    "fennel",
    "Prozac",
    "quercitin",
    "endocannabinoids",
]


def snippet(text: str, n: int = 220) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= n else clean[: n - 3] + "..."


def cross_validate_with_ranx(payload: dict) -> dict:
    try:
        import ranx
    except ImportError:
        return {"ranx_available": False, "note": "ranx not installed"}

    qrels_dict = {}
    run_dict = {}
    for row in payload["query_results"]:
        qid = row["query_id"]
        qrels_dict[qid] = {did: int(g) for did, g in row["expected_doc_ids"].items()}
        # Use strictly decreasing synthetic scores matching top-10 ranked order for top-10 checks
        ret_ids = row["retrieved_doc_ids"]
        ret_scores = row["retrieved_scores"]
        # Ensure strict tie-breaking stability using slight epsilon when equal scores occur
        run_dict[qid] = {
            did: float(sc) if sc > 0 else float(1e-6 * (len(ret_ids) - i))
            for i, (did, sc) in enumerate(zip(ret_ids, ret_scores))
        }
        if not run_dict[qid]:
            run_dict[qid] = {"__EMPTY_DUMMY__": 0.0}

    rx_qrels = ranx.Qrels(qrels_dict)
    rx_run = ranx.Run(run_dict)
    # Match BEIR / trec_eval exponential gain convention: `ndcg_burges@10` in ranx.
    rx_metrics = ranx.evaluate(
        rx_qrels,
        rx_run,
        ["precision@1", "precision@5", "recall@5", "recall@10", "hit_rate@5", "hit_rate@10", "mrr@10", "ndcg_burges@10"],
    )
    ours = payload["metrics"]
    diffs = {}
    for rx_key, rx_val in rx_metrics.items():
        our_key = "ndcg@10" if rx_key == "ndcg_burges@10" else rx_key
        our_val = float(ours.get(our_key, 0.0))
        diffs[f"{our_key} (ranx:{rx_key})"] = {
            "ours": round(our_val, 6),
            "ranx": round(float(rx_val), 6),
            "abs_diff": round(abs(our_val - float(rx_val)), 6),
        }
    max_diff = max(d["abs_diff"] for d in diffs.values())
    return {
        "ranx_available": True,
        "ranx_version": getattr(ranx, "__version__", "unknown"),
        "max_abs_diff": max_diff,
        "comparisons": diffs,
    }


def load_nfcorpus_records(db) -> tuple[list[ChunkRecord], dict[str, str], dict[str, str]]:
    docs = (
        db.execute(
            select(Document)
            .where(Document.collection_id == "nfcorpus", Document.status == "indexed")
            .order_by(Document.id)
        )
        .scalars()
        .all()
    )
    pages = (
        db.execute(
            select(DocumentPage.document_id, DocumentPage.normalized_text)
            .join(Document, DocumentPage.document_id == Document.id)
            .where(Document.collection_id == "nfcorpus")
        )
        .all()
    )
    text_by_doc = {did: txt for did, txt in pages}
    title_by_doc = {d.id: d.title for d in docs}
    records = [
        ChunkRecord(
            chunk_id=f"{d.id}::full_document::0",
            document_id=d.id,
            document_name=d.filename,
            title=d.title or d.id,
            page_number=1,
            text=text_by_doc.get(d.id, ""),
            source_type=d.source_type,
            collection_id=d.collection_id,
            patient_scope=None,
        )
        for d in docs
    ]
    return records, title_by_doc, text_by_doc


def _rank_num(r: int | None, ceiling: int = 99999) -> int:
    return r if r is not None else ceiling


def main() -> int:
    configure_logging("INFO")
    settings = get_settings()
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024**2)

    # Load preserved Phase 2 global baseline JSON for delta verification
    p2_path = Path(settings.experiments_dir) / "run_20261228_090232_fc8b86.json"
    p2_global = json.loads(p2_path.read_text(encoding="utf-8")) if p2_path.exists() else None

    with SessionLocal() as db:
        records, titles, texts = load_nfcorpus_records(db)
        print(f"[corpus] Loaded {len(records)} isolated NFCorpus documents (0 synthetic chunks).")

        # --- Step 1: Isolated BM25 baseline ---
        bm25_iso = BM25Retriever(k1=1.5, b=0.75, variant="okapi")
        bm25_iso.build(records)
        bm25_path = Path(settings.index_dir) / "bm25_nfcorpus_only.pkl"
        bm25_iso.save(bm25_path)
        bm25_disk_bytes = bm25_path.stat().st_size
        rss_after_bm25_mb = proc.memory_info().rss / (1024**2)

        # Warm-up BM25
        _ = bm25_iso.search("warmup dietary cholesterol", top_k=10, collection_id="nfcorpus")

        bm25_run, bm25_payload = run_retriever_evaluation(
            db=db,
            retriever=bm25_iso,
            strategy_name="bm25",
            model_version="rank-bm25 BM25Okapi (isolated)",
            chunking_strategy="full_document",
            chunk_config={"strategy": "full_document", "mode": "title_plus_abstract"},
            retrieval_config={
                "strategy": "bm25",
                "variant": "okapi",
                "tokenizer": bm25_iso.tokenizer_name,
                "k1": 1.5,
                "b": 0.75,
                "top_k": 10,
                "collection_id": "nfcorpus",
                "isolated_corpus": True,
                "deduplicate_by_document": True,
                "full_ranking_for_mrr": True,
                "warmup_performed": True,
            },
            dataset_name="nfcorpus",
            split_name="dev",
            collection_id="nfcorpus",
            top_k=10,
            full_ranking_for_mrr=True,
            run_name="BM25 Baseline v0.2 (Isolated NFCorpus dev, full MRR)",
            notes=(
                "Isolated NFCorpus-only index (3,633 docs, 0 synthetic chunks) to eliminate "
                "document-frequency contamination from Phase 2 global run. Evaluates full-ranking MRR "
                "separately from MRR@10. Test split locked."
            ),
            disk_usage_bytes=bm25_disk_bytes,
            peak_rss_mb=rss_after_bm25_mb,
        )
        print(f"[bm25-isolated] Run ID: {bm25_run.run_id} | MRR={bm25_payload['metrics']['mrr']} vs MRR@10={bm25_payload['metrics']['mrr@10']}")

        # Cross-validate BM25 metrics with ranx
        ranx_check = cross_validate_with_ranx(bm25_payload)
        print(f"[ranx-check] {json.dumps(ranx_check, indent=2)}")

        # Compare Phase 2 global vs Phase 3 isolated BM25
        p2_vs_iso = {}
        if p2_global:
            changed_top10_queries = []
            p2_map = {q["query_id"]: q for q in p2_global["query_results"]}
            for row in bm25_payload["query_results"]:
                qid = row["query_id"]
                old_ids = p2_map[qid]["retrieved_doc_ids"]
                new_ids = row["retrieved_doc_ids"]
                if old_ids != new_ids:
                    changed_top10_queries.append({
                        "query_id": qid,
                        "query_text": row["query_text"],
                        "old_top3": old_ids[:3],
                        "new_top3": new_ids[:3],
                    })
            p2_vs_iso = {
                "global_run_id": p2_global["run_id"],
                "isolated_run_id": bm25_run.run_id,
                "changed_top10_order_count": len(changed_top10_queries),
                "changed_top10_examples": changed_top10_queries[:10],
                "metric_deltas": {
                    k: round(bm25_payload["metrics"][k] - p2_global["metrics"][k], 6)
                    for k in ("precision@1", "precision@5", "recall@5", "recall@10", "hit_rate@5", "hit_rate@10", "mrr", "mrr@10", "ndcg@10")
                },
            }

        # --- Step 2: Isolated Dense FAISS Retrieval ---
        dense_dir = Path(settings.index_dir) / "dense_nfcorpus_minilm_l6_v2_sw"
        dense = DenseRetriever(
            model_name=DEFAULT_EMBEDDING_MODEL,
            batch_size=32,
            overflow_strategy="sliding_window",
            window_stride=192,
            device="cpu",
        )
        t_build = time.perf_counter()
        dense.build(records, cache_dir=dense_dir)
        build_wall_ms = (time.perf_counter() - t_build) * 1000.0
        dense_disk_bytes = DenseRetriever.disk_usage_bytes(dense_dir)

        # Warm-up encoder + FAISS before timing queries!
        dense.warmup("warmup query about dietary fiber and cardiovascular health")
        rss_after_dense_mb = proc.memory_info().rss / (1024**2)

        token_report_dict = asdict(dense.token_report) if dense.token_report else {}
        print(f"[dense-tokens] {json.dumps(token_report_dict, indent=2)}")

        dense_run, dense_payload = run_retriever_evaluation(
            db=db,
            retriever=dense,
            strategy_name="dense",
            model_version=f"{DEFAULT_EMBEDDING_MODEL} (FAISS IndexFlatIP)",
            chunking_strategy="sliding_window_token",
            chunk_config={
                "strategy": "sliding_window",
                "max_seq_length": dense.max_seq_length,
                "window_stride": dense.window_stride,
                "total_indexed_windows": token_report_dict.get("total_indexed_windows", len(dense.records)),
                "exceeding_count": token_report_dict.get("exceeding_count", 0),
                "exceeding_pct": token_report_dict.get("exceeding_pct", 0.0),
            },
            retrieval_config={
                "strategy": "dense",
                "model_name": DEFAULT_EMBEDDING_MODEL,
                "model_versions": dense.model_versions,
                "similarity": "cosine_via_normalized_inner_product",
                "faiss_index": "IndexFlatIP",
                "batch_size": dense.batch_size,
                "device": "cpu",
                "top_k": 10,
                "collection_id": "nfcorpus",
                "isolated_corpus": True,
                "deduplicate_by_document": True,
                "full_ranking_for_mrr": True,
                "warmup_performed": True,
            },
            dataset_name="nfcorpus",
            split_name="dev",
            collection_id="nfcorpus",
            top_k=10,
            full_ranking_for_mrr=True,
            run_name="Dense FAISS all-MiniLM-L6-v2 (Isolated NFCorpus dev)",
            notes=(
                "CPU-only all-MiniLM-L6-v2 with normalized float32 embeddings and FAISS IndexFlatIP. "
                "Sliding-window chunking prevents silent truncation beyond 256 WordPiece tokens; "
                "document-level MaxSim pooling via deduplication. Warm-up performed before timing."
            ),
            disk_usage_bytes=dense_disk_bytes,
            peak_rss_mb=rss_after_dense_mb,
        )
        rss_end_mb = proc.memory_info().rss / (1024**2)
        dense_payload["metrics"]["peak_rss_mb"] = round(max(rss_after_dense_mb, rss_end_mb), 2)
        dense_payload["metrics"]["process_rss_delta_from_start_mb"] = round(max(rss_after_dense_mb, rss_end_mb) - rss_start_mb, 2)
        print(f"[dense] Run ID: {dense_run.run_id} | MRR@10={dense_payload['metrics']['mrr@10']} | nDCG@10={dense_payload['metrics']['ndcg@10']}")

    # --- Step 3: Query-level regression analysis ---
    bm_map = {q["query_id"]: q for q in bm25_payload["query_results"]}
    dn_map = {q["query_id"]: q for q in dense_payload["query_results"]}

    recovered_top5 = []   # BM25 failed (>5), Dense succeeded (<=5)
    regressed_top5 = []   # BM25 succeeded (<=5), Dense failed (>5)
    both_succeed = []
    both_fail = []
    rank_improved = 0
    rank_worsened = 0
    rank_tied = 0
    zero_hit_recovered = 0

    for qid in sorted(bm_map.keys()):
        b = bm_map[qid]
        d = dn_map[qid]
        b_fail = b["failure_category"] is not None
        d_fail = d["failure_category"] is not None
        b_rank = b["first_relevant_rank"]
        d_rank = d["first_relevant_rank"]

        if not b["retrieved_doc_ids"] and d["retrieved_doc_ids"] and not d_fail:
            zero_hit_recovered += 1

        if _rank_num(d_rank) < _rank_num(b_rank):
            rank_improved += 1
        elif _rank_num(d_rank) > _rank_num(b_rank):
            rank_worsened += 1
        else:
            rank_tied += 1

        entry = {
            "query_id": qid,
            "query_text": b["query_text"],
            "bm25_first_rank": b_rank,
            "dense_first_rank": d_rank,
            "bm25_ndcg10": b["per_query_metrics"]["ndcg@10"],
            "dense_ndcg10": d["per_query_metrics"]["ndcg@10"],
            "bm25_top1": b["retrieved_doc_ids"][0] if b["retrieved_doc_ids"] else None,
            "bm25_top1_title": titles.get(b["retrieved_doc_ids"][0], "") if b["retrieved_doc_ids"] else "",
            "bm25_top1_passage": snippet(texts.get(b["retrieved_doc_ids"][0], ""), 200) if b["retrieved_doc_ids"] else "",
            "bm25_top1_rel": b["expected_doc_ids"].get(b["retrieved_doc_ids"][0], 0) if b["retrieved_doc_ids"] else 0,
            "dense_top1": d["retrieved_doc_ids"][0] if d["retrieved_doc_ids"] else None,
            "dense_top1_title": titles.get(d["retrieved_doc_ids"][0], "") if d["retrieved_doc_ids"] else "",
            "dense_top1_passage": snippet(texts.get(d["retrieved_doc_ids"][0], ""), 200) if d["retrieved_doc_ids"] else "",
            "dense_top1_rel": d["expected_doc_ids"].get(d["retrieved_doc_ids"][0], 0) if d["retrieved_doc_ids"] else 0,
            "expected_sample": [
                f"{did} (g={g}): {titles.get(did, '')[:60]}"
                for did, g in sorted(b["expected_doc_ids"].items(), key=lambda x: (-x[1], x[0]))[:2]
            ],
        }
        if b_fail and not d_fail:
            recovered_top5.append(entry)
        elif not b_fail and d_fail:
            regressed_top5.append(entry)
        elif not b_fail and not d_fail:
            both_succeed.append(entry)
        else:
            both_fail.append(entry)

    # Sort examples so biggest swings appear first
    recovered_top5.sort(key=lambda x: (_rank_num(x["dense_first_rank"]) - _rank_num(x["bm25_first_rank"])))
    regressed_top5.sort(key=lambda x: (_rank_num(x["bm25_first_rank"]) - _rank_num(x["dense_first_rank"])))

    # Specific status of the 7 user-requested queries
    target_comparison = []
    for tq in TARGET_QUERIES:
        for qid, b in bm_map.items():
            if b["query_text"].strip().lower() == tq.lower():
                d = dn_map[qid]
                target_comparison.append({
                    "query_id": qid,
                    "query_text": b["query_text"],
                    "bm25_first_rank": b["first_relevant_rank"],
                    "dense_first_rank": d["first_relevant_rank"],
                    "bm25_ndcg10": b["per_query_metrics"]["ndcg@10"],
                    "dense_ndcg10": d["per_query_metrics"]["ndcg@10"],
                    "bm25_top3": [(did, titles.get(did, "")[:55], b["expected_doc_ids"].get(did, 0)) for did in b["retrieved_doc_ids"][:3]],
                    "dense_top3": [(did, titles.get(did, "")[:55], d["expected_doc_ids"].get(did, 0)) for did in d["retrieved_doc_ids"][:3]],
                })
                break

    comparison = {
        "bm25_isolated_run_id": bm25_run.run_id,
        "dense_run_id": dense_run.run_id,
        "dataset": "BEIR NFCorpus dev (324 queries, 3,633 isolated docs; test locked)",
        "ranx_validation": ranx_check,
        "phase2_global_vs_isolated_bm25": p2_vs_iso,
        "dense_token_length_report": token_report_dict,
        "dense_model_versions": dense.model_versions,
        "timing_methodology": (
            "Each retriever was warmed up with 1 query before benchmarking. "
            "Dense latency separates SentenceTransformer CPU query encoding from FAISS IndexFlatIP search. "
            "Full-corpus depth (3,633 docs) was retrieved per query so MRR reflects complete ranking, "
            "distinct from MRR@10."
        ),
        "metrics_comparison": {
            "bm25_isolated": bm25_payload["metrics"],
            "dense_minilm": dense_payload["metrics"],
            "bm25_indexing_time_ms": round(bm25_iso.indexing_time_ms, 2),
            "dense_indexing_time_ms": round(build_wall_ms, 2),
            "bm25_disk_mb": round(bm25_disk_bytes / (1024**2), 2),
            "dense_disk_mb": round(dense_disk_bytes / (1024**2), 2),
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_after_bm25_mb": round(rss_after_bm25_mb, 2),
            "rss_after_dense_mb": round(max(rss_after_dense_mb, rss_end_mb), 2),
        },
        "query_level_summary": {
            "total_queries": len(bm_map),
            "recovered_failed_to_top5": len(recovered_top5),
            "regressed_top5_to_failed": len(regressed_top5),
            "both_succeed_top5": len(both_succeed),
            "both_fail_top5": len(both_fail),
            "zero_hit_bm25_recovered_to_top5": zero_hit_recovered,
            "first_rank_improved_dense": rank_improved,
            "first_rank_worsened_dense": rank_worsened,
            "first_rank_tied": rank_tied,
        },
        "target_7_queries": target_comparison,
        "examples": {
            "dense_wins_bm25_fails": recovered_top5[:6],
            "bm25_wins_dense_fails": regressed_top5[:6],
            "both_fail": both_fail[:5],
            "both_succeed": both_succeed[:4],
        },
    }

    rep_dir = Path(settings.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    json_out = rep_dir / "phase3_bm25_vs_dense.json"
    json_out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # Save side-by-side CSV summary
    csv_out = rep_dir / "phase3_bm25_vs_dense.csv"
    bm = bm25_payload["metrics"]
    dm = dense_payload["metrics"]
    metric_keys = [
        "precision@1", "precision@5", "recall@5", "recall@10",
        "hit_rate@5", "hit_rate@10", "mrr", "mrr@10", "ndcg@5", "ndcg@10",
        "zero_hit_queries", "failure_count_total", "no_relevant_in_top_10",
        "ranked_too_low_6_to_10", "mean_latency_ms", "p50_latency_ms", "p95_latency_ms",
        "queries_per_second",
    ]
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "bm25_isolated", "dense_all_minilm_l6_v2", "delta_dense_minus_bm25"])
        for k in metric_keys:
            bv = bm.get(k, "")
            dv = dm.get(k, "")
            delta = round(float(dv) - float(bv), 6) if isinstance(bv, (int, float)) and isinstance(dv, (int, float)) else ""
            w.writerow([k, bv, dv, delta])
        w.writerow(["mean_query_encoding_ms", 0.0, dm.get("mean_query_encoding_ms"), dm.get("mean_query_encoding_ms")])
        w.writerow(["mean_faiss_search_ms", "", dm.get("mean_faiss_search_ms"), ""])
        w.writerow(["indexing_time_ms", round(bm25_iso.indexing_time_ms, 2), round(build_wall_ms, 2), round(build_wall_ms - bm25_iso.indexing_time_ms, 2)])
        w.writerow(["index_disk_mb", round(bm25_disk_bytes / (1024**2), 2), round(dense_disk_bytes / (1024**2), 2), round((dense_disk_bytes - bm25_disk_bytes) / (1024**2), 2)])
        w.writerow(["process_rss_mb", round(rss_after_bm25_mb, 2), round(max(rss_after_dense_mb, rss_end_mb), 2), round(max(rss_after_dense_mb, rss_end_mb) - rss_after_bm25_mb, 2)])

    # Save rich Markdown report
    md_lines = [
        "# Phase 3 Comparison Report: Isolated BM25 vs Dense FAISS (`all-MiniLM-L6-v2`)",
        "",
        f"- **Isolated BM25 Run ID:** `{bm25_run.run_id}` (3,633 NFCorpus docs, 0 synthetic chunks)",
        f"- **Dense Run ID:** `{dense_run.run_id}` (`{DEFAULT_EMBEDDING_MODEL}`, CPU, FAISS `IndexFlatIP`, sliding window)",
        "- **Evaluation Split:** NFCorpus `dev` (324 queries; `test` split locked and untouched)",
        "",
        "## 1. Aggregate Metric Comparison",
        "",
        "| Metric | BM25 (Isolated) | Dense (`all-MiniLM-L6-v2`) | Delta (Dense - BM25) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k in metric_keys:
        bv = bm.get(k, 0)
        dv = dm.get(k, 0)
        delta = dv - bv
        md_lines.append(f"| `{k}` | {bv} | {dv} | {delta:+.6f} |" if isinstance(delta, float) else f"| `{k}` | {bv} | {dv} | {delta:+d} |")
    md_lines.extend([
        f"| `mean_query_encoding_ms` | N/A | {dm.get('mean_query_encoding_ms')} | — |",
        f"| `mean_faiss_search_ms` | N/A | {dm.get('mean_faiss_search_ms')} | — |",
        f"| `indexing_time_ms` | {bm25_iso.indexing_time_ms:.2f} | {build_wall_ms:.2f} | {build_wall_ms - bm25_iso.indexing_time_ms:+.2f} |",
        f"| `index_disk_mb` | {bm25_disk_bytes/(1024**2):.2f} | {dense_disk_bytes/(1024**2):.2f} | {(dense_disk_bytes-bm25_disk_bytes)/(1024**2):+.2f} |",
        f"| `process_rss_mb` | {rss_after_bm25_mb:.2f} | {max(rss_after_dense_mb, rss_end_mb):.2f} | {max(rss_after_dense_mb, rss_end_mb)-rss_after_bm25_mb:+.2f} |",
        "",
        "## 2. Token Length Check (`all-MiniLM-L6-v2`)",
        f"- `max_seq_length`: **{token_report_dict.get('max_seq_length')}** WordPiece tokens",
        f"- Documents exceeding usable limit (254 tokens): **{token_report_dict.get('exceeding_count')} / {token_report_dict.get('total_documents')} ({token_report_dict.get('exceeding_pct')}%)**",
        f"- Mean / P95 / Max tokens: **{token_report_dict.get('mean_doc_tokens')} / {token_report_dict.get('p95_doc_tokens')} / {token_report_dict.get('max_doc_tokens')}**",
        f"- Overflow strategy: `sliding_window` (stride `{dense.window_stride}`) → **{token_report_dict.get('total_indexed_windows')}** indexed vectors (no silent truncation).",
        "",
        "## 3. Query-Level Transitions",
        f"- Recovered (BM25 fail → Dense top-5 hit): **{len(recovered_top5)}**",
        f"- Regressed (BM25 top-5 hit → Dense fail): **{len(regressed_top5)}**",
        f"- Both succeed (top-5): **{len(both_succeed)}** | Both fail (top-5): **{len(both_fail)}**",
        f"- BM25 zero-hit queries recovered to top-5: **{zero_hit_recovered}**",
        f"- First relevant rank: Dense better **{rank_improved}** | Dense worse **{rank_worsened}** | Tied **{rank_tied}**",
        "",
        "## 4. Target 7 Queries Side-by-Side",
        "",
        "| Query | BM25 1st Rank | Dense 1st Rank | BM25 nDCG@10 | Dense nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for tc in target_comparison:
        md_lines.append(
            f"| `{tc['query_text']}` (`{tc['query_id']}`) | {tc['bm25_first_rank']} | {tc['dense_first_rank']} | "
            f"{tc['bm25_ndcg10']:.4f} | {tc['dense_ndcg10']:.4f} |"
        )
    md_lines.append("")

    for group_title, items in [
        ("5a. Dense Succeeds, BM25 Fails (Top 6 swings)", recovered_top5[:6]),
        ("5b. BM25 Succeeds, Dense Fails (Top 6 regressions)", regressed_top5[:6]),
        ("5c. Both Fail (Sample 5)", both_fail[:5]),
        ("5d. Both Succeed (Sample 4)", both_succeed[:4]),
    ]:
        md_lines.append(f"### {group_title}")
        for it in items:
            md_lines.extend([
                f"- **`{it['query_id']}` — {it['query_text']}** (BM25 rank `{it['bm25_first_rank']}`, Dense rank `{it['dense_first_rank']}`, nDCG@10 `{it['bm25_ndcg10']:.3f}` → `{it['dense_ndcg10']:.3f}`)",
                f"  - Expected sample: {'; '.join(it['expected_sample'])}",
                f"  - BM25 #1 (`rel={it['bm25_top1_rel']}`): `{it['bm25_top1']}` **{it['bm25_top1_title']}** — {it['bm25_top1_passage']}",
                f"  - Dense #1 (`rel={it['dense_top1_rel']}`): `{it['dense_top1']}` **{it['dense_top1_title']}** — {it['dense_top1_passage']}",
            ])
        md_lines.append("")

    md_out = rep_dir / "phase3_bm25_vs_dense.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\n[saved] {json_out}")
    print(f"[saved] {csv_out}")
    print(f"[saved] {md_out}")
    print("\n=== SUMMARY ===")
    print(f"P2 Global vs Iso BM25 changed top-10 queries: {p2_vs_iso.get('changed_top10_order_count')}")
    print(f"Recovered (BM25 fail -> Dense hit@5): {len(recovered_top5)}")
    print(f"Regressed (BM25 hit@5 -> Dense fail): {len(regressed_top5)}")
    print(f"BM25 nDCG@10={bm['ndcg@10']:.4f} | Dense nDCG@10={dm['ndcg@10']:.4f}")
    print(f"BM25 MRR={bm['mrr']:.4f} (MRR@10={bm['mrr@10']:.4f}) | Dense MRR={dm['mrr']:.4f} (MRR@10={dm['mrr@10']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
