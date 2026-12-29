"""Evaluation runner that persists real benchmark runs to SQLite, JSON, and CSV."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psutil
from sqlalchemy.orm import Session

from app.core.config import REPO_ROOT, get_settings
from app.evaluation.metrics import (
    aggregate_evaluation,
    classify_baseline_failure,
    evaluate_query,
)
from app.models.entities import EvaluationQueryResult, EvaluationRun
from app.retrieval.bm25 import BM25Retriever


def _git_commit_short() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _hardware_info() -> dict:
    mem = psutil.virtual_memory()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb_at_run": round(mem.available / (1024**3), 2),
        "python_version": platform.python_version(),
    }


def load_eval_split(dataset_name: str, split_name: str) -> tuple[list[dict], dict[str, dict[str, int]]]:
    eval_dir = REPO_ROOT / "data" / "evaluation"
    queries_path = eval_dir / f"{dataset_name}_{split_name}_queries.jsonl"
    qrels_path = eval_dir / f"{dataset_name}_{split_name}_qrels.tsv"
    if not queries_path.exists() or not qrels_path.exists():
        raise FileNotFoundError(
            f"Missing evaluation split files for {dataset_name}/{split_name}: "
            f"{queries_path} and {qrels_path}. Run scripts/download_nfcorpus.py first."
        )

    queries: list[dict] = []
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qrels.setdefault(row[0].strip(), {})[row[1].strip()] = int(row[2].strip())

    # Only keep queries that actually have positive relevance judgments
    valid_queries = [q for q in queries if any(v > 0 for v in qrels.get(q["_id"], {}).values())]
    return valid_queries, qrels


def run_retriever_evaluation(
    db: Session,
    retriever,
    strategy_name: str,
    model_version: str,
    chunking_strategy: str,
    chunk_config: dict,
    retrieval_config: dict,
    dataset_name: str = "nfcorpus",
    split_name: str = "dev",
    collection_id: str = "nfcorpus",
    top_k: int = 10,
    full_ranking_for_mrr: bool = True,
    run_name: str | None = None,
    notes: str = "",
    disk_usage_bytes: int | None = None,
    peak_rss_mb: float | None = None,
) -> tuple[EvaluationRun, dict]:
    """Generic controlled evaluator ensuring identical corpus, splits, and full-ranking MRR."""
    settings = get_settings()
    queries, qrels = load_eval_split(dataset_name, split_name)
    unique_docs = len({r.document_id for r in retriever.records if r.collection_id == collection_id})

    ts = datetime.now(timezone.utc)
    run_id = f"run_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    label = run_name or f"{strategy_name} ({dataset_name} {split_name})"

    eval_depth = unique_docs if full_ranking_for_mrr else top_k

    per_query_rows: list[dict] = []
    per_query_metrics_list: list[dict[str, float]] = []
    latencies_ms: list[float] = []
    encode_latencies_ms: list[float] = []
    search_latencies_ms: list[float] = []
    zero_hit_queries = 0

    wall_start = time.perf_counter()
    for q in queries:
        qid = q["_id"]
        qtext = q["text"]
        qrel = qrels[qid]
        execution = retriever.search(
            qtext,
            top_k=eval_depth,
            collection_id=collection_id,
            patient_scope=None,
            deduplicate_by_document=True,
        )
        all_ids = [h.document_id for h in execution.hits]
        top_ids = all_ids[:top_k]
        top_scores = [
            float(getattr(h, "score", getattr(h, "rrf_score", getattr(h, "rerank_score", 0.0))))
            for h in execution.hits[:top_k]
        ]
        if not top_ids:
            zero_hit_queries += 1

        # Compute full-ranking MRR over all_ids, and @K metrics over top prefix
        metrics = evaluate_query(all_ids, qrel)
        # First relevant rank over full corpus ranking
        rel_set = {d for d, g in qrel.items() if g > 0}
        first_rel_rank = next((i for i, d in enumerate(all_ids, start=1) if d in rel_set), None)
        failure_cat = classify_baseline_failure(top_ids, qrel)

        per_query_metrics_list.append(metrics)
        latencies_ms.append(execution.retrieval_latency_ms)
        if hasattr(execution, "query_encoding_ms"):
            encode_latencies_ms.append(execution.query_encoding_ms)
            search_latencies_ms.append(execution.faiss_search_ms)

        per_query_rows.append(
            {
                "query_id": qid,
                "query_text": qtext,
                "expected_doc_ids": qrel,
                "retrieved_doc_ids": top_ids,
                "retrieved_scores": top_scores,
                "first_relevant_rank": first_rel_rank,
                "per_query_metrics": metrics,
                "latency_ms": execution.retrieval_latency_ms,
                "query_encoding_ms": getattr(execution, "query_encoding_ms", 0.0),
                "faiss_search_ms": getattr(execution, "faiss_search_ms", 0.0),
                "failure_category": failure_cat,
            }
        )

    runtime_seconds = round(time.perf_counter() - wall_start, 4)
    summary_metrics = aggregate_evaluation(per_query_metrics_list, latencies_ms, runtime_seconds)
    if encode_latencies_ms:
        import numpy as np

        enc_arr = np.asarray(encode_latencies_ms, dtype=np.float64)
        srch_arr = np.asarray(search_latencies_ms, dtype=np.float64)
        summary_metrics["mean_query_encoding_ms"] = round(float(np.mean(enc_arr)), 4)
        summary_metrics["p95_query_encoding_ms"] = round(float(np.percentile(enc_arr, 95)), 4)
        summary_metrics["mean_faiss_search_ms"] = round(float(np.mean(srch_arr)), 4)
        summary_metrics["p95_faiss_search_ms"] = round(float(np.percentile(srch_arr, 95)), 4)

    failure_counts: dict[str, int] = {}
    for row in per_query_rows:
        cat = row["failure_category"]
        if cat:
            failure_counts[cat] = failure_counts.get(cat, 0) + 1
    summary_metrics["failure_count_total"] = sum(failure_counts.values())
    summary_metrics["no_relevant_in_top_10"] = failure_counts.get("no_relevant_in_top_10", 0)
    summary_metrics["ranked_too_low_6_to_10"] = failure_counts.get("ranked_too_low_6_to_10", 0)
    summary_metrics["zero_hit_queries"] = zero_hit_queries
    summary_metrics["full_ranking_mrr_computed"] = full_ranking_for_mrr
    if disk_usage_bytes is not None:
        summary_metrics["index_disk_bytes"] = disk_usage_bytes
    if peak_rss_mb is not None:
        summary_metrics["peak_rss_mb"] = round(peak_rss_mb, 2)

    hw = _hardware_info()
    git_commit = _git_commit_short()

    eval_run = EvaluationRun(
        run_id=run_id,
        name=label,
        dataset_name=dataset_name,
        split_name=split_name,
        strategy_name=strategy_name,
        model_version=model_version,
        chunking_strategy=chunking_strategy,
        chunk_config_json=json.dumps(chunk_config),
        retrieval_config_json=json.dumps(retrieval_config),
        query_count=len(per_query_rows),
        corpus_doc_count=unique_docs,
        metrics_json=json.dumps(summary_metrics),
        hardware_info_json=json.dumps(hw),
        indexing_time_ms=round(retriever.indexing_time_ms, 2),
        runtime_seconds=runtime_seconds,
        git_commit=git_commit,
        notes=notes,
        status="completed",
        created_at=ts,
    )
    db.add(eval_run)
    db.flush()

    for row in per_query_rows:
        db.add(
            EvaluationQueryResult(
                run_id=run_id,
                query_id=row["query_id"],
                query_text=row["query_text"],
                expected_doc_ids_json=json.dumps(row["expected_doc_ids"]),
                retrieved_doc_ids_json=json.dumps(row["retrieved_doc_ids"]),
                retrieved_scores_json=json.dumps(row["retrieved_scores"]),
                per_query_metrics_json=json.dumps(row["per_query_metrics"]),
                latency_ms=row["latency_ms"],
                failure_category=row["failure_category"],
            )
        )
    db.commit()
    db.refresh(eval_run)

    exp_dir = Path(settings.experiments_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    json_payload = {
        "run_id": run_id,
        "name": label,
        "dataset_name": dataset_name,
        "split_name": split_name,
        "strategy_name": strategy_name,
        "model_version": model_version,
        "chunk_config": chunk_config,
        "retrieval_config": retrieval_config,
        "query_count": len(per_query_rows),
        "corpus_doc_count": unique_docs,
        "metrics": summary_metrics,
        "hardware_info": hw,
        "indexing_time_ms": round(retriever.indexing_time_ms, 2),
        "runtime_seconds": runtime_seconds,
        "git_commit": git_commit,
        "notes": notes,
        "created_at": ts.isoformat(),
        "query_results": per_query_rows,
    }
    (exp_dir / f"{run_id}.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    rep_dir = Path(settings.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    query_csv = rep_dir / f"{run_id}_queries.csv"
    with query_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "query_id", "query_text", "num_expected_rel", "first_relevant_rank",
            "retrieved_top_10", "precision@1", "precision@5", "recall@5", "recall@10",
            "mrr", "mrr@10", "ndcg@5", "ndcg@10", "latency_ms", "failure_category",
        ])
        for row in per_query_rows:
            m = row["per_query_metrics"]
            num_rel = sum(1 for v in row["expected_doc_ids"].values() if v > 0)
            writer.writerow([
                row["query_id"],
                row["query_text"],
                num_rel,
                row["first_relevant_rank"] if row["first_relevant_rank"] is not None else "",
                "|".join(row["retrieved_doc_ids"]),
                m["precision@1"],
                m["precision@5"],
                m["recall@5"],
                m["recall@10"],
                m["mrr"],
                m["mrr@10"],
                m["ndcg@5"],
                m["ndcg@10"],
                row["latency_ms"],
                row["failure_category"] or "hit_top_5",
            ])

    summary_csv = rep_dir / "evaluation_summary.csv"
    file_exists = summary_csv.exists()
    with summary_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "run_id", "timestamp", "name", "dataset", "split", "strategy",
                "queries", "docs", "precision@1", "precision@5", "recall@5", "recall@10",
                "mrr", "ndcg@5", "ndcg@10", "mean_latency_ms", "p95_latency_ms",
                "indexing_time_ms", "failures_total",
            ])
        writer.writerow([
            run_id, ts.isoformat(), label, dataset_name, split_name, strategy_name,
            len(per_query_rows), unique_docs,
            summary_metrics.get("precision@1"),
            summary_metrics.get("precision@5"),
            summary_metrics.get("recall@5"),
            summary_metrics.get("recall@10"),
            summary_metrics.get("mrr"),
            summary_metrics.get("ndcg@5"),
            summary_metrics.get("ndcg@10"),
            summary_metrics.get("mean_latency_ms"),
            summary_metrics.get("p95_latency_ms"),
            round(retriever.indexing_time_ms, 2),
            summary_metrics.get("failure_count_total"),
        ])

    return eval_run, json_payload


def run_bm25_evaluation(
    db: Session,
    retriever: BM25Retriever,
    dataset_name: str = "nfcorpus",
    split_name: str = "dev",
    collection_id: str = "nfcorpus",
    top_k: int = 10,
    run_name: str | None = None,
    notes: str = "",
) -> EvaluationRun:
    eval_run, _ = run_retriever_evaluation(
        db=db,
        retriever=retriever,
        strategy_name="bm25",
        model_version="rank-bm25 BM25Okapi",
        chunking_strategy="full_document",
        chunk_config={"strategy": "full_document", "mode": "title_plus_abstract"},
        retrieval_config={
            "strategy": "bm25",
            "variant": retriever.variant,
            "tokenizer": retriever.tokenizer_name,
            "k1": retriever.k1,
            "b": retriever.b,
            "top_k": top_k,
            "collection_id": collection_id,
            "deduplicate_by_document": True,
        },
        dataset_name=dataset_name,
        split_name=split_name,
        collection_id=collection_id,
        top_k=top_k,
        full_ranking_for_mrr=True,
        run_name=run_name or f"BM25 Baseline ({dataset_name} {split_name})",
        notes=notes,
    )
    return eval_run
