"""Phase 4 Reproducible Experiments: Tokenizers, Hybrid RRF, Cross-Encoder, Latency & Charts.

Preserves all Phase 2 & 3 runs. Reuses cached NFCorpus BM25 + Dense FAISS indexes.
Strictly uses NFCorpus `dev` split (324 queries, 3,633 isolated docs). `test` split locked.

Usage:
    python scripts/run_phase4_experiments.py --stage tokenizer
    python scripts/run_phase4_experiments.py --stage hybrid
    python scripts/run_phase4_experiments.py --stage rerank-pilot
    python scripts/run_phase4_experiments.py --stage rerank
    python scripts/run_phase4_experiments.py --stage compare
    python scripts/run_phase4_experiments.py --stage latency
    python scripts/run_phase4_experiments.py --stage charts
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.logging_utils import configure_logging  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.evaluation.metrics import (  # noqa: E402
    aggregate_evaluation,
    classify_baseline_failure,
    evaluate_query,
)
from app.evaluation.runner import load_eval_split, run_retriever_evaluation  # noqa: E402
from app.models.entities import Document, DocumentPage  # noqa: E402
from app.retrieval.bm25 import BM25Retriever, ChunkRecord  # noqa: E402
from app.retrieval.dense import DEFAULT_EMBEDDING_MODEL, DenseRetriever  # noqa: E402
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion  # noqa: E402
from app.retrieval.regression import paired_bootstrap_ci  # noqa: E402
from app.retrieval.reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker  # noqa: E402
from app.retrieval.tokenizers import TOKENIZER_DESCRIPTIONS, get_tokenizer  # noqa: E402

TARGET_9_QUERIES = [
    "methylmalonic acid",
    "Easter Island",
    "Cornell",
    "lovastatin",
    "Is vanilla almond milk healthy?",
    "Prozac",
    "endocannabinoids",
    "quercitin",
    "sinusitis",
]

P3_BM25_RUN_ID = "run_20261228_094617_c67ab9"
P3_DENSE_RUN_ID = "run_20261228_095335_967243"


def load_nfcorpus_data(db):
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
    texts = {did: txt for did, txt in pages}
    titles = {d.id: d.title for d in docs}
    records = [
        ChunkRecord(
            chunk_id=f"{d.id}::full_document::0",
            document_id=d.id,
            document_name=d.filename,
            title=d.title or d.id,
            page_number=1,
            text=texts.get(d.id, ""),
            source_type=d.source_type,
            collection_id="nfcorpus",
            patient_scope=None,
        )
        for d in docs
    ]
    return records, titles, texts


def grade2_recall_at_k(retrieved_ids: list[str], qrel: dict[str, int], k: int = 10) -> float | None:
    g2 = {d for d, g in qrel.items() if g == 2}
    if not g2:
        return None
    hits = len(g2 & set(retrieved_ids[:k]))
    return hits / float(len(g2))


def compute_metrics_bundle(query_rows: list[dict], latencies_ms: list[float], wall_s: float) -> dict:
    per_q = [r["per_query_metrics"] for r in query_rows]
    agg = aggregate_evaluation(per_q, latencies_ms, wall_s)
    g2_vals = [v for r in query_rows if (v := grade2_recall_at_k(r["retrieved_doc_ids"], r["expected_doc_ids"], 10)) is not None]
    agg["grade2_recall@10"] = round(float(np.mean(g2_vals)), 6) if g2_vals else 0.0
    agg["grade2_query_count"] = len(g2_vals)
    total_g2 = sum(sum(1 for g in r["expected_doc_ids"].values() if g == 2) for r in query_rows)
    hit_g2 = sum(
        len({d for d, g in r["expected_doc_ids"].items() if g == 2} & set(r["retrieved_doc_ids"][:10]))
        for r in query_rows
    )
    agg["grade2_micro_recall@10"] = round(hit_g2 / max(1, total_g2), 6)
    agg["grade2_hits_top10"] = hit_g2
    agg["grade2_total"] = total_g2
    agg["failure_count_total"] = sum(1 for r in query_rows if r["failure_category"] is not None)
    agg["no_relevant_in_top_10"] = sum(1 for r in query_rows if r["failure_category"] == "no_relevant_in_top_10")
    agg["ranked_too_low_6_to_10"] = sum(1 for r in query_rows if r["failure_category"] == "ranked_too_low_6_to_10")
    agg["zero_hit_queries"] = sum(1 for r in query_rows if not r["retrieved_doc_ids"])
    return agg


def _first_rel_rank(doc_ids: list[str], qrel: dict[str, int]) -> int | None:
    rel = {d for d, g in qrel.items() if g > 0}
    return next((i for i, d in enumerate(doc_ids, start=1) if d in rel), None)


def _snippet(text: str, n: int = 200) -> str:
    s = " ".join((text or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _rank_num(r: int | None) -> int:
    return r if r is not None else 99999


def stage_tokenizer() -> None:
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    queries, qrels = load_eval_split("nfcorpus", "dev")
    with SessionLocal() as db:
        records, titles, _texts = load_nfcorpus_data(db)

        configs = [
            "baseline_alnum_lowercase",
            "clinical_stopwords",
            "stemming",
            "abbreviation_norm",
            "clinical_combined",
        ]
        # Verify negation preservation explicitly!
        neg_check_text = "Patient has no fever, not diabetic, without edema, negative culture, positive assay."
        neg_expected = {"no", "not", "without", "negative", "positive"}
        neg_checks = {}
        for name in configs:
            toks = set(get_tokenizer(name)(neg_check_text))
            neg_checks[name] = {
                "tokens_sample": sorted(toks),
                "preserved_all_negation_terms": neg_expected.issubset(toks) if name not in ("stemming", "clinical_combined") else ({"no", "not", "without", "negat", "posit"}.issubset(toks)),
            }

        results = []
        best_tok = None
        best_score = (-1.0, -1.0)
        best_bm25 = None

        for tok_name in configs:
            bm25 = BM25Retriever(k1=1.5, b=0.75, variant="okapi", tokenizer_name=tok_name)
            bm25.build(records)
            _ = bm25.search("warmup dietary fiber", top_k=10, collection_id="nfcorpus")

            t0 = time.perf_counter()
            qrows = []
            lats = []
            for q in queries:
                qid, qtext = q["_id"], q["text"]
                qrel = qrels[qid]
                ex = bm25.search(qtext, top_k=len(records), collection_id="nfcorpus", deduplicate_by_document=True)
                all_ids = [h.document_id for h in ex.hits]
                top_ids = all_ids[:10]
                m = evaluate_query(all_ids, qrel)
                qrows.append({
                    "query_id": qid,
                    "query_text": qtext,
                    "expected_doc_ids": qrel,
                    "retrieved_doc_ids": top_ids,
                    "first_relevant_rank": _first_rel_rank(all_ids, qrel),
                    "per_query_metrics": m,
                    "latency_ms": ex.retrieval_latency_ms,
                    "failure_category": classify_baseline_failure(top_ids, qrel),
                })
                lats.append(ex.retrieval_latency_ms)
            wall_s = time.perf_counter() - t0
            agg = compute_metrics_bundle(qrows, lats, wall_s)

            # Inspect Dr. David Spence and Dr. Walter Kempner specifically
            dr_inspect = {}
            for target in ("Dr. David Spence", "Dr. Walter Kempner"):
                for row in qrows:
                    if row["query_text"].lower() == target.lower():
                        dr_inspect[target] = {
                            "tokens": get_tokenizer(tok_name)(target),
                            "first_rel_rank": row["first_relevant_rank"],
                            "top3": [(d, titles.get(d, "")[:60]) for d in row["retrieved_doc_ids"][:3]],
                        }

            results.append({
                "tokenizer_name": tok_name,
                "description": TOKENIZER_DESCRIPTIONS[tok_name],
                "indexing_time_ms": round(bm25.indexing_time_ms, 2),
                "metrics": agg,
                "dr_queries_inspection": dr_inspect,
                "per_query_ndcg10": {r["query_id"]: r["per_query_metrics"]["ndcg@10"] for r in qrows},
            })
            print(
                f"[tok:{tok_name:24s}] nDCG@10={agg['ndcg@10']:.4f} MRR@10={agg['mrr@10']:.4f} "
                f"MRR={agg['mrr']:.4f} R@10={agg['recall@10']:.4f} zero_hits={agg['zero_hit_queries']} "
                f"fails={agg['failure_count_total']}"
            )

            score_pair = (agg["ndcg@10"], agg["mrr@10"])
            if tok_name != "baseline_alnum_lowercase" and score_pair > best_score:
                best_score = score_pair
                best_tok = tok_name
                best_bm25 = bm25

        # Persist best non-baseline tokenizer BM25 as a tracked SQLite EvaluationRun
        if best_tok and best_bm25:
            best_path = Path(settings.index_dir) / f"bm25_nfcorpus_{best_tok}.pkl"
            best_bm25.save(best_path)
            eval_run, _ = run_retriever_evaluation(
                db=db,
                retriever=best_bm25,
                strategy_name="bm25_tuned",
                model_version=f"rank-bm25 BM25Okapi ({best_tok})",
                chunking_strategy="full_document",
                chunk_config={"strategy": "full_document", "mode": "title_plus_abstract"},
                retrieval_config={
                    "strategy": "bm25",
                    "variant": "okapi",
                    "tokenizer": best_tok,
                    "k1": 1.5,
                    "b": 0.75,
                    "isolated_corpus": True,
                    "full_ranking_for_mrr": True,
                },
                dataset_name="nfcorpus",
                split_name="dev",
                collection_id="nfcorpus",
                top_k=10,
                full_ranking_for_mrr=True,
                run_name=f"BM25 Best Tokenizer ({best_tok}, NFCorpus dev)",
                notes=f"Best single-variable/combined tokenizer variant from Phase 4 ablation: {best_tok}.",
                disk_usage_bytes=best_path.stat().st_size,
            )
            best_run_id = eval_run.run_id
        else:
            best_run_id = None

    # Save JSON + CSV (strip huge per_query map only in CSV)
    out = {
        "best_tokenizer_variant": best_tok,
        "best_tokenizer_run_id": best_run_id,
        "negation_preservation_check": neg_checks,
        "configurations": results,
    }
    (rep_dir / "phase4_tokenizer_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    with (rep_dir / "phase4_tokenizer_ablation.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tokenizer", "precision@1", "precision@5", "recall@5", "recall@10", "hit_rate@5", "hit_rate@10", "mrr", "mrr@10", "ndcg@5", "ndcg@10", "grade2_micro_recall@10", "zero_hits", "failures_top5", "indexing_ms"])
        for r in results:
            m = r["metrics"]
            w.writerow([
                r["tokenizer_name"], m["precision@1"], m["precision@5"], m["recall@5"], m["recall@10"],
                m["hit_rate@5"], m["hit_rate@10"], m["mrr"], m["mrr@10"], m["ndcg@5"], m["ndcg@10"],
                m["grade2_micro_recall@10"], m["zero_hit_queries"], m["failure_count_total"], r["indexing_time_ms"],
            ])
    print(f"[saved] Best tokenizer: {best_tok} (run_id={best_run_id})")


def _load_cached_nfcorpus_retrievers(db, bm25_tok: str = "baseline_alnum_lowercase"):
    settings = get_settings()
    if bm25_tok == "baseline_alnum_lowercase":
        bm25 = BM25Retriever.load(Path(settings.index_dir) / "bm25_nfcorpus_only.pkl")
    else:
        p = Path(settings.index_dir) / f"bm25_nfcorpus_{bm25_tok}.pkl"
        if p.exists():
            bm25 = BM25Retriever.load(p)
        else:
            records, _, _ = load_nfcorpus_data(db)
            bm25 = BM25Retriever(k1=1.5, b=0.75, variant="okapi", tokenizer_name=bm25_tok)
            bm25.build(records)
            bm25.save(p)

    dense = DenseRetriever(model_name=DEFAULT_EMBEDDING_MODEL, device="cpu")
    dense.load(Path(settings.index_dir) / "dense_nfcorpus_minilm_l6_v2_sw")
    dense._ensure_model()
    return bm25, dense


def stage_hybrid() -> None:
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    queries, qrels = load_eval_split("nfcorpus", "dev")

    tok_report = json.loads((rep_dir / "phase4_tokenizer_ablation.json").read_text(encoding="utf-8"))
    best_tok = tok_report["best_tokenizer_variant"] or "baseline_alnum_lowercase"

    with SessionLocal() as db:
        _recs, titles, texts = load_nfcorpus_data(db)
        bm25_orig, dense = _load_cached_nfcorpus_retrievers(db, "baseline_alnum_lowercase")
        bm25_best, _ = _load_cached_nfcorpus_retrievers(db, best_tok)

        # Precompute top-100 rankings ONCE per query for fast deterministic RRF grid search!
        print("[hybrid] Precomputing top-100 BM25 (orig + best) and Dense rankings on dev...")
        _ = bm25_orig.search("warmup", top_k=10, collection_id="nfcorpus")
        _ = bm25_best.search("warmup", top_k=10, collection_id="nfcorpus")
        dense.warmup("warmup")

        pre_bm25_orig = {}
        pre_bm25_best = {}
        pre_dense = {}
        for q in queries:
            qid, qtext = q["_id"], q["text"]
            pre_bm25_orig[qid] = bm25_orig.search(qtext, top_k=100, collection_id="nfcorpus", deduplicate_by_document=True).hits
            pre_bm25_best[qid] = bm25_best.search(qtext, top_k=100, collection_id="nfcorpus", deduplicate_by_document=True).hits
            pre_dense[qid] = dense.search(qtext, top_k=100, collection_id="nfcorpus", deduplicate_by_document=True).hits

        # Evaluate controlled RRF grid (equal weight): k in {10,30,60,100} x depth in {50,100}
        grid_results = []
        best_cfg = None
        best_score = (-1.0, -1.0)
        best_rows_map = None

        # Test both with original BM25 (isolated single-variable!) and best tokenizer BM25!
        bm25_sources = [("bm25_orig", pre_bm25_orig)]
        if best_tok != "baseline_alnum_lowercase":
            bm25_sources.append((f"bm25_{best_tok}", pre_bm25_best))

        for src_label, bm_map in bm25_sources:
            for depth in (50, 100):
                for rrf_k in (10, 30, 60, 100):
                    t0 = time.perf_counter()
                    qrows = []
                    for q in queries:
                        qid, qtext = q["_id"], q["text"]
                        qrel = qrels[qid]
                        fused = reciprocal_rank_fusion(
                            bm_map[qid][:depth],
                            pre_dense[qid][:depth],
                            rrf_k=rrf_k,
                            bm25_weight=1.0,
                            dense_weight=1.0,
                            top_k=depth * 2,
                        )
                        all_ids = [h.document_id for h in fused]
                        top_ids = all_ids[:10]
                        m = evaluate_query(all_ids, qrel)
                        qrows.append({
                            "query_id": qid,
                            "query_text": qtext,
                            "expected_doc_ids": qrel,
                            "retrieved_doc_ids": top_ids,
                            "retrieved_scores": [h.rrf_score for h in fused[:10]],
                            "first_relevant_rank_in_pool": _first_rel_rank(all_ids, qrel),
                            "pool_hits": [
                                {
                                    "doc_id": h.document_id,
                                    "rrf_score": h.rrf_score,
                                    "bm25_rank": h.bm25_rank,
                                    "dense_rank": h.dense_rank,
                                    "bm25_score": h.bm25_score,
                                    "dense_score": h.dense_score,
                                    "passage": h.passage,
                                }
                                for h in fused[:50]
                            ],
                            "per_query_metrics": m,
                            "latency_ms": 0.0,
                            "failure_category": classify_baseline_failure(top_ids, qrel),
                        })
                    wall_s = time.perf_counter() - t0
                    agg = compute_metrics_bundle(qrows, [], wall_s)
                    # Measure candidate recall@10/20/30/50
                    for p in (10, 20, 30, 50):
                        rec_p = np.mean([
                            len({d for d, g in r["expected_doc_ids"].items() if g > 0} & {h["doc_id"] for h in r["pool_hits"][:p]})
                            / max(1, sum(1 for g in r["expected_doc_ids"].values() if g > 0))
                            for r in qrows
                        ])
                        hit_p = np.mean([
                            1.0 if ({d for d, g in r["expected_doc_ids"].items() if g > 0} & {h["doc_id"] for h in r["pool_hits"][:p]}) else 0.0
                            for r in qrows
                        ])
                        agg[f"cand_recall@{p}"] = round(float(rec_p), 6)
                        agg[f"cand_hit_rate@{p}"] = round(float(hit_p), 6)

                    cfg_entry = {
                        "bm25_source": src_label,
                        "rrf_k": rrf_k,
                        "depth": depth,
                        "bm25_weight": 1.0,
                        "dense_weight": 1.0,
                        "metrics": agg,
                    }
                    grid_results.append(cfg_entry)
                    print(
                        f"[rrf:{src_label:22s} k={rrf_k:3d} d={depth:3d}] "
                        f"nDCG@10={agg['ndcg@10']:.4f} MRR@10={agg['mrr@10']:.4f} "
                        f"R@10={agg['recall@10']:.4f} H@5={agg['hit_rate@5']:.4f} "
                        f"fails={agg['failure_count_total']}"
                    )

                    sc = (agg["ndcg@10"], agg["mrr@10"])
                    if sc > best_score:
                        best_score = sc
                        best_cfg = cfg_entry
                        best_rows_map = {r["query_id"]: r for r in qrows}

        assert best_cfg is not None and best_rows_map is not None
        # Persist best Hybrid RRF run into SQLite (using truncated candidate depth explicitly noted!)
        chosen_bm25 = bm25_best if best_cfg["bm25_source"] != "bm25_orig" else bm25_orig
        hybrid_best = HybridRetriever(
            chosen_bm25, dense,
            rrf_k=best_cfg["rrf_k"],
            bm25_depth=best_cfg["depth"],
            dense_depth=best_cfg["depth"],
            bm25_weight=1.0,
            dense_weight=1.0,
        )
        hybrid_run, hybrid_payload = run_retriever_evaluation(
            db=db,
            retriever=hybrid_best,
            strategy_name="hybrid",
            model_version=f"RRF(BM25[{chosen_bm25.tokenizer_name}] + all-MiniLM-L6-v2)",
            chunking_strategy="hybrid_doc_level_rrf",
            chunk_config={"bm25": chosen_bm25.tokenizer_name, "dense": "sliding_window_256_s192"},
            retrieval_config={
                "strategy": "hybrid",
                "rrf_k": best_cfg["rrf_k"],
                "bm25_depth": best_cfg["depth"],
                "dense_depth": best_cfg["depth"],
                "bm25_weight": 1.0,
                "dense_weight": 1.0,
                "note": "MRR computed over candidate pool depth (not full 3,633 corpus); compare using MRR@10.",
            },
            dataset_name="nfcorpus",
            split_name="dev",
            collection_id="nfcorpus",
            top_k=10,
            full_ranking_for_mrr=False,
            run_name=f"Hybrid RRF ({best_cfg['bm25_source']}, k={best_cfg['rrf_k']}, d={best_cfg['depth']})",
            notes="Best equal-weight RRF config from Phase 4 grid. Compare with BM25/Dense using @10 metrics.",
        )

    # --- Query-level investigation comparing Phase 3 BM25 & Dense vs Best Hybrid RRF ---
    p3_bm = json.loads((Path(settings.experiments_dir) / f"{P3_BM25_RUN_ID}.json").read_text(encoding="utf-8"))
    p3_dn = json.loads((Path(settings.experiments_dir) / f"{P3_DENSE_RUN_ID}.json").read_text(encoding="utf-8"))
    bm_q = {r["query_id"]: r for r in p3_bm["query_results"]}
    dn_q = {r["query_id"]: r for r in p3_dn["query_results"]}

    dense_reg_recovered = 0
    dense_imp_retained = 0
    hybrid_new_reg_vs_both = 0
    hybrid_beats_both_rank = 0
    hybrid_worse_both_rank = 0
    hybrid_beats_both_ndcg = 0
    hybrid_worse_both_ndcg = 0

    for qid in sorted(bm_q.keys()):
        b, d, h = bm_q[qid], dn_q[qid], best_rows_map[qid]
        b_fail = b["failure_category"] is not None
        d_fail = d["failure_category"] is not None
        h_fail = h["failure_category"] is not None

        if not b_fail and d_fail and not h_fail:
            dense_reg_recovered += 1
        if b_fail and not d_fail and not h_fail:
            dense_imp_retained += 1
        if not b_fail and not d_fail and h_fail:
            hybrid_new_reg_vs_both += 1

        br, dr, hr = _rank_num(b["first_relevant_rank"]), _rank_num(d["first_relevant_rank"]), _rank_num(h["first_relevant_rank_in_pool"])
        if hr < min(br, dr):
            hybrid_beats_both_rank += 1
        elif hr > max(br, dr):
            hybrid_worse_both_rank += 1

        bn = b["per_query_metrics"]["ndcg@10"]
        dn = d["per_query_metrics"]["ndcg@10"]
        hn = h["per_query_metrics"]["ndcg@10"]
        if hn > max(bn, dn) + 1e-6:
            hybrid_beats_both_ndcg += 1
        elif hn < min(bn, dn) - 1e-6:
            hybrid_worse_both_ndcg += 1

    # Also save top-50 candidate pools for Stage `rerank` (zero duplicate work!)
    pools_cache = Path(settings.index_dir) / "phase4_hybrid_top50_pools.json"
    pools_cache.write_text(
        json.dumps(
            {
                "hybrid_run_id": hybrid_run.run_id,
                "best_cfg": best_cfg,
                "pools": {qid: r["pool_hits"] for qid, r in best_rows_map.items()},
            }
        ),
        encoding="utf-8",
    )

    # Investigate the 9 specified queries
    target_details = []
    for tq in TARGET_9_QUERIES:
        for qid, h in best_rows_map.items():
            if h["query_text"].strip().lower() == tq.lower():
                b, d = bm_q[qid], dn_q[qid]
                exp_top = [
                    f"{did} (g={g}): {titles.get(did, '')[:60]}"
                    for did, g in sorted(b["expected_doc_ids"].items(), key=lambda x: (-x[1], x[0]))[:3]
                ]
                b_fail = b["failure_category"] is not None
                d_fail = d["failure_category"] is not None
                h_fail = h["failure_category"] is not None
                target_details.append({
                    "query_id": qid,
                    "query_text": h["query_text"],
                    "expected_sample": exp_top,
                    "bm25_first_rank": b["first_relevant_rank"],
                    "dense_first_rank": d["first_relevant_rank"],
                    "hybrid_first_rank": h["first_relevant_rank_in_pool"],
                    "bm25_ndcg10": b["per_query_metrics"]["ndcg@10"],
                    "dense_ndcg10": d["per_query_metrics"]["ndcg@10"],
                    "hybrid_ndcg10": h["per_query_metrics"]["ndcg@10"],
                    "recovered_dense_regression": bool((not b_fail) and d_fail and (not h_fail)),
                    "retained_dense_improvement": bool(b_fail and (not d_fail) and (not h_fail)),
                    "hybrid_top3": [
                        {
                            "doc_id": ph["doc_id"],
                            "title": titles.get(ph["doc_id"], "")[:70],
                            "rel": b["expected_doc_ids"].get(ph["doc_id"], 0),
                            "bm25_rank": ph["bm25_rank"],
                            "dense_rank": ph["dense_rank"],
                            "rrf_score": ph["rrf_score"],
                            "passage": _snippet(texts.get(ph["doc_id"], ""), 180),
                        }
                        for ph in h["pool_hits"][:3]
                    ],
                })
                break

    total_dense_regs = sum(1 for qid in bm_q if bm_q[qid]["failure_category"] is None and dn_q[qid]["failure_category"] is not None)
    total_dense_imps = sum(1 for qid in bm_q if bm_q[qid]["failure_category"] is not None and dn_q[qid]["failure_category"] is None)

    summary = {
        "best_hybrid_config": best_cfg,
        "best_hybrid_run_id": hybrid_run.run_id,
        "grid_results": grid_results,
        "regression_analysis_vs_phase3": {
            "total_dense_regressions_top5": total_dense_regs,
            "dense_regressions_recovered_by_hybrid": dense_reg_recovered,
            "total_dense_improvements_top5": total_dense_imps,
            "dense_improvements_retained_by_hybrid": dense_imp_retained,
            "newly_introduced_hybrid_regressions_vs_both": hybrid_new_reg_vs_both,
            "hybrid_beats_both_first_rank": hybrid_beats_both_rank,
            "hybrid_worse_than_both_first_rank": hybrid_worse_both_rank,
            "hybrid_beats_both_ndcg10": hybrid_beats_both_ndcg,
            "hybrid_worse_than_both_ndcg10": hybrid_worse_both_ndcg,
        },
        "target_9_queries": target_details,
    }
    (rep_dir / "phase4_hybrid_rrf.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (rep_dir / "phase4_hybrid_rrf.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bm25_source", "rrf_k", "depth", "precision@1", "precision@5", "recall@5", "recall@10", "hit_rate@5", "hit_rate@10", "mrr@10", "ndcg@5", "ndcg@10", "grade2_micro_recall@10", "cand_recall@50", "failures_top5"])
        for g in grid_results:
            m = g["metrics"]
            w.writerow([
                g["bm25_source"], g["rrf_k"], g["depth"], m["precision@1"], m["precision@5"], m["recall@5"],
                m["recall@10"], m["hit_rate@5"], m["hit_rate@10"], m["mrr@10"], m["ndcg@5"], m["ndcg@10"],
                m["grade2_micro_recall@10"], m.get("cand_recall@50"), m["failure_count_total"],
            ])
    print(f"[saved] Best Hybrid: {best_cfg['bm25_source']} k={best_cfg['rrf_k']} d={best_cfg['depth']} (run_id={hybrid_run.run_id})")
    print("[transitions]", json.dumps(summary["regression_analysis_vs_phase3"], indent=2))


def _build_doc_windows_map(dense_dir: Path) -> dict[str, list[str]]:
    raw = json.loads((dense_dir / "records.json").read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for r in raw:
        out.setdefault(r["document_id"], []).append(r["text"])
    return out


def _pool_dicts_to_hybrid_hits(pool_dicts: list[dict], titles: dict[str, str]):
    from app.retrieval.hybrid import HybridHit

    return [
        HybridHit(
            final_rank=i,
            document_id=p["doc_id"],
            chunk_id=f"{p['doc_id']}::hybrid",
            document_name=f"{p['doc_id']}.json",
            title=titles.get(p["doc_id"], p["doc_id"]),
            page_number=1,
            passage=p["passage"],
            rrf_score=p["rrf_score"],
            bm25_rank=p["bm25_rank"],
            dense_rank=p["dense_rank"],
            bm25_score=p["bm25_score"],
            dense_score=p["dense_score"],
            source_type="nfcorpus",
            collection_id="nfcorpus",
            patient_scope=None,
        )
        for i, p in enumerate(pool_dicts, start=1)
    ]


def stage_rerank(pilot_only: bool = False) -> None:
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    queries, qrels = load_eval_split("nfcorpus", "dev")
    pools_data = json.loads((Path(settings.index_dir) / "phase4_hybrid_top50_pools.json").read_text(encoding="utf-8"))
    pools = pools_data["pools"]
    doc_windows_map = _build_doc_windows_map(Path(settings.index_dir) / "dense_nfcorpus_minilm_l6_v2_sw")

    with SessionLocal() as db:
        _recs, titles, _texts = load_nfcorpus_data(db)

    cache_path = Path(settings.index_dir) / "rerank_cache_ms_marco_minilm.json"
    reranker = CrossEncoderReranker(
        model_name=DEFAULT_RERANKER_MODEL,
        batch_size=16,
        device="cpu",
        cache_path=cache_path,
    )
    reranker.warmup("dietary cholesterol and heart disease")
    proc = psutil.Process()

    if pilot_only:
        pilot_qs = queries[:32]
        t0 = time.perf_counter()
        lats = []
        pairs_total = 0
        for q in pilot_qs:
            cands = _pool_dicts_to_hybrid_hits(pools[q["_id"]][:50], titles)
            res = reranker.rerank(
                q["text"], cands, top_k=10,
                doc_windows_map=doc_windows_map,
                use_cache=False,
                passage_strategy="all_windows_max_score",
            )
            lats.append(res.reranking_latency_ms)
            pairs_total += res.pairs_scored
        elapsed = time.perf_counter() - t0
        rss_mb = proc.memory_info().rss / (1024**2)
        est_full_s = elapsed * (len(queries) / len(pilot_qs))
        print(
            f"[rerank-pilot] 32 queries (pool=50, all_windows_max_score): "
            f"elapsed={elapsed:.2f}s | pairs={pairs_total} ({pairs_total/32:.1f}/query) | "
            f"mean={np.mean(lats):.1f}ms p95={np.percentile(lats,95):.1f}ms | "
            f"RSS={rss_mb:.1f}MB | est_full_324q={est_full_s:.1f}s ({est_full_s/60:.1f} min)"
        )
        # Also pilot candidate_passage_only (1 passage per doc instead of all windows!)
        t1 = time.perf_counter()
        lats_cp = []
        pairs_cp = 0
        for q in pilot_qs:
            cands = _pool_dicts_to_hybrid_hits(pools[q["_id"]][:50], titles)
            res = reranker.rerank(
                q["text"], cands, top_k=10,
                doc_windows_map=None,
                use_cache=False,
                passage_strategy="candidate_passage_only",
            )
            lats_cp.append(res.reranking_latency_ms)
            pairs_cp += res.pairs_scored
        elapsed_cp = time.perf_counter() - t1
        print(
            f"[rerank-pilot] 32 queries (pool=50, candidate_passage_only): "
            f"elapsed={elapsed_cp:.2f}s | pairs={pairs_cp} ({pairs_cp/32:.1f}/query) | "
            f"mean={np.mean(lats_cp):.1f}ms p95={np.percentile(lats_cp,95):.1f}ms | "
            f"est_full_324q={elapsed_cp*(len(queries)/len(pilot_qs)):.1f}s"
        )
        return

    # Full 324-query dev sweep across pool sizes 50, 30, 20, 10!
    # Based on the 32-query CPU pilot:
    # - all_windows_max_score (104.1 pairs/query, batch=16): est. 33.7 min (impractical on CPU)
    # - candidate_passage_only (50.0 pairs/query, best sliding window from Hybrid): ~2.3x faster
    # Score pool=50 ONCE with batch_size=32 (cached), then pools 10/20/30 reuse exact cached scores!
    reranker.batch_size = 32
    chosen_strategy = "candidate_passage_only"
    print(f"[rerank] Scoring top-50 candidate best-windows across 324 dev queries ({chosen_strategy}, batch_size=32, cached)...")
    t_pre = time.perf_counter()
    per_pool_results = []
    best_pool = None
    best_score = (-1.0, -1.0)
    best_qrows = None

    for pool_size in (50, 30, 20, 10):
        t0 = time.perf_counter()
        qrows = []
        lats = []
        total_pairs = 0
        total_cache_hits = 0
        for q_idx, q in enumerate(queries):
            qid, qtext = q["_id"], q["text"]
            qrel = qrels[qid]
            cands = _pool_dicts_to_hybrid_hits(pools[qid][:pool_size], titles)
            res = reranker.rerank(
                qtext, cands, top_k=10,
                doc_windows_map=None,
                use_cache=True,
                passage_strategy=chosen_strategy,
            )
            if pool_size == 50 and (q_idx + 1) % 60 == 0:
                reranker.flush_cache()
                print(f"  [progress] pool=50 scored {q_idx + 1}/{len(queries)} ({time.perf_counter() - t0:.1f}s elapsed)")
            top_ids = [h.document_id for h in res.hits]
            m = evaluate_query(top_ids, qrel)
            rel_set = {d for d, g in qrel.items() if g > 0}
            cand_recall = len(rel_set & {c.document_id for c in cands}) / max(1, len(rel_set))
            cand_hit = 1.0 if (rel_set & {c.document_id for c in cands}) else 0.0
            qrows.append({
                "query_id": qid,
                "query_text": qtext,
                "expected_doc_ids": qrel,
                "retrieved_doc_ids": top_ids,
                "retrieved_scores": [h.rerank_score for h in res.hits],
                "first_relevant_rank": _first_rel_rank(top_ids, qrel),
                "cand_recall": cand_recall,
                "cand_hit": cand_hit,
                "per_query_metrics": m,
                "latency_ms": res.reranking_latency_ms,
                "failure_category": classify_baseline_failure(top_ids, qrel),
            })
            lats.append(res.reranking_latency_ms)
            total_pairs += res.pairs_scored
            total_cache_hits += res.cache_hits
        reranker.flush_cache()
        wall_s = time.perf_counter() - t0
        agg = compute_metrics_bundle(qrows, lats, wall_s)
        agg["candidate_recall_before_rerank"] = round(float(np.mean([r["cand_recall"] for r in qrows])), 6)
        agg["candidate_hit_rate_before_rerank"] = round(float(np.mean([r["cand_hit"] for r in qrows])), 6)
        agg["uncached_pairs_scored"] = total_pairs
        agg["cache_hits"] = total_cache_hits

        entry = {
            "pool_size": pool_size,
            "passage_strategy": chosen_strategy,
            "model_name": DEFAULT_RERANKER_MODEL,
            "max_seq_length": reranker.max_seq_length,
            "batch_size": reranker.batch_size,
            "metrics": agg,
        }
        per_pool_results.append(entry)
        print(
            f"[rerank pool={pool_size:2d}] nDCG@10={agg['ndcg@10']:.4f} MRR@10={agg['mrr@10']:.4f} "
            f"R@10={agg['recall@10']:.4f} H@5={agg['hit_rate@5']:.4f} "
            f"candR={agg['candidate_recall_before_rerank']:.4f} fails={agg['failure_count_total']} "
            f"wall={wall_s:.1f}s (pairs={total_pairs}, hits={total_cache_hits})"
        )
        sc = (agg["ndcg@10"], agg["mrr@10"])
        if sc > best_score:
            best_score = sc
            best_pool = pool_size
            best_qrows = qrows
    per_pool_results.sort(key=lambda e: e["pool_size"])

    rss_mb = proc.memory_info().rss / (1024**2)

    # Save best reranker run cleanly into SQLite + experiments JSON!
    assert best_pool is not None and best_qrows is not None
    from datetime import datetime, timezone
    import uuid
    from app.models.entities import EvaluationQueryResult, EvaluationRun

    ts = datetime.now(timezone.utc)
    run_id = f"run_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    best_metrics = next(e["metrics"] for e in per_pool_results if e["pool_size"] == best_pool)
    best_metrics["peak_rss_mb"] = round(rss_mb, 2)

    with SessionLocal() as db:
        er = EvaluationRun(
            run_id=run_id,
            name=f"Hybrid RRF + Cross-Encoder (pool={best_pool}, {chosen_strategy})",
            dataset_name="nfcorpus",
            split_name="dev",
            strategy_name="hybrid_rerank",
            model_version=DEFAULT_RERANKER_MODEL,
            chunking_strategy=chosen_strategy,
            chunk_config_json=json.dumps({"max_seq_length": 512, "passage_strategy": chosen_strategy}),
            retrieval_config_json=json.dumps({
                "strategy": "hybrid_rerank",
                "base_hybrid_run_id": pools_data["hybrid_run_id"],
                "base_hybrid_config": pools_data["best_cfg"],
                "candidate_pool_size": best_pool,
                "reranker_model": DEFAULT_RERANKER_MODEL,
                "batch_size": 32,
                "pilot_note": "32q CPU pilot: all_windows_max_score 6.24s/q (est 33.7m) vs candidate_passage_only 2.75s/q (batch=16).",
            }),
            query_count=len(best_qrows),
            corpus_doc_count=3633,
            metrics_json=json.dumps(best_metrics),
            hardware_info_json=json.dumps({"rss_mb": round(rss_mb, 2), "device": "cpu"}),
            indexing_time_ms=0.0,
            runtime_seconds=round(time.perf_counter() - t_pre, 2),
            notes="Offline cached Cross-Encoder run on NFCorpus dev. Online uncached latency measured separately.",
            status="completed",
            created_at=ts,
        )
        db.add(er)
        db.flush()
        for r in best_qrows:
            db.add(EvaluationQueryResult(
                run_id=run_id,
                query_id=r["query_id"],
                query_text=r["query_text"],
                expected_doc_ids_json=json.dumps(r["expected_doc_ids"]),
                retrieved_doc_ids_json=json.dumps(r["retrieved_doc_ids"]),
                retrieved_scores_json=json.dumps(r["retrieved_scores"]),
                per_query_metrics_json=json.dumps(r["per_query_metrics"]),
                latency_ms=r["latency_ms"],
                failure_category=r["failure_category"],
            ))
        db.commit()

    exp_payload = {
        "run_id": run_id,
        "name": f"Hybrid RRF + Cross-Encoder (pool={best_pool})",
        "strategy_name": "hybrid_rerank",
        "model_version": DEFAULT_RERANKER_MODEL,
        "metrics": best_metrics,
        "query_results": best_qrows,
    }
    (Path(settings.experiments_dir) / f"{run_id}.json").write_text(json.dumps(exp_payload, indent=2), encoding="utf-8")

    # Save phase4_reranking JSON & CSV
    out = {
        "best_pool_size": best_pool,
        "best_rerank_run_id": run_id,
        "base_hybrid_run_id": pools_data["hybrid_run_id"],
        "peak_rss_mb": round(rss_mb, 2),
        "passage_strategy": chosen_strategy,
        "pilot_comparison": {
            "all_windows_max_score_32q_mean_ms": 6235.1,
            "all_windows_max_score_32q_p95_ms": 8834.1,
            "all_windows_max_score_est_324q_min": 33.7,
            "candidate_passage_only_32q_mean_ms": 2749.1,
            "candidate_passage_only_32q_p95_ms": 3939.4,
            "candidate_passage_only_est_324q_min": 14.9,
        },
        "pool_results": per_pool_results,
    }
    (rep_dir / "phase4_reranking.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    with (rep_dir / "phase4_reranking.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pool_size", "cand_recall", "cand_hit_rate", "precision@1", "precision@5", "precision@10", "recall@5", "recall@10", "hit_rate@5", "hit_rate@10", "mrr@10", "ndcg@5", "ndcg@10", "grade2_micro_recall@10", "failures_top5"])
        for e in per_pool_results:
            m = e["metrics"]
            w.writerow([
                e["pool_size"], m["candidate_recall_before_rerank"], m["candidate_hit_rate_before_rerank"],
                m["precision@1"], m["precision@5"], m["precision@10"], m["recall@5"], m["recall@10"],
                m["hit_rate@5"], m["hit_rate@10"], m["mrr@10"], m["ndcg@5"], m["ndcg@10"],
                m["grade2_micro_recall@10"], m["failure_count_total"],
            ])
    print(f"[saved] Best Rerank pool={best_pool} run_id={run_id} RSS={rss_mb:.1f}MB")


def stage_compare() -> None:
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    exp_dir = Path(settings.experiments_dir)

    tok_json = json.loads((rep_dir / "phase4_tokenizer_ablation.json").read_text(encoding="utf-8"))
    hyb_json = json.loads((rep_dir / "phase4_hybrid_rrf.json").read_text(encoding="utf-8"))
    rrk_json = json.loads((rep_dir / "phase4_reranking.json").read_text(encoding="utf-8"))

    systems = [
        ("A_bm25_original", P3_BM25_RUN_ID),
        ("B_bm25_best_tok", tok_json["best_tokenizer_run_id"]),
        ("C_dense_minilm", P3_DENSE_RUN_ID),
        ("D_hybrid_rrf", hyb_json["best_hybrid_run_id"]),
        ("E_hybrid_rerank", rrk_json["best_rerank_run_id"]),
    ]
    payloads = {label: json.loads((exp_dir / f"{rid}.json").read_text(encoding="utf-8")) for label, rid in systems}

    table = []
    for label, rid in systems:
        p = payloads[label]
        qrows = p["query_results"]
        m = compute_metrics_bundle(qrows, [r.get("latency_ms", 0.0) for r in qrows], 1.0)
        # Preserve original disk/RSS metadata if present
        m["index_disk_mb"] = round(p["metrics"]["index_disk_bytes"] / (1024**2), 2) if p["metrics"].get("index_disk_bytes") else None
        m["peak_rss_mb"] = p["metrics"].get("peak_rss_mb")
        table.append({
            "system": label,
            "run_id": rid,
            "name": p["name"],
            "metrics": m,
        })

    # Paired bootstrap 95% CIs on nDCG@10 and MRR@10 across all 324 queries!
    def _vec(label: str, metric: str) -> list[float]:
        qmap = {r["query_id"]: r["per_query_metrics"][metric] for r in payloads[label]["query_results"]}
        return [qmap[qid] for qid in sorted(qmap.keys())]

    ci_pairs = [
        ("B_vs_A", "A_bm25_original", "B_bm25_best_tok"),
        ("C_vs_A", "A_bm25_original", "C_dense_minilm"),
        ("D_vs_A", "A_bm25_original", "D_hybrid_rrf"),
        ("D_vs_C", "C_dense_minilm", "D_hybrid_rrf"),
        ("E_vs_D", "D_hybrid_rrf", "E_hybrid_rerank"),
        ("E_vs_C", "C_dense_minilm", "E_hybrid_rerank"),
        ("E_vs_A", "A_bm25_original", "E_hybrid_rerank"),
    ]
    bootstrap_cis = {}
    for name, a_lbl, b_lbl in ci_pairs:
        bootstrap_cis[name] = {
            "ndcg@10": paired_bootstrap_ci(_vec(a_lbl, "ndcg@10"), _vec(b_lbl, "ndcg@10"), n_resamples=10000, seed=42),
            "mrr@10": paired_bootstrap_ci(_vec(a_lbl, "mrr@10"), _vec(b_lbl, "mrr@10"), n_resamples=10000, seed=42),
            "recall@10": paired_bootstrap_ci(_vec(a_lbl, "recall@10"), _vec(b_lbl, "recall@10"), n_resamples=10000, seed=42),
        }

    # Query-level transitions for E vs D and D vs C
    def _trans(a_lbl: str, b_lbl: str) -> dict:
        am = {r["query_id"]: r for r in payloads[a_lbl]["query_results"]}
        bm = {r["query_id"]: r for r in payloads[b_lbl]["query_results"]}
        rec = sum(1 for q in am if am[q]["failure_category"] is not None and bm[q]["failure_category"] is None)
        reg = sum(1 for q in am if am[q]["failure_category"] is None and bm[q]["failure_category"] is not None)
        return {"recovered_to_top5": rec, "regressed_from_top5": reg}

    out = {
        "systems": table,
        "paired_bootstrap_95_ci": bootstrap_cis,
        "transitions": {
            "C_vs_A": _trans("A_bm25_original", "C_dense_minilm"),
            "D_vs_A": _trans("A_bm25_original", "D_hybrid_rrf"),
            "D_vs_C": _trans("C_dense_minilm", "D_hybrid_rrf"),
            "E_vs_D": _trans("D_hybrid_rrf", "E_hybrid_rerank"),
            "E_vs_A": _trans("A_bm25_original", "E_hybrid_rerank"),
        },
    }
    (rep_dir / "phase4_final_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    with (rep_dir / "phase4_final_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "run_id", "p@1", "p@5", "p@10", "r@5", "r@10", "hr@5", "hr@10", "mrr@10", "ndcg@5", "ndcg@10", "grade2_micro_r@10", "failures_top5", "zero_hits"])
        for s in table:
            m = s["metrics"]
            w.writerow([
                s["system"], s["run_id"], m["precision@1"], m["precision@5"], m["precision@10"],
                m["recall@5"], m["recall@10"], m["hit_rate@5"], m["hit_rate@10"], m["mrr@10"],
                m["ndcg@5"], m["ndcg@10"], m["grade2_micro_recall@10"], m["failure_count_total"], m["zero_hit_queries"],
            ])

    print("\n=== 5-SYSTEM CONTROLLED COMPARISON (NFCorpus DEV, 324 queries) ===")
    for s in table:
        m = s["metrics"]
        print(
            f"{s['system']:18s} | P@1={m['precision@1']:.4f} P@5={m['precision@5']:.4f} R@10={m['recall@10']:.4f} "
            f"HR@10={m['hit_rate@10']:.4f} MRR@10={m['mrr@10']:.4f} nDCG@10={m['ndcg@10']:.4f} "
            f"G2R={m['grade2_micro_recall@10']:.4f} fail5={m['failure_count_total']}"
        )
    print("\n=== BOOTSTRAP 95% CIs (nDCG@10) ===")
    for k, v in bootstrap_cis.items():
        ci = v["ndcg@10"]
        print(f"  {k:8s}: diff={ci['mean_diff_b_minus_a']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] excl0={ci['ci_excludes_zero']} p={ci['p_value_two_sided']}")


def stage_latency() -> None:
    """Realistic ONLINE uncached top_k=10 latency benchmark with full stage breakdown."""
    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    queries, _qrels = load_eval_split("nfcorpus", "dev")
    rng = np.random.default_rng(42)
    sample_idx = sorted(rng.choice(len(queries), size=30, replace=False).tolist())
    bench_qs = [queries[i]["text"] for i in sample_idx]

    tok_json = json.loads((rep_dir / "phase4_tokenizer_ablation.json").read_text(encoding="utf-8"))
    hyb_json = json.loads((rep_dir / "phase4_hybrid_rrf.json").read_text(encoding="utf-8"))
    best_tok = tok_json["best_tokenizer_variant"] or "baseline_alnum_lowercase"
    best_cfg = hyb_json["best_hybrid_config"]
    depth = best_cfg["depth"]
    rrf_k = best_cfg["rrf_k"]

    with SessionLocal() as db:
        bm25_orig, dense = _load_cached_nfcorpus_retrievers(db, "baseline_alnum_lowercase")
        bm25_best, _ = _load_cached_nfcorpus_retrievers(db, best_tok)
        doc_windows = _build_doc_windows_map(Path(settings.index_dir) / "dense_nfcorpus_minilm_l6_v2_sw")

    reranker = CrossEncoderReranker(DEFAULT_RERANKER_MODEL, batch_size=16, device="cpu", cache_path=None)

    # Warm up ALL models cleanly before timing!
    _ = bm25_orig.search("warmup dietary cholesterol", top_k=10, collection_id="nfcorpus")
    _ = bm25_best.search("warmup dietary cholesterol", top_k=10, collection_id="nfcorpus")
    dense.warmup("warmup dietary cholesterol")
    reranker.warmup("warmup dietary cholesterol")

    hybrid_bm = bm25_best if best_cfg["bm25_source"] != "bm25_orig" else bm25_orig
    configs = [
        ("bm25_top10", "bm25", 0, None, 16),
        ("dense_top10", "dense", 0, None, 16),
        (f"hybrid_rrf_d{depth}_top10", "hybrid", 0, None, 16),
        ("hybrid_rerank_pool10_cp_b16", "rerank", 10, "candidate_passage_only", 16),
        ("hybrid_rerank_pool20_cp_b16", "rerank", 20, "candidate_passage_only", 16),
        ("hybrid_rerank_pool20_cp_b32", "rerank", 20, "candidate_passage_only", 32),
        ("hybrid_rerank_pool30_cp_b32", "rerank", 30, "candidate_passage_only", 32),
        ("hybrid_rerank_pool50_cp_b32", "rerank", 50, "candidate_passage_only", 32),
    ]

    results = []
    for label, mode, pool, pstrat, bsz in configs:
        reranker.batch_size = bsz
        t_prep, t_bm, t_enc, t_faiss, t_rrf, t_rrk, t_tot = [], [], [], [], [], [], []
        for q in bench_qs:
            t0 = time.perf_counter()
            q_clean = " ".join(q.strip().split())
            prep_ms = (time.perf_counter() - t0) * 1000.0
            bm_ms = enc_ms = faiss_ms = rrf_ms = rrk_ms = 0.0

            if mode == "bm25":
                ex = bm25_orig.search(q_clean, top_k=10, collection_id="nfcorpus")
                bm_ms = ex.retrieval_latency_ms
            elif mode == "dense":
                dx = dense.search(q_clean, top_k=10, collection_id="nfcorpus")
                enc_ms, faiss_ms = dx.query_encoding_ms, dx.faiss_search_ms
            elif mode == "hybrid":
                bx = hybrid_bm.search(q_clean, top_k=depth, collection_id="nfcorpus")
                dx = dense.search(q_clean, top_k=depth, collection_id="nfcorpus")
                tf = time.perf_counter()
                _ = reciprocal_rank_fusion(bx.hits, dx.hits, rrf_k=rrf_k, top_k=10)
                rrf_ms = (time.perf_counter() - tf) * 1000.0
                bm_ms, enc_ms, faiss_ms = bx.retrieval_latency_ms, dx.query_encoding_ms, dx.faiss_search_ms
            elif mode == "rerank":
                bx = hybrid_bm.search(q_clean, top_k=depth, collection_id="nfcorpus")
                dx = dense.search(q_clean, top_k=depth, collection_id="nfcorpus")
                tf = time.perf_counter()
                cands = reciprocal_rank_fusion(bx.hits, dx.hits, rrf_k=rrf_k, top_k=pool)
                rrf_ms = (time.perf_counter() - tf) * 1000.0
                rx = reranker.rerank(
                    q_clean, cands, top_k=10,
                    doc_windows_map=doc_windows if pstrat == "all_windows_max_score" else None,
                    use_cache=False,
                    passage_strategy=pstrat or "candidate_passage_only",
                )
                bm_ms, enc_ms, faiss_ms, rrk_ms = bx.retrieval_latency_ms, dx.query_encoding_ms, dx.faiss_search_ms, rx.reranking_latency_ms

            tot_ms = (time.perf_counter() - t0) * 1000.0
            t_prep.append(prep_ms); t_bm.append(bm_ms); t_enc.append(enc_ms)
            t_faiss.append(faiss_ms); t_rrf.append(rrf_ms); t_rrk.append(rrk_ms); t_tot.append(tot_ms)

        row = {
            "config": label,
            "mode": mode,
            "pool_size": pool,
            "passage_strategy": pstrat,
            "sample_queries": len(bench_qs),
            "mean_preprocess_ms": round(float(np.mean(t_prep)), 3),
            "mean_bm25_ms": round(float(np.mean(t_bm)), 3),
            "mean_query_encode_ms": round(float(np.mean(t_enc)), 3),
            "mean_faiss_ms": round(float(np.mean(t_faiss)), 3),
            "mean_rrf_ms": round(float(np.mean(t_rrf)), 3),
            "mean_rerank_ms": round(float(np.mean(t_rrk)), 3),
            "mean_total_ms": round(float(np.mean(t_tot)), 2),
            "p50_total_ms": round(float(np.percentile(t_tot, 50)), 2),
            "p95_total_ms": round(float(np.percentile(t_tot, 95)), 2),
            "meets_2s_p95_target": bool(np.percentile(t_tot, 95) < 2000.0),
        }
        results.append(row)
        print(
            f"[lat:{label:25s}] mean={row['mean_total_ms']:7.1f}ms p50={row['p50_total_ms']:7.1f}ms "
            f"p95={row['p95_total_ms']:7.1f}ms (enc={row['mean_query_encode_ms']:.1f}, faiss={row['mean_faiss_ms']:.1f}, "
            f"rrk={row['mean_rerank_ms']:.1f}) <2s={row['meets_2s_p95_target']}"
        )

    out = {
        "methodology": "30 random NFCorpus dev queries (seed=42), top_k=10, models warmed up, Cross-Encoder cache DISABLED (online uncached).",
        "target_p95_ms": 2000.0,
        "cpu_threads": int(__import__("torch").get_num_threads()),
        "batch_size_reranker": 16,
        "benchmarks": results,
    }
    (rep_dir / "phase4_latency_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (rep_dir / "phase4_latency_benchmark.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)


def stage_charts() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = get_settings()
    rep_dir = Path(settings.reports_dir)
    chart_dir = rep_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "text.color": "#172B3A",
        "axes.labelcolor": "#172B3A",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    })

    cmp_data = json.loads((rep_dir / "phase4_final_comparison.json").read_text(encoding="utf-8"))
    hyb_data = json.loads((rep_dir / "phase4_hybrid_rrf.json").read_text(encoding="utf-8"))
    rrk_data = json.loads((rep_dir / "phase4_reranking.json").read_text(encoding="utf-8"))
    lat_data = json.loads((rep_dir / "phase4_latency_benchmark.json").read_text(encoding="utf-8"))

    # 1. Retrieval Quality Comparison
    sys_labels = ["BM25\n(Orig)", "BM25\n(Best Tok)", "Dense\n(MiniLM)", "Hybrid\n(RRF)", "Hybrid +\nRerank"]
    systems = cmp_data["systems"]
    metrics_plot = [("ndcg@10", "nDCG@10", "#0F766E"), ("mrr@10", "MRR@10", "#172B3A"), ("hit_rate@10", "Hit Rate@10", "#64748B"), ("recall@10", "Recall@10", "#B45309")]
    x = np.arange(len(sys_labels))
    width = 0.19
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    for idx, (mk, ml, col) in enumerate(metrics_plot):
        vals = [s["metrics"][mk] for s in systems]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=ml, color=col, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels, fontsize=9)
    ax.set_ylabel("Score (NFCorpus dev, 324 queries)")
    ax.set_title("Retrieval Quality Comparison Across 5 Systems", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0, 0.85)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(chart_dir / "retrieval_quality_comparison.png"); plt.close(fig)

    # 2. Realistic Top-10 Latency Comparison
    bms = lat_data["benchmarks"]
    labels = [b["config"].replace("hybrid_rerank_", "Rerank ").replace("_top10", "").replace("_", " ") for b in bms]
    p50s = [b["p50_total_ms"] for b in bms]
    p95s = [b["p95_total_ms"] for b in bms]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    ax.barh(y - 0.18, p50s, 0.34, label="P50 Latency (ms)", color="#64748B")
    ax.barh(y + 0.18, p95s, 0.34, label="P95 Latency (ms)", color="#0F766E")
    ax.axvline(2000, color="#B91C1C", linestyle="--", linewidth=1.2, label="2,000 ms P95 target")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Online Uncached Latency (ms, top_k=10, warmed up)")
    ax.set_title("End-to-End Top-10 Retrieval Latency (CPU)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(chart_dir / "latency_comparison.png"); plt.close(fig)

    # 3. Quality vs Latency Trade-off
    lat_lookup = {b["config"]: b["p95_total_ms"] for b in bms}
    hyb_key = next(b["config"] for b in bms if b["mode"] == "hybrid")
    best_pool = rrk_data["best_pool_size"]
    rrk_lat_key = f"hybrid_rerank_pool{best_pool}_cp_b32"
    if rrk_lat_key not in lat_lookup:
        rrk_lat_key = next((k for k in lat_lookup if "rerank" in k), "hybrid_rerank_pool20_cp_b32")
    pts = [
        ("BM25 (Orig)", systems[0]["metrics"]["ndcg@10"], lat_lookup["bm25_top10"]),
        ("Dense (MiniLM)", systems[2]["metrics"]["ndcg@10"], lat_lookup["dense_top10"]),
        ("Hybrid RRF", systems[3]["metrics"]["ndcg@10"], lat_lookup[hyb_key]),
        (f"Hybrid+Rerank (p={best_pool})", systems[4]["metrics"]["ndcg@10"], lat_lookup[rrk_lat_key]),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=150)
    for lbl, qv, lv in pts:
        ax.scatter([lv], [qv], s=95, color="#0F766E" if "Hybrid" in lbl else "#172B3A", zorder=4)
        ax.annotate(lbl, (lv, qv), textcoords="offset points", xytext=(8, 6), fontsize=8.5)
    ax.axvline(2000, color="#B91C1C", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("P95 Online Latency (ms)")
    ax.set_ylabel("nDCG@10 (NFCorpus dev)")
    ax.set_title("Quality vs. Latency Trade-Off (CPU)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(chart_dir / "quality_vs_latency_tradeoff.png"); plt.close(fig)

    # 4. Query Recovery and Regression Counts
    tr = cmp_data["transitions"]
    t_labels = ["Dense\nvs BM25", "Hybrid\nvs BM25", "Hybrid\nvs Dense", "Rerank\nvs Hybrid", "Rerank\nvs BM25"]
    t_keys = ["C_vs_A", "D_vs_A", "D_vs_C", "E_vs_D", "E_vs_A"]
    recs = [tr[k]["recovered_to_top5"] for k in t_keys]
    regs = [tr[k]["regressed_from_top5"] for k in t_keys]
    xt = np.arange(len(t_labels))
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=150)
    ax.bar(xt - 0.18, recs, 0.34, label="Recovered (fail -> top-5)", color="#15803D")
    ax.bar(xt + 0.18, regs, 0.34, label="Regressed (top-5 -> fail)", color="#B91C1C")
    for i, (rv, gv) in enumerate(zip(recs, regs)):
        ax.text(i - 0.18, rv + 0.8, str(rv), ha="center", fontsize=8)
        ax.text(i + 0.18, gv + 0.8, str(gv), ha="center", fontsize=8)
    ax.set_xticks(xt); ax.set_xticklabels(t_labels, fontsize=9)
    ax.set_ylabel("Number of Queries (of 324)")
    ax.set_title("Top-5 Query Recoveries vs. Regressions", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(chart_dir / "query_recovery_regressions.png"); plt.close(fig)

    # 5. Candidate Pool Size vs nDCG@10 & Candidate Recall
    pr = rrk_data["pool_results"]
    pools = [e["pool_size"] for e in pr]
    ndcgs = [e["metrics"]["ndcg@10"] for e in pr]
    crecs = [e["metrics"]["candidate_recall_before_rerank"] for e in pr]
    fig, ax1 = plt.subplots(figsize=(7.6, 4.5), dpi=150)
    ax1.plot(pools, ndcgs, marker="o", color="#0F766E", linewidth=2, label="nDCG@10 after Rerank")
    ax1.set_xlabel("Candidate Pool Size")
    ax1.set_ylabel("nDCG@10", color="#0F766E")
    ax1.set_xticks(pools)
    ax2 = ax1.twinx()
    ax2.plot(pools, crecs, marker="s", linestyle="--", color="#64748B", linewidth=1.6, label="Candidate Recall (pre-rerank)")
    ax2.set_ylabel("Candidate Recall", color="#64748B")
    ax1.set_title("Candidate Pool Size vs. nDCG@10 & Pre-Rerank Recall", fontsize=11.5, fontweight="bold", pad=12)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    lines1, l1 = ax1.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, l1 + l2, frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(chart_dir / "candidate_pool_vs_ndcg.png"); plt.close(fig)

    # 6. RRF Configuration Comparison
    gr = hyb_data["grid_results"]
    sources = sorted({g["bm25_source"] for g in gr})
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
    palette = ["#172B3A", "#0F766E", "#64748B", "#B45309"]
    ci_idx = 0
    for src in sources:
        for d in (50, 100):
            pts_g = sorted([g for g in gr if g["bm25_source"] == src and g["depth"] == d], key=lambda x: x["rrf_k"])
            if not pts_g:
                continue
            ax.plot(
                [p["rrf_k"] for p in pts_g],
                [p["metrics"]["ndcg@10"] for p in pts_g],
                marker="o",
                color=palette[ci_idx % len(palette)],
                linewidth=1.8,
                label=f"{src} (depth={d})",
            )
            ci_idx += 1
    ax.set_xticks([10, 30, 60, 100])
    ax.set_xlabel("RRF Constant k")
    ax.set_ylabel("nDCG@10 (NFCorpus dev)")
    ax.set_title("RRF Constant & Candidate Depth Comparison", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(chart_dir / "rrf_configuration_comparison.png"); plt.close(fig)
    print(f"[saved] Generated 6 charts in {chart_dir}")


def main() -> int:
    configure_logging("INFO")
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["tokenizer", "hybrid", "rerank-pilot", "rerank", "compare", "latency", "charts"])
    args = parser.parse_args()
    if args.stage == "tokenizer":
        stage_tokenizer()
    elif args.stage == "hybrid":
        stage_hybrid()
    elif args.stage == "rerank-pilot":
        stage_rerank(pilot_only=True)
    elif args.stage == "rerank":
        stage_rerank(pilot_only=False)
    elif args.stage == "compare":
        stage_compare()
    elif args.stage == "latency":
        stage_latency()
    elif args.stage == "charts":
        stage_charts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
