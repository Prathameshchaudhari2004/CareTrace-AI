"""Deep factual investigation of Phase 2 BM25 baseline failures on NFCorpus dev.

Inspects the 7 user-selected queries plus representative failures across query-length
buckets using the ISOLATED NFCorpus-only BM25 index (no synthetic docs).

Separates observed evidence (tokens, DF, exact overlap, grades, true full-corpus rank,
passages) from candidate explanations. Never hardcodes query-specific rules.

Usage:
    python scripts/investigate_baseline_failures.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.database.session import SessionLocal  # noqa: E402
from app.evaluation.runner import load_eval_split  # noqa: E402
from app.models.entities import Document, DocumentPage  # noqa: E402
from app.retrieval.bm25 import build_bm25_from_db, tokenize_baseline  # noqa: E402

TARGET_QUERY_TEXTS = [
    "Dr. David Spence",
    "Dr. Walter Kempner",
    "dulse",
    "fennel",
    "Prozac",
    "quercitin",
    "endocannabinoids",
]


def snippet(text: str, n: int = 240) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= n else clean[: n - 3] + "..."


def analyze_query(qid: str, qtext: str, qrel: dict[str, int], retriever, doc_texts: dict[str, str], doc_titles: dict[str, str], doc_freq: Counter, doc_tokens_map: dict[str, set[str]]) -> dict:
    q_tokens = tokenize_baseline(qtext)
    full_exec = retriever.search(qtext, top_k=len(retriever.records), collection_id="nfcorpus", deduplicate_by_document=True)
    ranked_ids = [h.document_id for h in full_exec.hits]
    pos_qrel = {d: g for d, g in qrel.items() if g > 0}
    grade2_ids = [d for d, g in sorted(pos_qrel.items(), key=lambda x: (-x[1], x[0])) if g == 2]
    all_rel_sorted = [d for d, g in sorted(pos_qrel.items(), key=lambda x: (-x[1], x[0]))]

    first_rel_rank = None
    first_rel_doc = None
    for idx, did in enumerate(ranked_ids, start=1):
        if did in pos_qrel:
            first_rel_rank = idx
            first_rel_doc = did
            break

    # Token DF across isolated NFCorpus corpus
    token_df = {t: doc_freq.get(t, 0) for t in q_tokens}
    # How many expected relevant docs contain each query token?
    token_in_rel = {
        t: sum(1 for did in pos_qrel if t in doc_tokens_map.get(did, set()))
        for t in q_tokens
    }
    # Any query token missing across entire corpus?
    oov_tokens = [t for t in q_tokens if doc_freq.get(t, 0) == 0]

    # Check if expected docs share stem/prefix (morphological clue) purely as observation
    top5 = [
        {
            "rank": h.rank,
            "doc_id": h.document_id,
            "score": h.score,
            "grade": pos_qrel.get(h.document_id, 0),
            "title": doc_titles.get(h.document_id, ""),
            "passage": snippet(doc_texts.get(h.document_id, ""), 220),
            "matched_query_tokens": [t for t in sorted(set(q_tokens)) if t in doc_tokens_map.get(h.document_id, set())],
        }
        for h in full_exec.hits[:5]
    ]

    expected_preview = [
        {
            "doc_id": did,
            "grade": pos_qrel[did],
            "title": doc_titles.get(did, ""),
            "passage": snippet(doc_texts.get(did, ""), 220),
            "matched_query_tokens": [t for t in sorted(set(q_tokens)) if t in doc_tokens_map.get(did, set())],
            "rank_in_bm25": (ranked_ids.index(did) + 1) if did in ranked_ids else None,
        }
        for did in all_rel_sorted[:5]
    ]

    # Check corpus-wide substring matches for any OOV token (e.g., typo/morphology clue)
    substring_clues = {}
    for t in oov_tokens:
        if len(t) >= 5:
            prefix = t[:5]
            near = [
                tok for tok, c in doc_freq.items()
                if tok != t and (prefix in tok or (len(t) >= 6 and t[4:] in tok and len(t[4:]) >= 5))
            ]
            substring_clues[t] = sorted(near, key=lambda x: -doc_freq[x])[:6]

    return {
        "query_id": qid,
        "query_text": qtext,
        "word_count": len(qtext.split()),
        "tokens": q_tokens,
        "token_doc_freq_in_nfcorpus": token_df,
        "token_hits_inside_relevant_docs": token_in_rel,
        "oov_tokens": oov_tokens,
        "substring_clues": substring_clues,
        "total_relevant_docs": len(pos_qrel),
        "grade_2_count": len(grade2_ids),
        "total_nonzero_bm25_hits": len(ranked_ids),
        "first_relevant_rank": first_rel_rank,
        "first_relevant_doc_id": first_rel_doc,
        "expected_top5_by_grade": expected_preview,
        "retrieved_top5": top5,
    }


def main() -> int:
    queries, qrels = load_eval_split("nfcorpus", "dev")
    q_by_id = {q["_id"]: q["text"] for q in queries}

    with SessionLocal() as db:
        retriever = build_bm25_from_db(db, collection_id="nfcorpus", variant="okapi")
        docs = db.execute(select(Document).where(Document.collection_id == "nfcorpus")).scalars().all()
        pages = db.execute(
            select(DocumentPage.document_id, DocumentPage.normalized_text)
            .join(Document, DocumentPage.document_id == Document.id)
            .where(Document.collection_id == "nfcorpus")
        ).all()

    doc_titles = {d.id: d.title for d in docs}
    doc_texts = {did: txt for did, txt in pages}
    doc_tokens_map: dict[str, set[str]] = {}
    doc_freq: Counter = Counter()
    for did, txt in doc_texts.items():
        toks = set(tokenize_baseline(f"{doc_titles.get(did, '')} {txt}"))
        doc_tokens_map[did] = toks
        doc_freq.update(toks)

    # 1. Resolve the 7 requested queries
    selected_ids: list[str] = []
    for target in TARGET_QUERY_TEXTS:
        for q in queries:
            if q["text"].strip().lower() == target.lower() and q["_id"] not in selected_ids:
                selected_ids.append(q["_id"])
                break

    # 2. Pick representative failures from other query-length buckets (1, 2, 3-5, 6+)
    buckets: dict[str, tuple[str, str] | None] = {"2_word": None, "3_to_5_word": None, "6_plus_word": None}
    for q in sorted(queries, key=lambda x: x["_id"]):
        qid, qt = q["_id"], q["text"]
        if qid in selected_ids:
            continue
        res = retriever.search(qt, top_k=10, collection_id="nfcorpus", deduplicate_by_document=True)
        rel = {d for d, g in qrels[qid].items() if g > 0}
        hit_top5 = any(h.document_id in rel for h in res.hits[:5])
        if hit_top5:
            continue
        wc = len(qt.split())
        if wc == 2 and buckets["2_word"] is None:
            buckets["2_word"] = (qid, qt)
        elif 3 <= wc <= 5 and buckets["3_to_5_word"] is None:
            buckets["3_to_5_word"] = (qid, qt)
        elif wc >= 6 and buckets["6_plus_word"] is None:
            buckets["6_plus_word"] = (qid, qt)
        if all(buckets.values()):
            break

    for b_val in buckets.values():
        if b_val is not None:
            selected_ids.append(b_val[0])

    # Also double-check token "dr" frequency and sample doc titles matching "dr"
    dr_sample_docs = []
    for did, toks in doc_tokens_map.items():
        if "dr" in toks and len(dr_sample_docs) < 3:
            dr_sample_docs.append((did, doc_titles.get(did, "")))

    findings = [
        analyze_query(qid, q_by_id[qid], qrels[qid], retriever, doc_texts, doc_titles, doc_freq, doc_tokens_map)
        for qid in selected_ids
    ]

    out_dir = REPO_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase3_failure_investigation.json"
    json_path.write_text(json.dumps({"dr_token_df": doc_freq.get("dr", 0), "dr_sample_docs": dr_sample_docs, "queries": findings}, indent=2), encoding="utf-8")

    # Write clean readable markdown report with observed evidence separated from explanations
    lines = [
        "# Phase 3 Failure Investigation (Isolated NFCorpus BM25 Baseline)",
        "",
        f"Index scope: **NFCorpus only** (`{len(retriever.records)}` documents, `0` synthetic chunks).",
        f"Corpus check: token `\"dr\"` appears in **{doc_freq.get('dr', 0)} / {len(retriever.records)}** NFCorpus abstracts.",
        "",
        "Sample abstracts containing token `\"dr\"`:",
    ]
    for did, t in dr_sample_docs:
        lines.append(f"- `{did}`: {t}")
    lines.append("")

    for item in findings:
        lines.extend([
            f"## {item['query_id']} — `{item['query_text']}`",
            "",
            "**Observed Evidence:**",
            f"- Query word count: `{item['word_count']}`",
            f"- Baseline tokens: `{item['tokens']}`",
            f"- Token document frequency in NFCorpus (3,633 docs): `{item['token_doc_freq_in_nfcorpus']}`",
            f"- Query token occurrences inside expected relevant docs (`{item['total_relevant_docs']}` rel, `{item['grade_2_count']}` grade-2): `{item['token_hits_inside_relevant_docs']}`",
            f"- Out-of-vocabulary tokens (DF = 0): `{item['oov_tokens']}`",
            f"- Substring/morphological clues in corpus vocab (automated scan): `{item['substring_clues']}`",
            f"- Total BM25 hits with score > 0: `{item['total_nonzero_bm25_hits']}`",
            f"- First relevant document rank (full corpus): `{item['first_relevant_rank']}` (`{item['first_relevant_doc_id']}`)",
            "",
            "**Expected Relevant Docs (top 5 by grade):**",
        ])
        for ed in item["expected_top5_by_grade"]:
            lines.append(
                f"- `{ed['doc_id']}` (grade `{ed['grade']}`, BM25 rank `{ed['rank_in_bm25']}`, matched `{ed['matched_query_tokens']}`): "
                f"**{ed['title']}** — {ed['passage']}"
            )
        lines.append("")
        lines.append("**Actual Top 5 Retrieved Docs (BM25):**")
        if not item["retrieved_top5"]:
            lines.append("- *(none — 0 documents scored > 0)*")
        for rd in item["retrieved_top5"]:
            lines.append(
                f"- Rank `{rd['rank']}` `{rd['doc_id']}` (score `{rd['score']}`, grade `{rd['grade']}`, matched `{rd['matched_query_tokens']}`): "
                f"**{rd['title']}** — {rd['passage']}"
            )
        lines.append("")

    md_path = out_dir / "phase3_failure_investigation.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] Investigated {len(findings)} queries -> {md_path}")
    for f in findings:
        print(
            f"  {f['query_id']:10s} | {f['query_text'][:30]:30s} | "
            f"toks={f['tokens']} | df={f['token_doc_freq_in_nfcorpus']} | "
            f"rel={f['total_relevant_docs']} | hits={f['total_nonzero_bm25_hits']} | "
            f"first_rel_rank={f['first_relevant_rank']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
