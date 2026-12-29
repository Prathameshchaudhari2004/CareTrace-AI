"""Download and prepare the BEIR NFCorpus medical IR benchmark dataset.

Usage:
    python scripts/download_nfcorpus.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
EVAL_DIR = REPO_ROOT / "data" / "evaluation"
NFCORPUS_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
)
ZIP_PATH = RAW_DIR / "nfcorpus.zip"
EXTRACT_DIR = RAW_DIR / "nfcorpus"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_zip(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] Existing archive found: {dest} ({dest.stat().st_size:,} bytes)")
        return
    print(f"[download] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "CareTrace-AI-DatasetFetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
            total = 0
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                out.write(buf)
                total += len(buf)
        print(f"[done] Downloaded {total:,} bytes -> {dest}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(f"Failed to download NFCorpus from {url}: {exc}") from exc


def extract_zip(zip_path: Path, target_parent: Path) -> Path:
    expected = target_parent / "nfcorpus"
    if (expected / "corpus.jsonl").exists() and (expected / "queries.jsonl").exists():
        print(f"[skip] Already extracted at {expected}")
        return expected
    print(f"[extract] Extracting {zip_path} -> {target_parent}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_parent)
    if not (expected / "corpus.jsonl").exists():
        raise RuntimeError(f"Unexpected archive layout; missing {expected / 'corpus.jsonl'}")
    return expected


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_qrels(path: Path) -> Tuple[Dict[str, Dict[str, int]], int, Counter]:
    qrels: Dict[str, Dict[str, int]] = {}
    pairs = 0
    grades: Counter = Counter()
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 3:
            raise RuntimeError(f"Invalid qrels header in {path}: {header}")
        for row in reader:
            if len(row) < 3:
                continue
            qid, doc_id, score = row[0].strip(), row[1].strip(), int(row[2].strip())
            qrels.setdefault(qid, {})[doc_id] = score
            pairs += 1
            grades[str(score)] += 1
    return qrels, pairs, grades


def write_subset_queries(
    queries_by_id: Dict[str, dict], qrels: Dict[str, Dict[str, int]], out_path: Path
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for qid in sorted(qrels.keys()):
            q = queries_by_id.get(qid)
            if q is None:
                continue
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_qrels_tsv(qrels: Dict[str, Dict[str, int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["query-id", "corpus-id", "score"])
        for qid in sorted(qrels.keys()):
            for doc_id in sorted(qrels[qid].keys()):
                writer.writerow([qid, doc_id, qrels[qid][doc_id]])


def main() -> int:
    try:
        download_zip(NFCORPUS_URL, ZIP_PATH)
        dataset_dir = extract_zip(ZIP_PATH, RAW_DIR)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    corpus = load_jsonl(dataset_dir / "corpus.jsonl")
    queries = load_jsonl(dataset_dir / "queries.jsonl")
    queries_by_id = {q["_id"]: q for q in queries}
    corpus_ids = {d["_id"] for d in corpus}

    title_empty = sum(1 for d in corpus if not (d.get("title") or "").strip())
    text_empty = sum(1 for d in corpus if not (d.get("text") or "").strip())
    word_counts = [
        len(f"{d.get('title', '')} {d.get('text', '')}".split()) for d in corpus
    ]
    word_counts.sort()
    mean_words = sum(word_counts) / len(word_counts) if word_counts else 0.0
    median_words = word_counts[len(word_counts) // 2] if word_counts else 0

    splits_summary = {}
    for split in ("train", "dev", "test"):
        qrel_path = dataset_dir / "qrels" / f"{split}.tsv"
        if not qrel_path.exists():
            continue
        qrels, pairs, grades = load_qrels(qrel_path)
        missing_docs = sum(
            1 for docs in qrels.values() for did in docs if did not in corpus_ids
        )
        missing_queries = sum(1 for qid in qrels if qid not in queries_by_id)
        rel_per_query = [
            sum(1 for s in docs.values() if s > 0) for docs in qrels.values()
        ]
        splits_summary[split] = {
            "query_count": len(qrels),
            "qrel_pairs": pairs,
            "grade_distribution": dict(sorted(grades.items())),
            "avg_relevant_docs_per_query": round(
                sum(rel_per_query) / len(rel_per_query), 2
            )
            if rel_per_query
            else 0.0,
            "min_relevant_docs_per_query": min(rel_per_query) if rel_per_query else 0,
            "max_relevant_docs_per_query": max(rel_per_query) if rel_per_query else 0,
            "missing_corpus_ids": missing_docs,
            "missing_query_ids": missing_queries,
        }

        if split in ("dev", "test"):
            write_subset_queries(
                queries_by_id,
                qrels,
                EVAL_DIR / f"nfcorpus_{split}_queries.jsonl",
            )
            write_qrels_tsv(qrels, EVAL_DIR / f"nfcorpus_{split}_qrels.tsv")

    dev_qids = set(load_qrels(dataset_dir / "qrels" / "dev.tsv")[0].keys())
    test_qids = set(load_qrels(dataset_dir / "qrels" / "test.tsv")[0].keys())
    train_qids = set(load_qrels(dataset_dir / "qrels" / "train.tsv")[0].keys())

    manifest = {
        "dataset_name": "BEIR NFCorpus",
        "source_url": NFCORPUS_URL,
        "archive_sha256": sha256_file(ZIP_PATH),
        "archive_size_bytes": ZIP_PATH.stat().st_size,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "license_and_terms": (
            "Free for academic and research use (Boteva et al., ECIR 2016). "
            "Queries/judgments derive from NutritionFacts.org; corpus documents "
            "are predominantly PubMed abstracts. Commercial/non-academic reuse "
            "of NutritionFacts.org content requires permission from NutritionFacts.org."
        ),
        "citation": (
            "Boteva, V., Gholipour, D., Sokolov, A., & Riezler, S. (2016). "
            "A Full-Text Learning to Rank Dataset for Medical Information Retrieval. ECIR 2016."
        ),
        "limitations": [
            "Documents are biomedical/nutrition science PubMed abstracts, NOT clinical EHR patient records.",
            "Queries are consumer-health/nutrition questions harvested from NutritionFacts.org, which may not reflect hospital discharge or insurance claim terminology.",
            "Relevance judgments are graded 1 (relevant via indirect link) and 2 (highly relevant via direct link); non-listed pairs are assumed unjudged/irrelevant.",
            "Some queries have many relevant abstracts while others have only 1-2, affecting Recall@K variance."
        ],
        "corpus": {
            "document_count": len(corpus),
            "empty_titles": title_empty,
            "empty_texts": text_empty,
            "mean_word_count": round(mean_words, 2),
            "median_word_count": median_words,
            "min_word_count": word_counts[0] if word_counts else 0,
            "max_word_count": word_counts[-1] if word_counts else 0,
        },
        "queries_total_file": len(queries),
        "splits": splits_summary,
        "split_overlap": {
            "train_dev": len(train_qids & dev_qids),
            "train_test": len(train_qids & test_qids),
            "dev_test": len(dev_qids & test_qids),
        },
        "evaluation_protocol": {
            "development_split": "dev (used for experimentation, failure analysis, and hyperparameter selection)",
            "held_out_test_split": "test (LOCKED - evaluate only once after final configuration is selected)",
        },
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = EVAL_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== NFCorpus Dataset Summary ===")
    print(f"Corpus documents: {len(corpus):,} (mean {mean_words:.1f} words, median {median_words}, max {word_counts[-1]})")
    for name, s in splits_summary.items():
        print(
            f"Split [{name}]: {s['query_count']} queries, {s['qrel_pairs']} qrels, "
            f"grades={s['grade_distribution']}, avg_rel={s['avg_relevant_docs_per_query']}"
        )
    print(f"Overlap train/dev={len(train_qids & dev_qids)}, train/test={len(train_qids & test_qids)}, dev/test={len(dev_qids & test_qids)}")
    print(f"Manifest saved -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
