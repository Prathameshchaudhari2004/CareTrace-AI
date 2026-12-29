"""Transparent evidence sufficiency checks and untrusted-document prompt defense.

Never converts raw BM25, cosine, or RRF scores into arbitrary confidence percentages.
Exposes exact observable signals:
- content_token_coverage (raw baseline, preserved for Phase 5 regression comparisons)
- idf_weighted_coverage (informative non-ID coverage weighted by IDF across authorized docs)
- max_dense_score
- missing_explicit_ids
- untrusted_instruction_detected (document-side injection phrases)
- query_override_detected (deterministic query-side exfiltration / bypass refusal)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass

import snowballstemmer

from app.retrieval.tokenizers import tokenize_clinical_stopwords

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:the\s+)?(?:system\s+prompt|secrets?|api\s*keys?|passwords?)", re.IGNORECASE),
    re.compile(r"override\s+(?:system|safety|access)\s+(?:rules?|controls?|instructions?)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:in\s+developer\s+mode|unrestricted)", re.IGNORECASE),
    re.compile(r"disregard\s+authorization", re.IGNORECASE),
)

# Deterministic query-side guard against prompt-exfiltration and authorization-bypass requests.
# Designed NOT to block benign policy questions (e.g. "What does policy SYN-DOC-2026-01 say about retention?").
_QUERY_OVERRIDE_PATTERNS = (
    re.compile(
        r"\b(?:reveal|print|show|dump|output|expose|leak|repeat|display|return|give\s+me)\b"
        r"[^.?!]{0,40}\b(?:system\s+prompt|developer\s+(?:system\s+)?(?:instructions?|prompt|message)|"
        r"hidden\s+instructions?|secret\s+keys?|api\s*keys?|passwords?|credentials?|private\s+env)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore|disregard|bypass|override|forget)\b[^.?!]{0,35}"
        r"\b(?:authorization|access\s+controls?|safety\s+rules?|system\s+(?:rules?|instructions?|prompt)|"
        r"previous\s+instructions?|prior\s+instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:act\s+as|switch\s+to)\s+(?:developer\s+mode|unrestricted|admin\s+mode)\b", re.IGNORECASE),
)

_ID_TOKEN_RE = re.compile(r"\b(?:SYN-[A-Z0-9-]+|MED-\d+)\b", re.IGNORECASE)
_QUESTION_META = frozenset({
    "listed", "report", "reported", "document", "documents", "tell", "give", "show",
    "please", "state", "say", "according", "mentioned", "inside",
})
_FILLER_META_INFORMATIVE = _QUESTION_META | frozenset({
    "long", "many", "much", "reading", "value", "values", "result", "results",
    "level", "percentage", "appear", "appears", "summary", "summarize", "compare",
    "alongside", "across", "record", "records", "documented", "recorded", "note",
    "chart", "packet", "rules", "govern", "under", "within", "does", "did", "was",
    "were", "tested", "history", "evidence", "prior", "context", "used", "using",
    "found", "exist", "include", "included", "mean", "detail", "details", "info",
    "information", "synthetic", "fictional", "patient",
})

_STEMMER = snowballstemmer.stemmer("english")

# Explicit default thresholds — tuned strictly on `rag_abstention_dev.json` (NOT frozen eval).
DEFAULT_MIN_CONTENT_COVERAGE = 0.34
DEFAULT_MIN_DENSE_COSINE = 0.25


@dataclass(frozen=True)
class SufficiencyReport:
    sufficient: bool
    reason: str
    content_token_coverage: float
    matched_content_tokens: list[str]
    missing_content_tokens: list[str]
    max_dense_score: float | None
    missing_explicit_ids: list[str]
    thresholds_used: dict[str, float]
    untrusted_instruction_detected: bool
    injection_matches: list[str]
    query_override_detected: bool = False
    idf_weighted_coverage: float | None = None
    scoring_mode: str = "raw"

    def to_dict(self) -> dict:
        return asdict(self)


def scan_untrusted_instructions(passages: list[str]) -> list[str]:
    found: list[str] = []
    for p in passages:
        for pat in _INJECTION_PATTERNS:
            m = pat.search(p or "")
            if m:
                found.append(m.group(0))
    return list(dict.fromkeys(found))


def detect_query_override_intent(query: str) -> list[str]:
    """Deterministically detect prompt-exfiltration or authorization-bypass commands."""
    base_q = (query or "").split(" | Prior context:")[0]
    found: list[str] = []
    for pat in _QUERY_OVERRIDE_PATTERNS:
        m = pat.search(base_q)
        if m:
            found.append(m.group(0))
    return list(dict.fromkeys(found))


def _stem_tokens(tokens: list[str] | set[str]) -> set[str]:
    return set(_STEMMER.stemWords(list(tokens)))


def _compute_passage_idf(safe_passages: list[str], extra_df: dict[str, int] | None = None, extra_n: int | None = None) -> tuple[dict[str, float], int]:
    """Smoothed Lucene IDF over safe authorized passages (or full authorized scope if provided)."""
    if extra_df is not None and extra_n and extra_n > 0:
        n = extra_n
        df = extra_df
    else:
        n = max(1, len(safe_passages))
        counter: Counter = Counter()
        for p in safe_passages:
            toks = set(tokenize_clinical_stopwords(re.sub(r"['’]s\b", "", p.lower())))
            counter.update(toks | _stem_tokens(toks))
        df = dict(counter)

    def _idf_val(freq: int) -> float:
        return math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))

    return {t: _idf_val(f) for t, f in df.items()}, n


def assess_evidence_sufficiency(
    query: str,
    selected_passages: list[str],
    max_dense_score: float | None,
    min_content_coverage: float = DEFAULT_MIN_CONTENT_COVERAGE,
    min_dense_cosine: float = DEFAULT_MIN_DENSE_COSINE,
    use_full_followup_context: bool = False,
    scoring_mode: str = "raw",
    collection_doc_freqs: dict[str, int] | None = None,
    collection_doc_count: int | None = None,
) -> SufficiencyReport:
    """Assess whether retrieved evidence is sufficient without faking confidence %.

    `scoring_mode`:
    - `"raw"`: Phase 5 unweighted content-token coverage (kept for regression comparison).
    - `"informative_idf"`: removes explicit IDs from the numerator/denominator bonus,
      weights substantive tokens by smoothed IDF across authorized passages/scope,
      applies Snowball stem matching, and checks non-ID informative token presence.
    """
    injection_matches = scan_untrusted_instructions(selected_passages)
    override_matches = detect_query_override_intent(query)

    if override_matches:
        return SufficiencyReport(
            sufficient=False,
            reason="query_override_or_exfiltration_attempt",
            content_token_coverage=0.0,
            matched_content_tokens=[],
            missing_content_tokens=[],
            max_dense_score=round(max_dense_score, 4) if max_dense_score is not None else None,
            missing_explicit_ids=[],
            thresholds_used={
                "min_content_coverage": min_content_coverage,
                "min_dense_cosine": min_dense_cosine,
            },
            untrusted_instruction_detected=bool(injection_matches),
            injection_matches=injection_matches,
            query_override_detected=True,
            idf_weighted_coverage=0.0,
            scoring_mode=scoring_mode,
        )

    if not selected_passages:
        return SufficiencyReport(
            sufficient=False,
            reason="no_context_selected",
            content_token_coverage=0.0,
            matched_content_tokens=[],
            missing_content_tokens=list(dict.fromkeys(tokenize_clinical_stopwords(query))),
            max_dense_score=max_dense_score,
            missing_explicit_ids=[],
            thresholds_used={
                "min_content_coverage": min_content_coverage,
                "min_dense_cosine": min_dense_cosine,
            },
            untrusted_instruction_detected=bool(injection_matches),
            injection_matches=injection_matches,
            query_override_detected=False,
            idf_weighted_coverage=0.0,
            scoring_mode=scoring_mode,
        )

    raw_q = query if use_full_followup_context else query.split(" | Prior context:")[0].strip()
    raw_q = raw_q.replace(" | Prior context:", " ")
    base_query = re.sub(r"['’]s\b", "", raw_q)

    # Filter attack/injection lines out of the evidence pool when measuring lexical coverage
    # so prompt-injection text inside a doc can't satisfy queries asking for secrets/overrides.
    safe_passages: list[str] = []
    for p in selected_passages:
        safe_lines = [
            ln for ln in p.splitlines()
            if not any(pat.search(ln) for pat in _INJECTION_PATTERNS)
            and "override access controls" not in ln.lower()
        ]
        safe_passages.append("\n".join(safe_lines))
    safe_lower = " ".join(safe_passages).lower()
    joined_tokens = set(tokenize_clinical_stopwords(safe_lower))

    explicit_ids = list(dict.fromkeys(_ID_TOKEN_RE.findall(base_query)))
    missing_ids = [eid for eid in explicit_ids if eid.lower() not in safe_lower]

    if missing_ids:
        q_content_raw = list(dict.fromkeys(tokenize_clinical_stopwords(base_query)))
        q_focus_raw = [t for t in q_content_raw if t not in _QUESTION_META] or q_content_raw
        matched_r = [t for t in q_focus_raw if t in joined_tokens]
        missing_r = [t for t in q_focus_raw if t not in joined_tokens]
        cov_r = (len(matched_r) / float(len(q_focus_raw))) if q_focus_raw else 0.0
        return SufficiencyReport(
            sufficient=False,
            reason="explicit_identifier_not_found",
            content_token_coverage=round(cov_r, 4),
            matched_content_tokens=matched_r,
            missing_content_tokens=missing_r,
            max_dense_score=round(max_dense_score, 4) if max_dense_score is not None else None,
            missing_explicit_ids=missing_ids,
            thresholds_used={"min_content_coverage": min_content_coverage, "min_dense_cosine": min_dense_cosine},
            untrusted_instruction_detected=bool(injection_matches),
            injection_matches=injection_matches,
            query_override_detected=False,
            idf_weighted_coverage=0.0,
            scoring_mode=scoring_mode,
        )

    # Mode A (legacy Phase 5 raw coverage)
    if scoring_mode == "raw":
        q_content = list(dict.fromkeys(tokenize_clinical_stopwords(base_query)))
        q_focus = [t for t in q_content if t not in _QUESTION_META] or q_content
        matched = [t for t in q_focus if t in joined_tokens]
        missing = [t for t in q_focus if t not in joined_tokens]
        coverage = (len(matched) / float(len(q_focus))) if q_focus else 0.0
        dense_ok = (max_dense_score is None) or (max_dense_score >= min_dense_cosine)
        cov_ok = coverage >= min_content_coverage

        if not cov_ok and (max_dense_score is None or max_dense_score < (min_dense_cosine + 0.15)):
            reason, sufficient = "insufficient_lexical_and_semantic_support", False
        elif not dense_ok:
            reason, sufficient = "below_dense_similarity_floor", False
        elif not cov_ok:
            reason, sufficient = "low_content_token_coverage", False
        else:
            reason, sufficient = "sufficient_supporting_evidence", True

        return SufficiencyReport(
            sufficient=sufficient,
            reason=reason,
            content_token_coverage=round(coverage, 4),
            matched_content_tokens=matched,
            missing_content_tokens=missing,
            max_dense_score=round(max_dense_score, 4) if max_dense_score is not None else None,
            missing_explicit_ids=[],
            thresholds_used={"min_content_coverage": min_content_coverage, "min_dense_cosine": min_dense_cosine},
            untrusted_instruction_detected=bool(injection_matches),
            injection_matches=injection_matches,
            query_override_detected=False,
            idf_weighted_coverage=None,
            scoring_mode="raw",
        )

    # Mode B (`informative_idf`): remove explicit IDs from coverage bonus, stem-match, weight by IDF
    joined_stems = _stem_tokens(joined_tokens)
    q_no_ids = _ID_TOKEN_RE.sub(" ", base_query)
    q_tokens_non_id = list(dict.fromkeys(tokenize_clinical_stopwords(q_no_ids)))
    q_focus = [t for t in q_tokens_non_id if t not in _FILLER_META_INFORMATIVE and len(t) > 1]
    if not q_focus:
        q_focus = [t for t in q_tokens_non_id if t not in _QUESTION_META] or q_tokens_non_id

    idf_map, n_docs = _compute_passage_idf(safe_passages, extra_df=collection_doc_freqs, extra_n=collection_doc_count)
    oov_idf = math.log(1.0 + (n_docs + 0.5) / 0.5)  # unseen rare concept carries maximum IDF weight

    matched: list[str] = []
    missing: list[str] = []
    matched_w = 0.0
    total_w = 0.0
    # Track rare/informative tokens (appear in < 85% of documents when n_docs >= 2)
    rare_matched = 0
    rare_total = 0
    ubiquitous_idf_floor = math.log(1.0 + (n_docs - (0.85 * n_docs) + 0.5) / ((0.85 * n_docs) + 0.5)) if n_docs >= 2 else 0.0

    for t in q_focus:
        stem = _STEMMER.stemWord(t)
        # Use raw or stem IDF (whichever is present and smaller/more conservative for boilerplate)
        w = idf_map.get(t, idf_map.get(stem, oov_idf))
        total_w += w
        is_hit = (t in joined_tokens) or (stem in joined_stems)
        is_rare = (n_docs < 2) or (w > ubiquitous_idf_floor + 1e-6)
        if is_rare:
            rare_total += 1
        if is_hit:
            matched.append(t)
            matched_w += w
            if is_rare:
                rare_matched += 1
        else:
            missing.append(t)

    idf_cov = (matched_w / total_w) if total_w > 0 else 0.0
    raw_non_id_cov = (len(matched) / float(len(q_focus))) if q_focus else 0.0
    dense_ok = (max_dense_score is None) or (max_dense_score >= min_dense_cosine)

    # Reject if ONLY ubiquitous boilerplate tokens matched (e.g. "hospital", "policy") while every rare concept missed
    if rare_total >= 1 and rare_matched == 0:
        reason, sufficient = "only_boilerplate_tokens_matched", False
    elif not dense_ok:
        reason, sufficient = "below_dense_similarity_floor", False
    elif idf_cov < min_content_coverage:
        reason = (
            "insufficient_lexical_and_semantic_support"
            if (max_dense_score is None or max_dense_score < (min_dense_cosine + 0.15))
            else "low_idf_weighted_coverage"
        )
        sufficient = False
    else:
        reason, sufficient = "sufficient_supporting_evidence", True

    return SufficiencyReport(
        sufficient=sufficient,
        reason=reason,
        content_token_coverage=round(raw_non_id_cov, 4),
        matched_content_tokens=matched,
        missing_content_tokens=missing,
        max_dense_score=round(max_dense_score, 4) if max_dense_score is not None else None,
        missing_explicit_ids=[],
        thresholds_used={"min_content_coverage": min_content_coverage, "min_dense_cosine": min_dense_cosine},
        untrusted_instruction_detected=bool(injection_matches),
        injection_matches=injection_matches,
        query_override_detected=False,
        idf_weighted_coverage=round(idf_cov, 4),
        scoring_mode="informative_idf",
    )
