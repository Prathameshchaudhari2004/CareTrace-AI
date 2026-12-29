"""Configurable BM25 tokenizers preserving medical terms and negation.

Configurations:
- A: `original`               — baseline lowercase `[a-z0-9]+`
- B: `clinical_stopwords`     — removes high-frequency English function words while
                                strictly preserving negation & clinically meaningful terms
                                (`no`, `not`, `nor`, `without`, `negative`, `positive`, etc.)
- C: `stemming`               — Snowball English stemmer (independent from stopwords)
- D: `abbreviation_norm`      — detects honorific abbreviations (e.g., `Dr.`, `Prof.`,
                                `Mr.`, `Mrs.`, `Ms.`) preceding a capitalized name token so
                                punctuation stripping cannot turn honorific `"Dr."` into the
                                medical acronym token `"dr"` (dietary restriction / diabetic
                                retinopathy). Also normalizes hyphenated medical compounds.
- Combined: `clinical_combined` — B + C + D (evaluated separately as an ablation check)

No query-specific hardcoded rules are used anywhere in this module.
"""

from __future__ import annotations

import re
from typing import Callable

_BASE_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_PAIR_RE = re.compile(r"\b([A-Za-z]+)-([A-Za-z]+)\b")
# Honorific title followed by a capitalized surname/first name (case-sensitive!)
# Distinguishes "Dr. David" / "Prof. Smith" from standalone medical acronym "DR".
_HONORIFIC_RE = re.compile(r"\b(?:Dr|Prof|Mr|Mrs|Ms)\.\s+(?=[A-Z][a-z]+)")

# Explicitly EXCLUDED from stopwords so clinical meaning & negation remain intact:
# no, not, nor, none, never, without, neither, negative, positive, absent,
# present, normal, abnormal, high, low, free, against, before, after, during,
# more, less, most, least, only, than, under, over, above, below.
CLINICAL_PROTECTED_TERMS = frozenset({
    "no", "not", "nor", "none", "never", "without", "neither",
    "negative", "positive", "absent", "present", "normal", "abnormal",
    "high", "low", "free", "against", "before", "after", "during",
    "more", "less", "most", "least", "only", "than", "under", "over",
    "above", "below",
})

FUNCTION_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "while", "as", "at", "by",
    "for", "from", "in", "into", "of", "on", "to", "up", "with", "about",
    "between", "through", "is", "am", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "can", "could",
    "may", "might", "shall", "should", "will", "would", "this", "that",
    "these", "those", "it", "its", "they", "them", "their", "we", "our",
    "us", "you", "your", "he", "him", "his", "she", "her", "who", "whom",
    "which", "what", "when", "where", "why", "how", "also", "very", "such",
    "so", "just", "now", "then", "there", "here",
}) - CLINICAL_PROTECTED_TERMS

_SNOWBALL_STEMMER = None


def _get_stemmer():
    global _SNOWBALL_STEMMER
    if _SNOWBALL_STEMMER is None:
        import snowballstemmer

        _SNOWBALL_STEMMER = snowballstemmer.stemmer("english")
    return _SNOWBALL_STEMMER


def tokenize_original(text: str) -> list[str]:
    return _BASE_RE.findall((text or "").lower())


def tokenize_clinical_stopwords(text: str) -> list[str]:
    return [t for t in tokenize_original(text) if t not in FUNCTION_STOPWORDS]


def tokenize_stemming(text: str) -> list[str]:
    tokens = tokenize_original(text)
    stemmer = _get_stemmer()
    return stemmer.stemWords(tokens)


def tokenize_abbreviation_norm(text: str) -> list[str]:
    """Strip case-sensitive honorifics before lowercasing and preserve hyphen joins.

    - `"Dr. David Spence"` -> `"David Spence"` -> `["david", "spence"]` (prevents
      collision with `"DR"` = dietary restriction / diabetic retinopathy).
    - `"Dietary restriction (DR)"` -> keeps `"dr"` untouched!
    - `"anti-inflammatory"` -> emits `["anti", "inflammatory", "antiinflammatory"]`
      so both hyphenated and concatenated queries match cleanly.
    """
    raw = text or ""
    # Replace honorifics followed by capitalized proper name (case-sensitive)
    cleaned = _HONORIFIC_RE.sub("", raw)
    # Keep split tokens and also append joined compound tokens for hyphenated words
    joined_extras = [
        f"{m.group(1).lower()}{m.group(2).lower()}"
        for m in _HYPHEN_PAIR_RE.finditer(cleaned)
    ]
    tokens = _BASE_RE.findall(cleaned.lower())
    if joined_extras:
        tokens.extend(joined_extras)
    return tokens


def tokenize_clinical_combined(text: str) -> list[str]:
    tokens = [t for t in tokenize_abbreviation_norm(text) if t not in FUNCTION_STOPWORDS]
    stemmer = _get_stemmer()
    return stemmer.stemWords(tokens)


TOKENIZERS: dict[str, Callable[[str], list[str]]] = {
    "baseline_alnum_lowercase": tokenize_original,
    "clinical_stopwords": tokenize_clinical_stopwords,
    "stemming": tokenize_stemming,
    "abbreviation_norm": tokenize_abbreviation_norm,
    "clinical_combined": tokenize_clinical_combined,
}

TOKENIZER_DESCRIPTIONS: dict[str, str] = {
    "baseline_alnum_lowercase": "A. Original BM25 baseline tokenizer: lowercase [a-z0-9]+, no stopwords, no stemming.",
    "clinical_stopwords": "B. Removes English function words while protecting negation & clinical terms (no, not, without, negative, positive, etc.).",
    "stemming": "C. Applies English Snowball (Porter2) stemming independently without stopword removal.",
    "abbreviation_norm": "D. Strips case-sensitive honorifics (Dr./Prof./Mr./Mrs./Ms. + Name) to prevent acronym collisions (e.g. DR) and indexes hyphenated joins.",
    "clinical_combined": "E (Ablation). Combines B (clinical stopwords) + C (Snowball stemming) + D (honorific/hyphen normalization).",
}


def get_tokenizer(name: str) -> Callable[[str], list[str]]:
    if name not in TOKENIZERS:
        raise ValueError(f"Unknown tokenizer '{name}'. Available: {sorted(TOKENIZERS.keys())}")
    return TOKENIZERS[name]
