"""
utils.py — Shared utilities: text cleaning, snippet generation, persistence.
"""

import re
import json
import pathlib
from typing import Any

# ------------------------------------------------------------------ #
#  Text Cleaning                                                       #
# ------------------------------------------------------------------ #

# Common English stopwords (lightweight, no NLTK dependency)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "up", "is", "it", "its", "was", "are",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall", "can",
    "not", "no", "nor", "so", "yet", "both", "either", "neither", "as",
    "if", "then", "that", "this", "these", "those", "which", "who", "whom",
    "what", "where", "when", "why", "how", "all", "each", "every", "more",
    "most", "other", "such", "than", "too", "very", "just", "also",
}


def clean_text(raw_text: str, remove_stopwords: bool = False) -> str:
    """
    Clean raw text extracted from HTML:
    - lowercase
    - remove non-alphanumeric characters (keep spaces)
    - collapse whitespace
    - optionally remove stopwords
    """
    text = raw_text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if remove_stopwords:
        tokens = text.split()
        tokens = [t for t in tokens if t not in STOPWORDS]
        text = " ".join(tokens)

    return text


def make_snippet(text: str, query: str, window: int = 40) -> str:
    """
    Extract a relevant snippet from text centred around the first
    occurrence of any query term. Falls back to the first 200 chars.
    """
    clean = re.sub(r"\s+", " ", text).strip()
    words = clean.split()
    query_terms = set(query.lower().split())

    for i, word in enumerate(words):
        if word.lower() in query_terms:
            start = max(0, i - window // 2)
            end = min(len(words), i + window // 2)
            snippet = " ".join(words[start:end])
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(words) else ""
            return f"{prefix}{snippet}{suffix}"

    # Fallback: first 200 characters
    return clean[:200] + ("…" if len(clean) > 200 else "")


# ------------------------------------------------------------------ #
#  Persistence                                                         #
# ------------------------------------------------------------------ #

def save_json(data: Any, path: str) -> None:
    """Save data as JSON to the given path."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Any:
    """Load JSON from the given path."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def path_exists(path: str) -> bool:
    return pathlib.Path(path).exists()
