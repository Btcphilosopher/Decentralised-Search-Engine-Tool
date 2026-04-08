"""
search.py — Search & Ranking Engine
Converts queries to vectors, computes similarity, applies bonus signals,
and returns ranked result objects.
"""

import re
import logging
from dataclasses import dataclass, field

import numpy as np

from indexer import Indexer
from utils import make_snippet

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    rank: int
    title: str
    url: str
    snippet: str
    score: float

    def display(self) -> str:
        bar = "█" * int(self.score * 20)
        return (
            f"\n[{self.rank}] {self.title}\n"
            f"    {self.url}\n"
            f"    Score: {self.score:.4f}  {bar}\n"
            f"    {self.snippet}\n"
        )


class SearchEngine:
    """
    High-level search interface on top of an Indexer.

    Ranking formula:
        final_score = cosine_similarity
                    + TITLE_BONUS  * (query terms found in title)
                    + FREQ_BONUS   * (normalised term frequency boost)
    """

    TITLE_BONUS = 0.15      # per matched query term in title
    FREQ_BONUS = 0.05       # multiplied by normalised keyword density

    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def search(
        self,
        query: str,
        top_k: int = 10,
        min_score: float = 0.001,
    ) -> list[SearchResult]:
        """
        Run a query against the index.

        Args:
            query     : raw query string
            top_k     : maximum number of results to return
            min_score : minimum score threshold (filter noise)

        Returns:
            Sorted list of SearchResult objects (best first).
        """
        if not query.strip():
            return []

        query_vec = self.indexer.query_vector(query)
        base_scores = self.indexer.cosine_scores(query_vec)

        query_terms = set(re.sub(r"[^a-z0-9\s]", " ", query.lower()).split())
        final_scores = self._apply_bonuses(base_scores, query_terms)

        # Sort descending
        ranked_indices = np.argsort(final_scores)[::-1]
        results = []

        for rank, idx in enumerate(ranked_indices, start=1):
            score = float(final_scores[idx])
            if score < min_score:
                break
            if rank > top_k:
                break

            meta = self.indexer.metadata[idx]
            snippet = make_snippet(meta["raw_text"], query)

            results.append(
                SearchResult(
                    rank=rank,
                    title=meta["title"],
                    url=meta["url"],
                    snippet=snippet,
                    score=score,
                )
            )

        logger.info(f"Query '{query}' → {len(results)} results")
        return results

    # ------------------------------------------------------------------ #
    #  Ranking helpers                                                     #
    # ------------------------------------------------------------------ #

    def _apply_bonuses(
        self, base_scores: np.ndarray, query_terms: set[str]
    ) -> np.ndarray:
        """Augment base cosine scores with title and frequency bonuses."""
        scores = base_scores.copy()

        for i, meta in enumerate(self.indexer.metadata):
            # Title bonus: fraction of query terms present in title
            title_words = set(
                re.sub(r"[^a-z0-9\s]", " ", meta["title"].lower()).split()
            )
            title_overlap = len(query_terms & title_words) / max(len(query_terms), 1)
            scores[i] += self.TITLE_BONUS * title_overlap

            # Frequency bonus: normalised occurrence count in body text
            text_lower = meta["raw_text"].lower()
            word_count = max(len(text_lower.split()), 1)
            hits = sum(text_lower.count(t) for t in query_terms)
            normalised_freq = hits / word_count
            scores[i] += self.FREQ_BONUS * min(normalised_freq * 100, 1.0)

        return scores
