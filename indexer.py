"""
indexer.py — Indexing Engine
Builds a TF-IDF index from crawled documents and persists it to disk.
"""

import logging
import pickle
import pathlib
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import clean_text, save_json, load_json, path_exists

logger = logging.getLogger(__name__)

INDEX_DIR = pathlib.Path("index")
TFIDF_PATH = INDEX_DIR / "tfidf.pkl"
META_PATH = INDEX_DIR / "metadata.json"


class Indexer:
    """
    Builds and stores a TF-IDF search index.

    Attributes:
        vectorizer  : fitted TfidfVectorizer
        matrix      : sparse TF-IDF document matrix (n_docs × n_terms)
        metadata    : list of dicts {url, title, snippet}
    """

    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None          # scipy sparse matrix
        self.metadata: list[dict] = []

    # ------------------------------------------------------------------ #
    #  Build                                                               #
    # ------------------------------------------------------------------ #

    def build(self, documents: list[dict], remove_stopwords: bool = True) -> None:
        """
        Build TF-IDF index from a list of document dicts.
        Each dict must have: url, title, text.
        """
        if not documents:
            raise ValueError("Cannot build index from empty document list.")

        logger.info(f"Building index from {len(documents)} documents…")

        corpus = []
        self.metadata = []

        for doc in documents:
            # Combine title (weighted by repetition) + body text
            title = doc.get("title", "")
            body = doc.get("text", "")
            combined = f"{title} {title} {title} {body}"   # boost title weight

            clean = clean_text(combined, remove_stopwords=remove_stopwords)
            corpus.append(clean)

            self.metadata.append({
                "url": doc["url"],
                "title": title,
                "raw_text": body,   # kept for snippet generation
            })

        # Fit TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=50_000,
            ngram_range=(1, 2),     # unigrams + bigrams
            sublinear_tf=True,      # apply log to term frequencies
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)
        logger.info(
            f"Index built: {self.matrix.shape[0]} docs × "
            f"{self.matrix.shape[1]} terms"
        )

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def save(self) -> None:
        """Persist index to disk."""
        INDEX_DIR.mkdir(exist_ok=True)

        with open(TFIDF_PATH, "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "matrix": self.matrix}, f)

        # Save metadata (strip large raw_text down to 2000 chars for storage)
        storable_meta = []
        for m in self.metadata:
            storable_meta.append({
                "url": m["url"],
                "title": m["title"],
                "raw_text": m["raw_text"][:5000],
            })
        save_json(storable_meta, str(META_PATH))
        logger.info(f"Index saved to {INDEX_DIR}/")

    def load(self) -> bool:
        """Load index from disk. Returns True if successful."""
        if not (path_exists(str(TFIDF_PATH)) and path_exists(str(META_PATH))):
            return False

        with open(TFIDF_PATH, "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.matrix = data["matrix"]
        self.metadata = load_json(str(META_PATH))
        logger.info(
            f"Index loaded: {self.matrix.shape[0]} docs × "
            f"{self.matrix.shape[1]} terms"
        )
        return True

    # ------------------------------------------------------------------ #
    #  Query                                                               #
    # ------------------------------------------------------------------ #

    def query_vector(self, query: str):
        """Transform a query string into a TF-IDF vector."""
        if self.vectorizer is None:
            raise RuntimeError("Index not built or loaded yet.")
        clean = clean_text(query)
        return self.vectorizer.transform([clean])

    def cosine_scores(self, query_vec) -> np.ndarray:
        """Compute cosine similarity between query vector and all docs."""
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        return scores

    @property
    def doc_count(self) -> int:
        return len(self.metadata)
