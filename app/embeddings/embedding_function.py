"""Lightweight offline embedding function using sklearn TF-IDF.

This avoids downloading large transformer models and works entirely offline,
suitable for 8 GB RAM environments. A real Sentence-Transformer can be
swapped in later by implementing the same ``EmbeddingFunction`` interface.
"""

from typing import List

from app.core.config import EMBEDDING_MODEL
from app.core.logging import logger

try:  # scikit-learn is a core dependency
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    TfidfVectorizer = None  # type: ignore
    cosine_similarity = None  # type: ignore
    _SKLEARN_AVAILABLE = False


class EmbeddingFunction:
    """TF-IDF based embedding function with fit/transform semantics.

    Fit once on the corpus; transform individual texts or batches to vectors.
    """

    def __init__(self):
        if not _SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required for the TF-IDF embedding function")
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
        self._fitted = False
        logger.info("Initialized %s embedding function", EMBEDDING_MODEL)

    def fit(self, texts: List[str]) -> "EmbeddingFunction":
        if not texts:
            texts = [""]
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def embed(self, texts: List[str]):
        if not self._fitted:
            raise RuntimeError("EmbeddingFunction must be fit before embedding texts")
        return self.vectorizer.transform(texts)

    def embed_query(self, text: str):
        return self.embed([text])

    def similarity(self, a, b) -> float:
        if cosine_similarity is None:
            raise RuntimeError("scikit-learn is required for similarity")
        return float(cosine_similarity(a, b)[0][0])
