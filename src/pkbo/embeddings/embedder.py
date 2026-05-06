"""Pure-Python + numpy embedding backend.

No heavy dependencies - uses a simple TF-IDF + randomized projection
approach that works with only numpy (already available on most systems).
"""

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class TFIDFEmbedder:
    """Pure-Python TF-IDF + random projection embedder.

    Produces dense vectors using only numpy. Fits on the knowledge
    base corpus for domain-adapted, lightweight embeddings.

    Advantages:
    - No torch, sklearn, or other heavy dependencies
    - Fits on your specific knowledge base
    - Vectors are small (128-dim default), fast cosine similarity
    - Serializes to disk for persistence
    """

    def __init__(self, dimension: int = 128, max_features: int = 5000):
        self.dimension = min(dimension, 256)
        self.max_features = max_features
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._proj_matrix: Optional[np.ndarray] = None  # random projection matrix
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        """Fit vocabulary, IDF, and random projection matrix on corpus."""
        if not texts:
            logger.warning("No texts to fit embedder on")
            self._fitted = True
            return

        logger.info("Fitting TF-IDF embedder on %d documents...", len(texts))
        n_docs = len(texts)

        # Tokenize and count document frequencies
        tokenized_docs = []
        df: Counter = Counter()

        for text in texts:
            tokens = self._tokenize(text)
            tokenized_docs.append(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] += 1

        # Build vocabulary (top max_features by document frequency)
        top_tokens = [t for t, _ in df.most_common(self.max_features)]
        self._vocab = {token: i for i, token in enumerate(top_tokens)}
        actual_features = len(self._vocab)

        if actual_features < 2:
            logger.warning("Corpus too small for meaningful embeddings")
            self._fitted = True
            return

        # Compute IDF values
        self._idf = {}
        for token, idx in self._vocab.items():
            self._idf[token] = math.log((n_docs + 1) / (df[token] + 1)) + 1.0

        # Create random projection matrix for dimensionality reduction
        # Using a sparse random projection for efficiency
        rng = np.random.RandomState(42)
        output_dim = min(self.dimension, actual_features)

        self._proj_matrix = rng.randn(actual_features, output_dim) / math.sqrt(output_dim)
        self.dimension = output_dim
        self._fitted = True

        logger.info("Embedder fitted: vocab=%d, output dim=%d", actual_features, output_dim)

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate dense embeddings for a list of texts."""
        if not self._fitted or not self._vocab or self._proj_matrix is None:
            # Return zero vectors as fallback
            dim = max(1, self.dimension)
            return [[0.0] * dim for _ in texts]

        vectors = []
        for text in texts:
            vec = self._embed_one(text)
            vectors.append(vec)

        # Normalize to unit vectors
        arr = np.array(vectors)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms

        return arr.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query string."""
        results = self.embed([query])
        return results[0] if results else [0.0] * max(1, self.dimension)

    def _embed_one(self, text: str) -> List[float]:
        """Compute TF-IDF sparse vector then project to dense."""
        tokens = self._tokenize(text)
        if not tokens:
            return [0.0] * self.dimension

        # Count term frequencies
        tf = Counter(tokens)
        total = len(tokens)

        # Build sparse TF-IDF vector
        sparse = np.zeros(len(self._vocab))
        for token, count in tf.items():
            if token in self._vocab:
                idx = self._vocab[token]
                tf_val = count / total
                idf_val = self._idf.get(token, 1.0)
                sparse[idx] = tf_val * idf_val

        # Project to dense
        dense = sparse.dot(self._proj_matrix)
        return dense.tolist()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenizer: lowercase, split on non-alphanumeric, filter short tokens."""
        text = text.lower()
        # Extract words (alphanumeric sequences, min 2 chars)
        tokens = re.findall(r'[a-z0-9一-鿿]{2,}', text)
        # Bigrams for phrase awareness
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def save(self, path: Path) -> None:
        """Save embedder state to disk."""
        if not self._fitted:
            logger.warning("Embedder not fitted, nothing to save")
            return
        data = {
            "dimension": self.dimension,
            "max_features": self.max_features,
            "vocab": self._vocab,
            "idf": self._idf,
            "proj_matrix": self._proj_matrix.tolist() if self._proj_matrix is not None else None,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        logger.info("Embedder saved to %s", path)

    def load(self, path: Path) -> None:
        """Load embedder state from disk."""
        if not path.exists():
            logger.warning("Embedder state not found at %s", path)
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._vocab = data["vocab"]
        self._idf = data["idf"]
        self.dimension = data["dimension"]
        self.max_features = data["max_features"]
        if data.get("proj_matrix"):
            self._proj_matrix = np.array(data["proj_matrix"])
        self._fitted = True
        logger.info("Embedder loaded from %s (dim=%d, vocab=%d)", path, self.dimension, len(self._vocab))


def create_embedder(settings) -> TFIDFEmbedder:
    """Factory function to create the appropriate embedder from settings."""
    # Always use TFIDFEmbedder - lightweight, no heavy deps
    return TFIDFEmbedder()
