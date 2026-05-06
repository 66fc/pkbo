"""JSON-based vector store - lightweight alternative to ChromaDB.

Stores embedding vectors + metadata in a JSON file. Suitable for
personal knowledge bases with thousands of notes (not millions).
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

from pkbo.core.entry import KnowledgeEntry
from pkbo.embeddings.embedder import TFIDFEmbedder
from pkbo.utils.chunking import chunk_entry

logger = logging.getLogger(__name__)


class SearchResult:
    """A single search result from semantic search."""

    def __init__(self, path: str, similarity: float, snippet: str, metadata: dict):
        self.path = path
        self.similarity = similarity
        self.snippet = snippet
        self.metadata = metadata

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "similarity": round(self.similarity, 4),
            "snippet": self.snippet,
            "metadata": self.metadata,
        }


class SimpleVectorStore:
    """JSON-file backed vector store for semantic search.

    Each entry gets one embedding vector (computed from its full body).
    Vectors and metadata are stored in a single JSON file.
    """

    def __init__(self, persist_dir: Path, collection_name: str):
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = persist_dir / f"{collection_name}_vectors.json"
        self._data: dict = {}
        self._loaded = False

    def _load(self) -> None:
        """Load vectors from disk."""
        if self._loaded:
            return
        if self.store_path.exists():
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, IOError):
                logger.warning("Corrupt vector store, starting fresh")
                self._data = {"entries": {}, "dimension": 0}
        else:
            self._data = {"entries": {}, "dimension": 0}
        self._loaded = True
        logger.debug("Loaded vector store: %d entries", len(self._data.get("entries", {})))

    def _save(self) -> None:
        """Save vectors to disk atomically."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False)
            tmp_path.replace(self.store_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def upsert(
        self,
        entry: KnowledgeEntry,
        embedder: TFIDFEmbedder,
        force: bool = False,
    ) -> int:
        """Insert or update the embedding for a single entry."""
        self._load()

        key = str(entry.relative_path)
        existing = self._data["entries"].get(key)

        # Skip if unchanged (same hash)
        if not force and existing and existing.get("hash") == entry.content_hash:
            return 0

        # Generate embedding
        chunks = chunk_entry(entry.body, max_tokens=4000)
        combined_text = " ".join(chunks)
        vector = embedder.embed_query(combined_text)

        self._data["entries"][key] = {
            "path": key,
            "title": entry.title,
            "vector": vector,
            "hash": entry.content_hash,
            "tags": ",".join(entry.tags) if entry.tags else "",
            "category": entry.category or "",
            "word_count": entry.word_count,
            "updated": datetime.now().isoformat(),
        }
        self._data["dimension"] = len(vector)

        self._save()
        return 1

    def upsert_batch(
        self,
        entries: List[KnowledgeEntry],
        embedder: TFIDFEmbedder,
        force: bool = False,
    ) -> int:
        """Insert or update embeddings for multiple entries efficiently.

        Args:
            entries: Knowledge entries to embed.
            embedder: TF-IDF embedder instance.
            force: If True, skip hash check and re-embed all entries.
        """
        self._load()
        count = 0

        bodies = []
        keys = []
        for entry in entries:
            key = str(entry.relative_path)
            if not force:
                existing = self._data["entries"].get(key)
                if existing and existing.get("hash") == entry.content_hash:
                    continue
            chunks = chunk_entry(entry.body, max_tokens=4000)
            bodies.append(" ".join(chunks))
            keys.append((key, entry))

        if not bodies:
            return 0

        vectors = embedder.embed(bodies)

        for (key, entry), vector in zip(keys, vectors):
            self._data["entries"][key] = {
                "path": key,
                "title": entry.title,
                "vector": vector,
                "hash": entry.content_hash,
                "tags": ",".join(entry.tags) if entry.tags else "",
                "category": entry.category or "",
                "word_count": entry.word_count,
                "updated": datetime.now().isoformat(),
            }
            count += 1

        self._data["dimension"] = embedder.dimension
        self._save()
        return count

    def query(
        self,
        embedder: TFIDFEmbedder,
        query_text: str,
        top_k: int = 10,
        filter_tags: Optional[List[str]] = None,
        filter_category: Optional[str] = None,
    ) -> List[SearchResult]:
        """Query the vector store with a natural language query."""
        self._load()
        entries = self._data.get("entries", {})

        if not entries:
            return []

        query_vector = np.array(embedder.embed_query(query_text))

        results = []
        for key, entry_data in entries.items():
            vector = np.array(entry_data["vector"])

            # Compute cosine similarity
            dot = np.dot(query_vector, vector)
            # Vectors are normalized, so dot product = cosine similarity
            similarity = float(dot)

            # Apply filters
            if filter_tags:
                entry_tags = entry_data.get("tags", "").split(",")
                if not any(t in entry_tags for t in filter_tags):
                    continue
            if filter_category:
                if entry_data.get("category") != filter_category:
                    continue

            results.append(SearchResult(
                path=entry_data["path"],
                similarity=similarity,
                snippet=entry_data["title"],
                metadata={
                    "title": entry_data["title"],
                    "tags": entry_data.get("tags", ""),
                    "category": entry_data.get("category", ""),
                },
            ))

        # Sort by similarity descending
        results.sort(key=lambda r: -r.similarity)
        return results[:top_k]

    def delete(self, relative_path: str) -> None:
        """Remove embedding for a given entry."""
        self._load()
        self._data["entries"].pop(str(relative_path), None)
        self._save()

    def count(self) -> int:
        """Total number of embedded entries."""
        self._load()
        return len(self._data.get("entries", {}))

    def get_vector(self, relative_path: str) -> Optional[List[float]]:
        """Get the stored vector for a specific entry."""
        self._load()
        entry = self._data["entries"].get(str(relative_path))
        if entry:
            return entry["vector"]
        return None

    def all_vectors(self) -> List[tuple[str, np.ndarray]]:
        """Get all stored vectors as (path, numpy_array) pairs."""
        self._load()
        results = []
        for key, entry in self._data["entries"].items():
            results.append((key, np.array(entry["vector"])))
        return results
