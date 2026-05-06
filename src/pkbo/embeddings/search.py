"""Semantic search over the knowledge base."""

import logging
from pathlib import Path
from typing import List, Optional

from pkbo.core.kb import KnowledgeBase
from pkbo.embeddings.embedder import TFIDFEmbedder
from pkbo.embeddings.store import SearchResult, SimpleVectorStore

logger = logging.getLogger(__name__)


def semantic_search(
    query: str,
    kb: KnowledgeBase,
    embedder: TFIDFEmbedder,
    store: SimpleVectorStore,
    top_k: int = 10,
    filter_tags: Optional[List[str]] = None,
    filter_category: Optional[str] = None,
) -> List[SearchResult]:
    """Perform semantic search over the knowledge base.

    Args:
        query: Natural language search query.
        kb: Knowledge base instance.
        embedder: TF-IDF embedding backend.
        store: Simple JSON vector store.
        top_k: Number of results to return.
        filter_tags: Optional list of tags to filter by.
        filter_category: Optional category to filter by.

    Returns:
        Ranked list of search results with similarities.
    """
    if store.count() == 0:
        logger.warning("Vector store is empty. Run 'pkbo organize' first to index notes.")
        return []

    results = store.query(
        embedder=embedder,
        query_text=query,
        top_k=top_k,
        filter_tags=filter_tags,
        filter_category=filter_category,
    )

    # Enrich results with entry data from the knowledge base
    for result in results:
        entry = kb.get(result.path)
        if entry:
            result.metadata["title"] = entry.title
            result.metadata["tags"] = ",".join(entry.tags) if entry.tags else ""
            result.metadata["category"] = entry.category or ""

    logger.info("Search returned %d results for query: %s", len(results), query[:80])
    return results


def find_similar(
    entry_path: str,
    kb: KnowledgeBase,
    embedder: TFIDFEmbedder,
    store: SimpleVectorStore,
    top_k: int = 10,
) -> List[SearchResult]:
    """Find notes similar to a given entry.

    Used by the linker agent to discover connections.
    """
    entry = kb.get(entry_path)
    if not entry:
        logger.warning("Entry not found: %s", entry_path)
        return []

    # Use entry's own vector to find similar
    stored_vector = store.get_vector(str(entry.relative_path))
    if not stored_vector:
        # Fall back to computing embedding from content
        query_text = f"{entry.title}\n{entry.body[:3000]}"
        results = store.query(
            embedder=embedder,
            query_text=query_text,
            top_k=top_k + 1,
        )
    else:
        import numpy as np
        query_vec = np.array(stored_vector)
        all_vectors = store.all_vectors()

        similarities = []
        for path, vec in all_vectors:
            if path == str(entry.relative_path):
                continue
            dot = np.dot(query_vec, vec)
            similarities.append((float(dot), path))

        similarities.sort(key=lambda x: -x[0])
        top = similarities[:top_k]

        # Build SearchResult objects
        results = []
        store._load()
        for sim, path in top:
            entry_data = store._data["entries"].get(path, {})
            results.append(SearchResult(
                path=path,
                similarity=sim,
                snippet=entry_data.get("title", ""),
                metadata=entry_data,
            ))

    # Filter out self-match
    return [r for r in results if r.path != str(entry.relative_path)][:top_k]
