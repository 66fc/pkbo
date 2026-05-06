"""KnowledgeBase - the central coordinator for storage operations."""

import logging
from pathlib import Path
from typing import Any

from pkbo.core.entry import KnowledgeEntry
from pkbo.storage.file_system import FileSystem
from pkbo.storage.index import Index
from pkbo.utils.hashing import compute_content_hash

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """Aggregate interface over the markdown knowledge base.

    Combines FileSystem, Index, and FrontmatterManager into a single
    high-level API used by the CLI and pipeline.
    """

    def __init__(self, kb_path: Path):
        self.path = kb_path.resolve()
        self.fs = FileSystem(self.path)
        self.index = Index()

    def scan(self) -> None:
        """Build the in-memory index from disk."""
        self.index.build(self.fs)
        logger.info("Knowledge base scanned: %d entries", len(self.index))

    def get(self, relative_path: str | Path) -> KnowledgeEntry | None:
        return self.index.get(relative_path)

    def all(self) -> list[KnowledgeEntry]:
        return self.index.all()

    def update_frontmatter(self, entry: KnowledgeEntry, updates: dict) -> None:
        """Update frontmatter for a single entry and write to disk."""
        self.fs.write_entry(entry, updates)
        # Update in-memory state
        for key, value in updates.items():
            if value is not None:
                entry.frontmatter[key] = value
            elif key in entry.frontmatter:
                del entry.frontmatter[key]
        # Recompute hash
        raw = self.fs.read_raw(entry.absolute_path)
        entry.content_hash = compute_content_hash(raw, is_path=False)

    def read_raw(self, entry: KnowledgeEntry) -> str:
        return self.fs.read_raw(entry.absolute_path)

    @property
    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the knowledge base."""
        entries = self.all()
        categories: dict[str, int] = {}
        tags: dict[str, int] = {}
        total_words = 0
        with_summary = 0

        for entry in entries:
            total_words += entry.word_count
            if entry.summary:
                with_summary += 1
            if entry.category:
                categories[entry.category] = categories.get(entry.category, 0) + 1
            for tag in entry.tags:
                tags[tag] = tags.get(tag, 0) + 1

        return {
            "total_notes": len(entries),
            "total_words": total_words,
            "categories": dict(sorted(categories.items(), key=lambda x: -x[1])),
            "tags": dict(sorted(tags.items(), key=lambda x: -x[1])[:20]),
            "notes_with_summary": with_summary,
            "notes_with_tags": sum(1 for e in entries if e.tags),
            "notes_with_category": sum(1 for e in entries if e.category),
        }
