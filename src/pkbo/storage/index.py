"""In-memory index of all knowledge base entries."""

import logging
from pathlib import Path
from typing import Iterator, Optional

from pkbo.core.entry import KnowledgeEntry
from pkbo.storage.file_system import FileSystem

logger = logging.getLogger(__name__)


class Index:
    """In-memory index of KnowledgeEntry objects keyed by relative path.

    Built once at startup by scanning the KB directory.
    """

    def __init__(self):
        self._entries: dict[str, KnowledgeEntry] = {}

    def build(self, fs: FileSystem) -> None:
        """Build the index by scanning the filesystem."""
        self._entries.clear()
        for entry in fs.scan():
            self._entries[str(entry.relative_path)] = entry
        logger.info("Index built: %d entries", len(self._entries))

    def get(self, relative_path: str | Path) -> Optional[KnowledgeEntry]:
        """Get an entry by its relative path."""
        return self._entries.get(str(relative_path))

    def get_by_title(self, title: str) -> Optional[KnowledgeEntry]:
        """Find an entry by its title."""
        for entry in self._entries.values():
            if entry.title == title:
                return entry
        return None

    def get_by_tag(self, tag: str) -> list[KnowledgeEntry]:
        """Find all entries with a given tag."""
        return [e for e in self._entries.values() if tag in e.tags]

    def get_by_category(self, category: str) -> list[KnowledgeEntry]:
        """Find all entries in a given category."""
        return [e for e in self._entries.values() if e.category == category]

    def all(self) -> list[KnowledgeEntry]:
        """Return all indexed entries."""
        return list(self._entries.values())

    def __iter__(self) -> Iterator[KnowledgeEntry]:
        return iter(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, relative_path: str | Path) -> bool:
        return str(relative_path) in self._entries
