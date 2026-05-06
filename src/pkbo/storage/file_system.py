"""Filesystem I/O operations for the knowledge base."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Generator

from pkbo.core.entry import KnowledgeEntry
from pkbo.storage.frontmatter import FrontmatterManager
from pkbo.utils.hashing import compute_content_hash

logger = logging.getLogger(__name__)


class FileSystem:
    """Low-level filesystem operations for markdown files.

    Pure I/O layer - never interprets content beyond what's needed
    for scanning and reading.
    """

    def __init__(self, kb_path: Path):
        self.kb_path = kb_path.resolve()
        if not self.kb_path.exists():
            raise FileNotFoundError(f"Knowledge base path does not exist: {self.kb_path}")

    def scan(self) -> Generator[KnowledgeEntry, None, None]:
        """Scan the KB directory recursively for .md files and yield KnowledgeEntry objects."""
        for md_file in self.kb_path.rglob("*.md"):
            if md_file.name.startswith("."):
                continue
            try:
                entry = self.read_entry(md_file)
                yield entry
            except Exception:
                logger.warning("Failed to read %s, skipping", md_file, exc_info=True)

    def read_entry(self, file_path: Path) -> KnowledgeEntry:
        """Read a single .md file and return a KnowledgeEntry."""
        raw = file_path.read_text(encoding="utf-8")
        frontmatter_dict, body = FrontmatterManager.parse(raw)
        content_hash = compute_content_hash(raw, is_path=False)

        relative_path = file_path.relative_to(self.kb_path)

        return KnowledgeEntry(
            relative_path=relative_path,
            absolute_path=file_path.resolve(),
            frontmatter=frontmatter_dict,
            body=body,
            content_hash=content_hash,
            last_modified=datetime.fromtimestamp(file_path.stat().st_mtime),
        )

    def read_raw(self, file_path: Path) -> str:
        """Read complete raw content of a markdown file."""
        return file_path.read_text(encoding="utf-8")

    def write(self, file_path: Path, content: str) -> None:
        """Write content to a markdown file atomically (write temp + rename)."""
        tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
        try:
            tmp_path.write_text(content, encoding="utf-8")
            tmp_path.replace(file_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def write_entry(self, entry: KnowledgeEntry, frontmatter_updates: dict) -> None:
        """Update an entry's frontmatter and write to disk.

        Reads the original file to preserve non-PKBO content,
        applies surgical frontmatter updates, writes back.
        """
        raw = self.read_raw(entry.absolute_path)
        updated = FrontmatterManager.update(raw, frontmatter_updates)
        self.write(entry.absolute_path, updated)

    def delete(self, file_path: Path) -> None:
        """Delete a markdown file."""
        file_path.unlink()
        # Remove empty parent directories
        parent = file_path.parent
        if parent != self.kb_path and not any(parent.iterdir()):
            parent.rmdir()

    def get_all_paths(self) -> set[Path]:
        """Get all .md file paths relative to kb_path."""
        paths = set()
        for md_file in self.kb_path.rglob("*.md"):
            if not md_file.name.startswith("."):
                paths.add(md_file.relative_to(self.kb_path))
        return paths

    def exists(self, relative_path: Path) -> bool:
        """Check if a relative path exists in the KB."""
        return (self.kb_path / relative_path).exists()
