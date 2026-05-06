"""KnowledgeEntry dataclass representing a single knowledge note."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class KnowledgeEntry:
    """Represents a single knowledge base entry (a .md file)."""

    relative_path: Path
    absolute_path: Path
    frontmatter: dict = field(default_factory=dict)
    body: str = ""
    content_hash: str = ""
    last_modified: datetime = field(default_factory=datetime.now)

    @property
    def title(self) -> str:
        return self.frontmatter.get("title", self.relative_path.stem)

    @property
    def tags(self) -> list[str]:
        tags = self.frontmatter.get("tags", [])
        if isinstance(tags, list):
            return tags
        return []

    @property
    def category(self) -> str | None:
        cat = self.frontmatter.get("category")
        if cat and cat != "null":
            return cat
        return None

    @property
    def summary(self) -> str | None:
        return self.frontmatter.get("summary")

    @property
    def links(self) -> list[str]:
        links = self.frontmatter.get("links", [])
        if isinstance(links, list):
            return links
        return []

    @property
    def created(self) -> str | None:
        return self.frontmatter.get("created")

    @property
    def word_count(self) -> int:
        return len(self.body.split())

    @property
    def display_name(self) -> str:
        return str(self.relative_path).replace("\\", "/")

    def __repr__(self) -> str:
        return f"KnowledgeEntry(path={self.display_name}, title={self.title!r})"
