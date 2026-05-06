"""Tests for KnowledgeEntry dataclass."""

from pathlib import Path

from pkbo.core.entry import KnowledgeEntry


class TestKnowledgeEntry:
    def test_title_from_frontmatter(self):
        entry = KnowledgeEntry(
            relative_path=Path("notes/test.md"),
            absolute_path=Path("/kb/notes/test.md"),
            frontmatter={"title": "My Note"},
        )
        assert entry.title == "My Note"

    def test_title_from_filename_fallback(self):
        entry = KnowledgeEntry(
            relative_path=Path("notes/untitled.md"),
            absolute_path=Path("/kb/notes/untitled.md"),
        )
        assert entry.title == "untitled"

    def test_tags_list(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"tags": ["python", "testing"]},
        )
        assert entry.tags == ["python", "testing"]

    def test_tags_non_list_returns_empty(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"tags": "not-a-list"},
        )
        assert entry.tags == []

    def test_category(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"category": "programming"},
        )
        assert entry.category == "programming"

    def test_category_null_returns_none(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"category": "null"},
        )
        assert entry.category is None

    def test_category_missing_returns_none(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
        )
        assert entry.category is None

    def test_summary(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"summary": "A brief summary"},
        )
        assert entry.summary == "A brief summary"

    def test_links(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"links": ["[[Note A]]", "[[Note B]]"]},
        )
        assert entry.links == ["[[Note A]]", "[[Note B]]"]

    def test_word_count(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            body="one two three four five",
        )
        assert entry.word_count == 5

    def test_display_name_windows_path(self):
        entry = KnowledgeEntry(
            relative_path=Path("subdir\\test.md"),
            absolute_path=Path("C:\\kb\\subdir\\test.md"),
        )
        assert entry.display_name == "subdir/test.md"

    def test_created(self):
        entry = KnowledgeEntry(
            relative_path=Path("test.md"),
            absolute_path=Path("/kb/test.md"),
            frontmatter={"created": "2026-04-29"},
        )
        assert entry.created == "2026-04-29"

    def test_repr(self):
        entry = KnowledgeEntry(
            relative_path=Path("notes/test.md"),
            absolute_path=Path("/kb/notes/test.md"),
            frontmatter={"title": "My Note"},
        )
        repr_str = repr(entry)
        assert "My Note" in repr_str
        assert "notes/test.md" in repr_str
