"""Tests for in-memory Index."""

from pathlib import Path

from pkbo.storage.index import Index
from pkbo.storage.file_system import FileSystem


class TestIndex:
    def test_build_from_fs(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)
        assert len(idx) == 3

    def test_get_by_path(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        from pathlib import Path
        key = str(Path("programming") / "async-python.md")
        entry = idx.get(key)
        assert entry is not None
        assert entry.title == "Async Python Patterns"

    def test_get_nonexistent(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        assert idx.get("nonexistent.md") is None

    def test_get_by_title(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        entry = idx.get_by_title("Docker Tips")
        assert entry is not None
        assert str(entry.relative_path) == "programming\\docker-tips.md"

    def test_get_by_tag(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        entries = idx.get_by_tag("docker")
        assert len(entries) == 1
        assert entries[0].title == "Docker Tips"

    def test_get_by_category(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        entries = idx.get_by_category("devops")
        assert len(entries) == 1

    def test_all_returns_all_entries(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        assert len(idx.all()) == 3

    def test_contains(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        idx = Index()
        idx.build(fs)

        from pathlib import Path
        key = str(Path("programming") / "async-python.md")
        assert key in idx
        assert "nonexistent.md" not in idx
