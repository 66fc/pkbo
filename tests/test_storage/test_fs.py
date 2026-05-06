"""Tests for filesystem I/O operations."""

from pathlib import Path

from pkbo.storage.file_system import FileSystem
from pkbo.core.entry import KnowledgeEntry


class TestFileSystem:
    def test_scan_discovers_md_files(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        entries = list(fs.scan())
        assert len(entries) == 3
        paths = {str(e.relative_path) for e in entries}
        assert "programming\\async-python.md" in paths

    def test_read_entry_parses_frontmatter(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        entry = fs.read_entry(temp_kb_path / "programming" / "async-python.md")
        assert entry.title == "Async Python Patterns"
        assert "asyncio" in entry.body
        assert entry.content_hash

    def test_read_raw(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        raw = fs.read_raw(temp_kb_path / "programming" / "docker-tips.md")
        assert "Docker Tips" in raw

    def test_write_and_read(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        file_path = temp_kb_path / "new_note.md"
        fs.write(file_path, "---\ntitle: New\n---\n\nContent.")
        assert file_path.exists()
        content = file_path.read_text(encoding="utf-8")
        assert "New" in content

    def test_write_entry_updates_frontmatter(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        entry = fs.read_entry(temp_kb_path / "programming" / "async-python.md")
        fs.write_entry(entry, {"tags": ["python", "async", "updated"]})

        updated = fs.read_entry(temp_kb_path / "programming" / "async-python.md")
        assert "updated" in updated.tags
        assert "python" in updated.tags

    def test_delete_removes_file(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        file_path = temp_kb_path / "to_delete.md"
        file_path.write_text("content", encoding="utf-8")
        assert file_path.exists()
        fs.delete(file_path)
        assert not file_path.exists()

    def test_exists(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        assert fs.exists(Path("programming/async-python.md"))
        assert not fs.exists(Path("nonexistent.md"))

    def test_get_all_paths(self, temp_kb_path):
        fs = FileSystem(temp_kb_path)
        paths = fs.get_all_paths()
        assert len(paths) == 3

    def test_nonexistent_kb_path_raises(self):
        with __import__("pytest").raises(FileNotFoundError):
            FileSystem(Path("/path/does/not/exist"))
