"""Tests for text chunking utilities."""

from pkbo.utils.chunking import chunk_text, chunk_entry


class TestChunkText:
    def test_empty_text(self):
        assert chunk_text("") == []

    def test_whitespace_only(self):
        assert chunk_text("   \n  ") == []

    def test_short_text_single_chunk(self):
        text = "This is a short text."
        chunks = chunk_text(text, max_tokens=100)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multi_chunk(self):
        words = ["word"] * 5000
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=100)
        assert len(chunks) > 1

    def test_paragraph_boundary_split(self):
        text = "Para one.\n\n" + ("Para two. " * 2000)
        chunks = chunk_text(text, max_tokens=100)
        assert len(chunks) > 1
        assert chunks[0].startswith("Para one.")


class TestChunkEntry:
    def test_short_entry_single_chunk(self):
        body = "Short body content"
        chunks = chunk_entry(body, max_tokens=8000)
        assert len(chunks) == 1

    def test_long_entry_multi_chunk_with_markers(self):
        body = "Sentence. " * 3000
        chunks = chunk_entry(body, max_tokens=100)
        assert len(chunks) > 1
        # First chunk should not have prefix
        assert not chunks[0].startswith("(continued...)")
