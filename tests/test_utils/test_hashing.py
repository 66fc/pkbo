"""Tests for content hashing and token estimation."""

from pkbo.utils.hashing import compute_content_hash, estimate_tokens


class TestComputeContentHash:
    def test_same_content_same_hash(self):
        content = "---\ntitle: Test\n---\n\nBody content here."
        h1 = compute_content_hash(content, is_path=False)
        h2 = compute_content_hash(content, is_path=False)
        assert h1 == h2

    def test_different_content_different_hash(self):
        h1 = compute_content_hash("Body A", is_path=False)
        h2 = compute_content_hash("Body B", is_path=False)
        assert h1 != h2

    def test_hash_is_hex_string(self):
        h = compute_content_hash("content", is_path=False)
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_frontmatter_variations_same_hash(self):
        a = "---\ntitle: X\n---\n\nBody."
        b = "---\ntitle: X\n---\nBody."
        h1 = compute_content_hash(a, is_path=False)
        h2 = compute_content_hash(b, is_path=False)
        assert h1 == h2

    def test_hash_from_file(self, temp_kb_path):
        file_path = temp_kb_path / "test.md"
        file_path.write_text("---\ntitle: Test\n---\n\nFile body.", encoding="utf-8")
        h = compute_content_hash(str(file_path), is_path=True)
        assert len(h) == 64


class TestEstimateTokens:
    def test_empty_text(self):
        assert estimate_tokens("") == 1

    def test_english_text(self):
        tokens = estimate_tokens("This is a simple English sentence with eight words.")
        # ~10.4 tokens expected, but estimate is approximate
        assert tokens > 5
        assert tokens < 20

    def test_short_text(self):
        tokens = estimate_tokens("hello world")
        assert tokens >= 1
