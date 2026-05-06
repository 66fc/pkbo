"""Tests for frontmatter parsing and surgical updates."""

from pkbo.storage.frontmatter import FrontmatterManager


class TestFrontmatterParse:
    def test_parse_with_frontmatter(self, sample_markdown_with_frontmatter):
        fm, body = FrontmatterManager.parse(sample_markdown_with_frontmatter)
        assert fm["title"] == "Test Note"
        assert fm["tags"] == ["python", "test"]
        assert fm["category"] == "programming"
        assert "Test Note" in body

    def test_parse_without_frontmatter(self, sample_markdown_without_frontmatter):
        fm, body = FrontmatterManager.parse(sample_markdown_without_frontmatter)
        assert fm == {}
        assert body == sample_markdown_without_frontmatter.strip()

    def test_parse_empty_string(self):
        fm, body = FrontmatterManager.parse("")
        assert fm == {}
        assert body == ""


class TestFrontmatterUpdate:
    def test_update_adds_tags(self, sample_markdown_with_frontmatter):
        result = FrontmatterManager.update(
            sample_markdown_with_frontmatter,
            {"tags": ["python", "test", "new-tag"]},
        )
        fm, _ = FrontmatterManager.parse(result)
        assert "new-tag" in fm["tags"]
        assert "python" in fm["tags"]

    def test_update_preserves_user_keys(self, sample_markdown_with_frontmatter):
        result = FrontmatterManager.update(
            sample_markdown_with_frontmatter,
            {"summary": "A test note summary"},
        )
        fm, _ = FrontmatterManager.parse(result)
        assert fm["title"] == "Test Note"  # user key preserved
        assert fm["summary"] == "A test note summary"

    def test_update_removes_key_when_none(self, sample_markdown_with_frontmatter):
        result = FrontmatterManager.update(
            sample_markdown_with_frontmatter,
            {"category": None},
        )
        fm, _ = FrontmatterManager.parse(result)
        assert "category" not in fm

    def test_update_null_category_removed(self, sample_markdown_with_frontmatter):
        result = FrontmatterManager.update(
            sample_markdown_with_frontmatter,
            {"category": "null"},
        )
        fm, _ = FrontmatterManager.parse(result)
        assert "category" not in fm

    def test_update_preserves_body(self, sample_markdown_with_frontmatter):
        result = FrontmatterManager.update(
            sample_markdown_with_frontmatter,
            {"tags": ["updated"]},
        )
        assert "This is the body content." in result


class TestFrontmatterEmit:
    def test_emit_creates_valid_markdown(self):
        fm = {"title": "Hello", "tags": ["a", "b"]}
        body = "Body content here"
        result = FrontmatterManager.emit(fm, body)
        assert result.startswith("---")
        assert "Body content here" in result
        parsed_fm, parsed_body = FrontmatterManager.parse(result)
        assert parsed_fm["title"] == "Hello"
        assert parsed_body == body


class TestHasFrontmatter:
    def test_has_frontmatter_true(self, sample_markdown_with_frontmatter):
        assert FrontmatterManager.has_frontmatter(sample_markdown_with_frontmatter)

    def test_has_frontmatter_false(self, sample_markdown_without_frontmatter):
        assert not FrontmatterManager.has_frontmatter(sample_markdown_without_frontmatter)
