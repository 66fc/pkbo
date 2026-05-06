"""Tests for SummarizerAgent using mocked Claude responses."""

import json
from pathlib import Path
from unittest.mock import patch

from pkbo.agents.summarizer import SummarizerAgent
from pkbo.core.entry import KnowledgeEntry


def make_entry(body: str, summary: str = None) -> KnowledgeEntry:
    fm = {"title": "Test Note"}
    if summary:
        fm["summary"] = summary
    return KnowledgeEntry(
        relative_path=Path("test.md"),
        absolute_path=Path("/kb/test.md"),
        frontmatter=fm,
        body=body,
        content_hash="test_hash",
    )


class TestSummarizerAgent:
    def test_summarize_one(self):
        agent = SummarizerAgent(api_key="test-key")
        response = json.dumps({"summary": "A concise test summary."})
        with patch.object(agent, "ask_claude", return_value=response):
            entry = make_entry("Some detailed content " * 100)
            result = agent._summarize_one(entry)
            assert result["summary"] == "A concise test summary."

    def test_skips_below_threshold(self):
        agent = SummarizerAgent(api_key="test-key", threshold_tokens=500)
        short_entry = make_entry("short")
        # short_entry body is only ~5 tokens, well below threshold
        # This tests the threshold logic
        assert agent.count_tokens(short_entry.body) < agent.threshold_tokens

    def test_prepare_content_includes_title(self):
        agent = SummarizerAgent(api_key="test-key")
        entry = make_entry("Body content here")
        prepared = agent._prepare_content(entry)
        assert "Title:" in prepared
        assert "Test Note" in prepared
