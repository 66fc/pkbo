"""Tests for ClassifierAgent using mocked Claude responses."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from pkbo.agents.classifier import ClassifierAgent
from pkbo.core.entry import KnowledgeEntry


def make_entry(title: str, body: str) -> KnowledgeEntry:
    return KnowledgeEntry(
        relative_path=Path(f"{title.lower().replace(' ', '-')}.md"),
        absolute_path=Path(f"/kb/{title.lower().replace(' ', '-')}.md"),
        frontmatter={"title": title},
        body=body,
        content_hash="test_hash",
    )


class TestClassifierAgent:
    def test_classify_one_parses_valid_json(self):
        agent = ClassifierAgent(api_key="test-key")
        response = json.dumps({
            "category": "programming",
            "tags": ["python", "async"],
            "confidence": 0.95,
        })
        with patch.object(agent, "ask_claude", return_value=response):
            entry = make_entry("Async Python", "async await coroutines")
            result = agent._classify_one(entry)
            assert result["category"] == "programming"
            assert result["tags"] == ["python", "async"]
            assert result["confidence"] == 0.95

    def test_classify_one_handles_markdown_json(self):
        agent = ClassifierAgent(api_key="test-key")
        response = "```json\n" + json.dumps({
            "category": "devops",
            "tags": ["docker"],
            "confidence": 0.8,
        }) + "\n```"
        with patch.object(agent, "ask_claude", return_value=response):
            entry = make_entry("Docker", "containers and images")
            result = agent._classify_one(entry)
            assert result["category"] == "devops"

    def test_classify_one_defaults_on_missing_fields(self):
        agent = ClassifierAgent(api_key="test-key")
        response = json.dumps({})
        with patch.object(agent, "ask_claude", return_value=response):
            entry = make_entry("Empty", "content")
            result = agent._classify_one(entry)
            assert result["category"] == "uncategorized"
            assert result["tags"] == []
            assert result["confidence"] == 0.0

    def test_prepare_content_truncates_long_body(self):
        agent = ClassifierAgent(api_key="test-key")
        long_body = "x" * 5000
        entry = make_entry("Long Note", long_body)
        prepared = agent._prepare_content(entry)
        assert "Title:" in prepared
        assert len(prepared) < 5000  # should be truncated

    def test_system_prompt_is_defined(self):
        agent = ClassifierAgent(api_key="test-key")
        assert agent.SYSTEM_PROMPT
        assert "category" in agent.SYSTEM_PROMPT.lower()
