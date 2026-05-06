"""Tests for DeduplicatorAgent."""

import json
from pathlib import Path
from unittest.mock import patch

from pkbo.agents.deduplicator import DeduplicatorAgent, MergeSuggestion
from pkbo.core.entry import KnowledgeEntry


def make_entry(rel_path: str, title: str, body: str) -> KnowledgeEntry:
    return KnowledgeEntry(
        relative_path=Path(rel_path),
        absolute_path=Path(f"/kb/{rel_path}"),
        frontmatter={"title": title},
        body=body,
        content_hash="hash_" + rel_path,
    )


class TestDeduplicatorAgent:
    def test_find_candidate_pairs(self):
        agent = DeduplicatorAgent(api_key="test-key", similarity_threshold=0.8)
        entries = [
            make_entry("a.md", "Note A", "python async programming patterns guide"),
            make_entry("b.md", "Note B", "python async programming tutorial"),
            make_entry("c.md", "Note C", "car engine maintenance repair"),
        ]

        import numpy as np
        # Simulate embedding vectors - a and b close, c far
        vectors = np.array([
            [1.0, 0.0],
            [0.9, 0.1],  # close to [1,0]
            [0.0, 1.0],  # far from [1,0]
        ])

        candidates = agent._find_candidate_pairs(entries, vectors)
        assert len(candidates) >= 1
        # a and b should be detected as similar
        paths_in_candidates = {str(c[0].relative_path) + str(c[1].relative_path) for c in candidates}
        assert any("a.md" in p and "b.md" in p for p in paths_in_candidates)

    def test_evaluate_pair(self):
        agent = DeduplicatorAgent(api_key="test-key")
        response = json.dumps({
            "is_duplicate": True,
            "confidence": 0.95,
            "recommendation": "merge",
            "suggested_merged_title": "Unified Note",
            "explanation": "These notes cover the same topic.",
        })
        with patch.object(agent, "ask_claude", return_value=response):
            entry_a = make_entry("a.md", "Async Python", "async await")
            entry_b = make_entry("b.md", "Python Async", "await async")
            suggestion = agent._evaluate_pair(entry_a, entry_b, 0.94)

            assert isinstance(suggestion, MergeSuggestion)
            assert suggestion.is_duplicate is True
            assert suggestion.recommendation == "merge"
            assert suggestion.suggested_merged_title == "Unified Note"

    def test_write_report(self, tmp_path):
        agent = DeduplicatorAgent(api_key="test-key")
        suggestions = [
            MergeSuggestion(
                note_a="a.md", note_b="b.md",
                title_a="A", title_b="B",
                similarity=0.95, is_duplicate=True, confidence=0.9,
                recommendation="merge",
                suggested_merged_title="Merged",
                explanation="Same content",
            ),
        ]
        report_path = tmp_path / "merge_report.json"
        agent._write_report(suggestions, report_path)
        assert report_path.exists()

        report = json.loads(report_path.read_text())
        assert report["total_pairs_evaluated"] == 1
        assert report["duplicates_found"] == 1
