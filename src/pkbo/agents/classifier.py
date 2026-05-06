"""Auto-classification agent: assigns categories and tags to notes."""

import json
import logging
from typing import Any, Optional

from pkbo.agents.base import BaseAgent, ParseError
from pkbo.core.entry import KnowledgeEntry

logger = logging.getLogger(__name__)


class ClassifierAgent(BaseAgent):
    """Uses Claude to auto-assign category and tags to knowledge entries."""

    name = "classify"

    SYSTEM_PROMPT = """You are a knowledge management assistant. Your task is to read a note and assign:
1. A single category (e.g., programming, devops, design, research, personal, finance, health, writing, etc.)
2. Up to 5 specific, useful tags

Rules:
- The category should be broad (1 word preferred)
- Tags should be specific and reusable across notes
- Use lowercase, hyphenated multi-word tags (e.g., "machine-learning", "async-programming")
- Consider the note's content, not just the title
- If the note is too short to categorize, set category to "uncategorized" and tags to []

Output ONLY valid JSON matching this exact schema, no other text:
{"category": "string", "tags": ["string", ...], "confidence": number}"""

    async def run(self, entries: list[KnowledgeEntry], ctx: Any, **kwargs: Any) -> list[KnowledgeEntry]:
        """Classify all entries, updating their frontmatter with category and tags."""
        total = len(entries)
        for i, entry in enumerate(entries, 1):
            logger.info("[%d/%d] Classifying: %s", i, total, entry.display_name)

            try:
                result = self._classify_one(entry)
                if not ctx.dry_run:
                    ctx.kb.update_frontmatter(entry, {
                        "category": result["category"],
                        "tags": result["tags"],
                    })
                logger.info(
                    "  -> category=%s tags=%s confidence=%.2f",
                    result["category"],
                    result["tags"],
                    result["confidence"],
                )
            except (ParseError, Exception) as e:
                logger.warning("  -> Classification failed: %s", e)

        return entries

    def _classify_one(self, entry: KnowledgeEntry) -> dict:
        """Classify a single entry."""
        content = self._prepare_content(entry)
        response = self.ask_claude(self.SYSTEM_PROMPT, content)

        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            parsed = self._extract_json(response)
            data = json.loads(parsed)

        return {
            "category": data.get("category", "uncategorized"),
            "tags": data.get("tags", [])[:5],
            "confidence": data.get("confidence", 0.0),
        }

    def _prepare_content(self, entry: KnowledgeEntry) -> str:
        """Prepare entry content for the classification prompt."""
        # Include title and body, trim if too long
        body = entry.body
        if len(body) > 4000:
            body = body[:2000] + "\n...\n" + body[-2000:]

        return f"Title: {entry.title}\n\nContent:\n{body}"
