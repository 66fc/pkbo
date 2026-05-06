"""Auto-summarization agent: generates TL;DR summaries for long notes."""

import json
import logging
from typing import Any

from pkbo.agents.base import BaseAgent, ParseError
from pkbo.core.entry import KnowledgeEntry

logger = logging.getLogger(__name__)


class SummarizerAgent(BaseAgent):
    """Uses Claude to generate concise TL;DR summaries for long documents."""

    name = "summarize"

    SYSTEM_PROMPT = """You are a knowledge management assistant. Your task is to write a concise summary of a note.

Rules:
- Write 2-4 sentences in plain English
- Capture the key ideas and main topics
- Do NOT repeat the title
- Be specific, not generic ("This note discusses..." is too vague)

Output ONLY valid JSON:
{"summary": "string"}"""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        threshold_tokens: int = 500,
    ):
        super().__init__(api_key, model)
        self.threshold_tokens = threshold_tokens

    async def run(
        self, entries: list[KnowledgeEntry], ctx: Any, force: bool = False, **kwargs: Any
    ) -> list[KnowledgeEntry]:
        """Summarize entries that exceed the token threshold.

        Skips entries that already have a summary unless force=True.
        """
        total = len(entries)
        skipped = 0
        processed = 0

        for i, entry in enumerate(entries, 1):
            token_count = self.count_tokens(entry.body)

            # Skip if below threshold
            if token_count < self.threshold_tokens:
                skipped += 1
                continue

            # Skip if already has summary (unless forced)
            if entry.summary and not force:
                skipped += 1
                continue

            logger.info("[%d/%d] Summarizing: %s (tokens=%d)", i, total, entry.display_name, token_count)
            processed += 1

            try:
                result = self._summarize_one(entry)
                if not ctx.dry_run:
                    ctx.kb.update_frontmatter(entry, {"summary": result["summary"]})
                logger.info("  -> summary=%s", result["summary"][:80])
            except (ParseError, Exception) as e:
                logger.warning("  -> Summarization failed: %s", e)

        logger.info("Summarize complete: %d processed, %d skipped", processed, skipped)
        return entries

    def _summarize_one(self, entry: KnowledgeEntry) -> dict:
        """Generate summary for a single entry."""
        content = self._prepare_content(entry)
        response = self.ask_claude(self.SYSTEM_PROMPT, content)

        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            parsed = self._extract_json(response)
            data = json.loads(parsed)

        return {"summary": data.get("summary", "")}

    def _prepare_content(self, entry: KnowledgeEntry) -> str:
        """Prepare entry content for summarization."""
        body = entry.body
        # If very long, take first and last parts
        if len(body) > 8000:
            body = body[:4000] + "\n[...]\n" + body[-4000:]

        return f"Title: {entry.title}\n\nContent:\n{body}"
