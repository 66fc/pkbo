"""Cross-note linking agent: discovers connections between notes."""

import json
import logging
from typing import Any, List, Optional

from pkbo.agents.base import BaseAgent, ParseError
from pkbo.core.entry import KnowledgeEntry
from pkbo.embeddings.search import find_similar

logger = logging.getLogger(__name__)


class LinkerAgent(BaseAgent):
    """Discovers cross-note connections using embeddings + Claude evaluation."""

    name = "link"

    SYSTEM_PROMPT = """You are a knowledge management assistant. Your task is to evaluate whether two notes are meaningfully related.

Given the contents of Note A and Note B, determine:
1. Whether they are related (true/false)
2. If related, a brief description of the relationship (1 sentence)
3. Whether a bidirectional wikilink should be created (true/false)

A meaningful relationship means they share concepts, one builds on the other, they cover the same topic from different angles, or one is a prerequisite to understanding the other.

Output ONLY valid JSON:
{"related": bool, "relationship": "string describing the connection", "suggested_bidirectional_link": bool}"""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        top_k: int = 10,
        min_candidates: int = 2,
    ):
        super().__init__(api_key, model)
        self.top_k = top_k
        self.min_candidates = min_candidates

    async def run(
        self, entries: list[KnowledgeEntry], ctx: Any, auto_add: bool = False, **kwargs: Any
    ) -> list[KnowledgeEntry]:
        """For each entry, find similar candidates and evaluate connections."""
        total = len(entries)
        total_links_created = 0

        for i, entry in enumerate(entries, 1):
            logger.info("[%d/%d] Linking: %s", i, total, entry.display_name)

            # Step 1: Find candidate similar notes via embedding search
            candidates = find_similar(
                entry_path=str(entry.relative_path),
                kb=ctx.kb,
                embedder=ctx.get_embedder(),
                store=ctx.get_embedding_store(),
                top_k=self.top_k,
            )

            if len(candidates) < self.min_candidates:
                logger.info("  -> Not enough candidates (%d), skipping", len(candidates))
                continue

            # Step 2: Evaluate each candidate pair with Claude
            new_links = []
            for candidate in candidates[:self.top_k]:
                other_entry = ctx.kb.get(candidate.path)
                if not other_entry:
                    continue

                # Skip if already linked
                other_wikilink = f"[[{other_entry.title}]]"
                if other_wikilink in entry.links:
                    continue

                try:
                    result = self._evaluate_pair(entry, other_entry)
                    if result["related"]:
                        new_links.append(other_wikilink)
                        logger.info(
                            "  -> Linked to '%s': %s",
                            other_entry.title,
                            result["relationship"][:60],
                        )
                except (ParseError, Exception) as e:
                    logger.warning("  -> Pair evaluation failed: %s", e)

            # Step 3: Update frontmatter with new links
            if new_links and auto_add and not ctx.dry_run:
                updated_links = list(set(entry.links + new_links))
                ctx.kb.update_frontmatter(entry, {"links": updated_links})
                total_links_created += len(new_links)
            elif new_links:
                logger.info("  -> %d links discovered (use --auto to save):", len(new_links))
                for link in new_links:
                    logger.info("     %s", link)

        logger.info("Link complete: %d total links discovered", total_links_created)
        return entries

    def _evaluate_pair(
        self, entry_a: KnowledgeEntry, entry_b: KnowledgeEntry
    ) -> dict:
        """Evaluate whether two entries are related."""
        content = self._prepare_pair_content(entry_a, entry_b)
        response = self.ask_claude(self.SYSTEM_PROMPT, content)

        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            parsed = self._extract_json(response)
            data = json.loads(parsed)

        return {
            "related": data.get("related", False),
            "relationship": data.get("relationship", ""),
            "suggested_bidirectional_link": data.get("suggested_bidirectional_link", False),
        }

    def _prepare_pair_content(
        self, entry_a: KnowledgeEntry, entry_b: KnowledgeEntry
    ) -> str:
        """Prepare content for pairwise evaluation prompt."""
        # Truncate each body to keep prompt reasonable
        body_a = entry_a.body[:2000] if len(entry_a.body) > 2000 else entry_a.body
        body_b = entry_b.body[:2000] if len(entry_b.body) > 2000 else entry_b.body

        return f"""--- Note A ---
Title: {entry_a.title}
Tags: {', '.join(entry_a.tags) if entry_a.tags else 'none'}
Content:
{body_a}

--- Note B ---
Title: {entry_b.title}
Tags: {', '.join(entry_b.tags) if entry_b.tags else 'none'}
Content:
{body_b}"""
