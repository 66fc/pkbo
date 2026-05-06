"""Deduplication agent: detects near-duplicate notes using embedding similarity + Claude."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from pkbo.agents.base import BaseAgent, ParseError
from pkbo.core.entry import KnowledgeEntry

logger = logging.getLogger(__name__)


class MergeSuggestion:
    """A merge suggestion for a pair of near-duplicate notes."""

    def __init__(
        self,
        note_a: str,
        note_b: str,
        title_a: str,
        title_b: str,
        similarity: float,
        is_duplicate: bool,
        confidence: float,
        recommendation: str,
        suggested_merged_title: str,
        explanation: str,
    ):
        self.note_a = note_a
        self.note_b = note_b
        self.title_a = title_a
        self.title_b = title_b
        self.similarity = similarity
        self.is_duplicate = is_duplicate
        self.confidence = confidence
        self.recommendation = recommendation
        self.suggested_merged_title = suggested_merged_title
        self.explanation = explanation

    def to_dict(self) -> dict:
        return {
            "note_a": self.note_a,
            "note_b": self.note_b,
            "title_a": self.title_a,
            "title_b": self.title_b,
            "cosine_similarity": round(self.similarity, 4),
            "is_duplicate": self.is_duplicate,
            "confidence": round(self.confidence, 4),
            "recommendation": self.recommendation,
            "suggested_merged_title": self.suggested_merged_title,
            "explanation": self.explanation,
        }


class DeduplicatorAgent(BaseAgent):
    """Detects near-duplicate notes using two-pass approach.

    Pass 1: Embedding cosine similarity pre-filter.
    Pass 2: Claude evaluates surviving pairs for precise duplicate detection.
    """

    name = "dedup"

    SYSTEM_PROMPT = """You are a knowledge management assistant. Your task is to determine whether two notes are duplicates or near-duplicates.

Evaluate:
1. Are the notes covering the same topic with substantial content overlap? (is_duplicate)
2. How confident are you? (confidence: 0.0 to 1.0)
3. What action should be taken? (recommendation: "merge", "keep_both", "review")
   - "merge": high overlap, one note can absorb the other
   - "keep_both": related but distinct enough to keep separate
   - "review": unclear, needs human judgment
4. If merging, what should the merged title be?
5. A brief explanation of your reasoning (1-2 sentences).

Output ONLY valid JSON:
{"is_duplicate": bool, "confidence": number, "recommendation": "merge|keep_both|review", "suggested_merged_title": "string", "explanation": "string"}"""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        similarity_threshold: float = 0.92,
        max_pairs_per_run: int = 50,
    ):
        super().__init__(api_key, model)
        self.similarity_threshold = similarity_threshold
        self.max_pairs_per_run = max_pairs_per_run

    async def run(
        self, entries: list[KnowledgeEntry], ctx: Any, **kwargs: Any
    ) -> list[KnowledgeEntry]:
        """Detect duplicate pairs and generate a merge report."""
        total = len(entries)
        if total < 2:
            logger.info("Too few entries for dedup (need >= 2)")
            return entries

        # Step 1: Compute all pairwise cosine similarities
        embedder = ctx.get_embedder()
        logger.info("Computing embeddings for %d entries...", total)
        bodies = [e.body[:5000] for e in entries]
        vectors = embedder.embed(bodies)
        vectors_np = np.array(vectors)

        # Step 2: Find candidate pairs above threshold
        candidates = self._find_candidate_pairs(entries, vectors_np)
        logger.info("Found %d candidate pairs (sim >= %.2f)", len(candidates), self.similarity_threshold)

        if not candidates:
            logger.info("No duplicate candidates found")
            return entries

        # Limit pairs per run
        candidates = candidates[:self.max_pairs_per_run]

        # Step 3: Claude evaluates each candidate pair
        suggestions: list[MergeSuggestion] = []
        for i, (entry_a, entry_b, sim) in enumerate(candidates, 1):
            logger.info("[%d/%d] Evaluating: %s <-> %s", i, len(candidates),
                        entry_a.display_name, entry_b.display_name)

            try:
                result = self._evaluate_pair(entry_a, entry_b, sim)
                suggestions.append(result)
            except (ParseError, Exception) as e:
                logger.warning("  -> Evaluation failed: %s", e)

        # Step 4: Write merge report
        self._write_report(suggestions, ctx.settings.merge_report_path)

        duplicates = [s for s in suggestions if s.is_duplicate]
        logger.info(
            "Dedup complete: %d pairs evaluated, %d duplicates found",
            len(suggestions), len(duplicates),
        )

        return entries

    def _find_candidate_pairs(
        self, entries: list[KnowledgeEntry], vectors: np.ndarray
    ) -> list[tuple[KnowledgeEntry, KnowledgeEntry, float]]:
        """Find pairs with cosine similarity above threshold."""
        # Compute pairwise cosine similarities (vectors are already normalized)
        sim_matrix = np.dot(vectors, vectors.T)
        n = sim_matrix.shape[0]

        candidates = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = sim_matrix[i, j]
                if sim >= self.similarity_threshold:
                    candidates.append((entries[i], entries[j], float(sim)))

        # Sort by similarity descending
        candidates.sort(key=lambda x: -x[2])
        return candidates

    def _evaluate_pair(
        self, entry_a: KnowledgeEntry, entry_b: KnowledgeEntry, similarity: float
    ) -> MergeSuggestion:
        """Evaluate a candidate pair with Claude."""
        content = self._prepare_pair_content(entry_a, entry_b)
        response = self.ask_claude(self.SYSTEM_PROMPT, content)

        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            parsed = self._extract_json(response)
            data = json.loads(parsed)

        return MergeSuggestion(
            note_a=str(entry_a.relative_path),
            note_b=str(entry_b.relative_path),
            title_a=entry_a.title,
            title_b=entry_b.title,
            similarity=similarity,
            is_duplicate=data.get("is_duplicate", False),
            confidence=data.get("confidence", 0.5),
            recommendation=data.get("recommendation", "review"),
            suggested_merged_title=data.get("suggested_merged_title", ""),
            explanation=data.get("explanation", ""),
        )

    def _prepare_pair_content(
        self, entry_a: KnowledgeEntry, entry_b: KnowledgeEntry
    ) -> str:
        """Prepare content for the dedup evaluation prompt."""
        body_a = entry_a.body[:3000] if len(entry_a.body) > 3000 else entry_a.body
        body_b = entry_b.body[:3000] if len(entry_b.body) > 3000 else entry_b.body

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

    def _write_report(self, suggestions: list[MergeSuggestion], report_path: Path) -> None:
        """Write the merge report to disk."""
        report = {
            "generated_at": datetime.now().isoformat(),
            "total_pairs_evaluated": len(suggestions),
            "duplicates_found": sum(1 for s in suggestions if s.is_duplicate),
            "suggestions": [s.to_dict() for s in suggestions],
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Merge report written to: %s", report_path)
