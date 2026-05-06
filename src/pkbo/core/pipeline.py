"""Pipeline orchestrator for running organization stages in sequence."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from pkbo.core.config import Settings
from pkbo.core.entry import KnowledgeEntry
from pkbo.core.kb import KnowledgeBase
from pkbo.core.state import ProcessingState

if TYPE_CHECKING:
    from pkbo.embeddings.embedder import TFIDFEmbedder
    from pkbo.embeddings.store import SimpleVectorStore

logger = logging.getLogger(__name__)


class PipelineStage(ABC):
    """Abstract base for a processing stage in the pipeline."""

    name: str = "unnamed"

    @abstractmethod
    async def run(
        self,
        entries: list[KnowledgeEntry],
        ctx: "PipelineContext",
    ) -> list[KnowledgeEntry]:
        """Process entries and return them (possibly modified)."""


@dataclass
class PipelineContext:
    """Shared context passed through pipeline stages."""

    settings: Settings
    kb: KnowledgeBase
    state: ProcessingState
    dry_run: bool = False
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__))
    embedder: Any = None
    store: Any = None

    def get_embedder(self):
        """Get the TF-IDF embedder, if attached."""
        return self.embedder

    def get_embedding_store(self):
        """Get the vector store, if attached."""
        return self.store

    def get_pending_entries(
        self,
        entries: list[KnowledgeEntry],
        enabled_stages: list[str],
        full: bool = False,
    ) -> list[KnowledgeEntry]:
        """Filter entries to only those needing processing.

        Incremental mode: skip entries where hash matches and all stages completed.
        Full mode: return all entries.
        """
        if full:
            return entries

        pending = []
        for entry in entries:
            pending_stages = self.state.needs_processing(
                str(entry.relative_path),
                entry.content_hash,
                enabled_stages,
            )
            if pending_stages:
                pending.append(entry)

        skipped = len(entries) - len(pending)
        if skipped > 0:
            self.logger.info("Incremental: skipping %d unchanged entries", skipped)

        return pending


class Pipeline:
    """Executes a sequence of PipelineStage objects on knowledge base entries.

    Supports:
    - Running all stages in order
    - Running a single named stage
    - Incremental processing (skip unchanged files)
    - Full reprocessing (ignore state)
    """

    def __init__(self, stages: list[PipelineStage], ctx: PipelineContext):
        self.stages = stages
        self.ctx = ctx

    async def execute(self, entries: list[KnowledgeEntry]) -> list[KnowledgeEntry]:
        """Run all stages sequentially.

        Each stage receives the output of the previous stage.
        """
        current = entries
        for stage in self.stages:
            self.ctx.logger.info("Running stage: %s (entries=%d)", stage.name, len(current))
            current = await stage.run(current, self.ctx)
            self.ctx.logger.info("Stage %s complete: %d entries", stage.name, len(current))
        return current

    async def execute_stage(
        self, stage_name: str, entries: list[KnowledgeEntry]
    ) -> list[KnowledgeEntry]:
        """Run a single named stage."""
        for stage in self.stages:
            if stage.name == stage_name:
                self.ctx.logger.info("Running single stage: %s", stage.name)
                return await stage.run(entries, self.ctx)

        available = [s.name for s in self.stages]
        raise ValueError(f"Unknown stage '{stage_name}'. Available: {available}")

    def get_pending_entries(
        self,
        entries: list[KnowledgeEntry],
        enabled_stages: list[str],
        full: bool = False,
    ) -> list[KnowledgeEntry]:
        """Filter entries to only those needing processing.

        Incremental mode: skip entries where hash matches and all stages completed.
        Full mode: return all entries.
        """
        if full:
            return entries

        pending = []
        for entry in entries:
            pending_stages = self.ctx.state.needs_processing(
                str(entry.relative_path),
                entry.content_hash,
                enabled_stages,
            )
            if pending_stages:
                pending.append(entry)

        skipped = len(entries) - len(pending)
        if skipped > 0:
            self.ctx.logger.info("Incremental: skipping %d unchanged entries", skipped)

        return pending
