"""Predefined job templates for scheduled tasks."""

import asyncio
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from pkbo.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class JobResult:
    """Result of a scheduled job execution."""

    job_name: str
    success: bool
    message: str
    entries_processed: int = 0


class JobRunner:
    """Manages and executes predefined pipeline jobs."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._jobs: dict[str, Callable] = {}
        self._register_default_jobs()

    def _register_default_jobs(self) -> None:
        """Register built-in job templates."""
        self._jobs["full_organization"] = self.full_organization
        self._jobs["classify_incoming"] = self.classify_incoming
        self._jobs["dedup_scan"] = self.dedup_scan
        self._jobs["rebuild_embeddings"] = self.rebuild_embeddings

    def get(self, name: str) -> Optional[Callable]:
        return self._jobs.get(name)

    def list_jobs(self) -> list[str]:
        return list(self._jobs.keys())

    async def full_organization(self) -> JobResult:
        """Run the complete organization pipeline (all enabled stages)."""
        return await self._run_pipeline("full_organization", full=True)

    async def classify_incoming(self) -> JobResult:
        """Classify only new or unclassified notes."""
        return await self._run_pipeline("classify_incoming", full=False, only_stage="classify")

    async def dedup_scan(self) -> JobResult:
        """Run deduplication scan over the entire knowledge base."""
        return await self._run_pipeline("dedup_scan", full=True, only_stage="dedup")

    async def rebuild_embeddings(self) -> JobResult:
        """Rebuild all embeddings from scratch."""
        return await self._run_pipeline("rebuild_embeddings", full=True, only_stage="embed")

    async def _run_pipeline(
        self,
        job_name: str,
        full: bool = False,
        only_stage: Optional[str] = None,
    ) -> JobResult:
        """Internal helper to run the pipeline from within a job."""
        try:
            from pkbo.core.kb import KnowledgeBase
            from pkbo.core.state import ProcessingState

            kb = KnowledgeBase(self.settings.kb_path)
            kb.scan()

            entries = kb.all()
            if not entries:
                return JobResult(
                    job_name=job_name,
                    success=True,
                    message="No entries to process",
                    entries_processed=0,
                )

            # Build pipeline context and run
            from pkbo.core.pipeline import Pipeline, PipelineContext
            from pkbo.agents.classifier import ClassifierAgent
            from pkbo.agents.summarizer import SummarizerAgent

            state = ProcessingState(self.settings.kb_path)
            ctx = PipelineContext(
                settings=self.settings,
                kb=kb,
                state=state,
                dry_run=False,
            )

            # Build stages based on what's needed
            stages = []
            enabled = self.settings.pipeline

            if only_stage is None or only_stage == "classify":
                if enabled.classify:
                    stages.append(ClassifierAgent(
                        api_key=self.settings.anthropic_api_key,
                        model=self.settings.anthropic_model,
                    ))

            if only_stage is None or only_stage == "summarize":
                if enabled.summarize:
                    stages.append(SummarizerAgent(
                        api_key=self.settings.anthropic_api_key,
                        model=self.settings.anthropic_model,
                    ))

            pipeline = Pipeline(stages, ctx)
            pending = pipeline.get_pending_entries(entries, [s.name for s in stages], full=full)
            processed = await pipeline.execute(pending)
            state.flush()

            return JobResult(
                job_name=job_name,
                success=True,
                message=f"Processed {len(processed)} entries",
                entries_processed=len(processed),
            )

        except Exception as e:
            logger.error("Job '%s' failed: %s", job_name, e, exc_info=True)
            return JobResult(
                job_name=job_name,
                success=False,
                message=str(e),
            )
