"""CLI subcommand implementations for PKBO (fully wired)."""

import asyncio
import json
import logging
from pathlib import Path

import click

from pkbo.cli.utils import (
    confirm_action,
    console,
    create_progress,
    display_entry,
    display_search_results,
    display_stats_table,
    echo_error,
    echo_info,
    echo_success,
    echo_warning,
)

logger = logging.getLogger(__name__)


def _get_context(ctx: click.Context):
    """Build a pipeline context from CLI state. Returns None if settings not loaded."""
    settings = ctx.obj.get("settings")
    if not settings:
        echo_error("No config loaded. Set ANTHROPIC_API_KEY and run 'pkbo init <kb-path>' first.")
        return None

    from pkbo.core.kb import KnowledgeBase
    from pkbo.core.state import ProcessingState
    from pkbo.core.pipeline import PipelineContext
    from pkbo.embeddings.embedder import TFIDFEmbedder
    from pkbo.embeddings.store import SimpleVectorStore

    kb = KnowledgeBase(settings.kb_path)

    # Embedder
    embedder_path = settings.kb_path / ".pkbo_embedder.json"
    embedder = TFIDFEmbedder()
    if embedder_path.exists():
        embedder.load(embedder_path)

    # Vector store
    store = SimpleVectorStore(
        persist_dir=settings.kb_path / ".pkbo_vectors",
        collection_name="pkbo_kb",
    )

    # State
    state = ProcessingState(settings.kb_path)

    ctx_obj = PipelineContext(
        settings=settings,
        kb=kb,
        state=state,
        dry_run=ctx.obj.get("dry_run", False),
        embedder=embedder,
        store=store,
    )

    return ctx_obj


@click.command()
@click.argument("kb_path", type=click.Path())
def init(kb_path: str) -> None:
    """Initialize a new knowledge base directory."""
    from pkbo.core.config import Settings

    kb = Path(kb_path).expanduser().resolve()
    if kb.exists():
        if not confirm_action(f"Directory '{kb}' already exists. Use it as KB?", default=True):
            return
    else:
        kb.mkdir(parents=True)
        echo_success(f"Created knowledge base directory: {kb}")

    config_dir = Settings.create_default_config_dir()
    default_config = config_dir / "config.yaml"

    if not default_config.exists():
        default_config.write_text(f"""# PKBO Configuration
kb_path: "{kb}"
anthropic_api_key: "${{ANTHROPIC_API_KEY}}"
anthropic_model: "claude-sonnet-4-6"
embedding:
  backend: "local"
  model: "tfidf"
pipeline:
  incremental: true
  classify: true
  embed: true
  summarize: true
  link: true
  dedup: true
  dedup_similarity_threshold: 0.92
  summary_token_threshold: 500
schedule: []
merge_report_path: "{kb.as_posix().replace(':', '')}/merge_report.json"
logging:
  level: "INFO"
  json_file: null
""", encoding="utf-8")
        echo_success(f"Created default config: {default_config}")

    echo_success(f"Knowledge base initialized at: {kb}")
    echo_info("Set ANTHROPIC_API_KEY environment variable before running organize/classify.")
    echo_info(f"Edit config at: {default_config}")


@click.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show knowledge base statistics."""
    pctx = _get_context(ctx)
    if not pctx:
        return
    pctx.kb.scan()

    # Also show embedding store status
    store = pctx.get_embedding_store()
    embed_count = store.count() if store else 0

    display_stats_table(pctx.kb.stats)
    console.print(f"\n[dim]Embedded entries: {embed_count}[/dim]")
    console.print(f"[dim]Processing state tracked: {pctx.state.total_tracked()}[/dim]")


@click.command()
@click.option("--title", help="Note title")
@click.option("--content", "body", help="Note content (body)")
@click.option("--tags", help="Comma-separated tags")
@click.option("--category", help="Note category")
@click.option("--file", "file_path", type=click.Path(exists=True), help="Import from existing file")
@click.argument("rel_path", type=click.Path(), required=False)
@click.pass_context
def add(
    ctx: click.Context,
    title: str | None,
    body: str | None,
    tags: str | None,
    category: str | None,
    file_path: str | None,
    rel_path: str | None,
) -> None:
    """Add a new note to the knowledge base."""
    pctx = _get_context(ctx)
    if not pctx:
        return

    if file_path:
        src = Path(file_path).expanduser()
        body = src.read_text(encoding="utf-8")
        if not title:
            title = src.stem

    if not body and not title:
        echo_error("Provide --title/--content or --file")
        return

    if not title:
        title = "Untitled"

    # Determine path
    if rel_path:
        target_path = Path(rel_path)
    else:
        safe_name = title.lower().replace(" ", "-").replace("/", "-")
        target_path = Path(f"{safe_name}.md")

    full_path = pctx.settings.kb_path / target_path
    full_path.parent.mkdir(parents=True, exist_ok=True)

    # Build frontmatter + body
    from datetime import datetime
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    fm = {
        "title": title,
        "tags": tag_list,
        "created": datetime.now().isoformat(),
    }
    if category:
        fm["category"] = category

    from pkbo.storage.frontmatter import FrontmatterManager
    content = FrontmatterManager.emit(fm, body or "")
    full_path.write_text(content, encoding="utf-8")
    echo_success(f"Created: {target_path}")


@click.command()
@click.option("--full", is_flag=True, help="Reprocess all notes (ignore incremental state)")
@click.option("--stage", help="Run only a specific stage (classify, embed, summarize, link, dedup)")
@click.option("--dry-run", is_flag=True, help="Preview without writing changes")
@click.pass_context
def organize(ctx: click.Context, full: bool, stage: str | None, dry_run: bool) -> None:
    """Run the full organization pipeline on the knowledge base."""
    pctx = _get_context(ctx)
    if not pctx:
        return

    pctx.dry_run = dry_run
    pctx.kb.scan()
    entries = pctx.kb.all()

    if not entries:
        echo_warning("No entries found in knowledge base.")
        return

    echo_info(f"Found {len(entries)} entries.")

    # Determine stages to run
    enabled = pctx.settings.pipeline
    stage_names = []

    if stage:
        stage_names = [stage]
    else:
        if enabled.classify:
            stage_names.append("classify")
        if enabled.embed:
            stage_names.append("embed")
        if enabled.summarize:
            stage_names.append("summarize")
        if enabled.link:
            stage_names.append("link")
        if enabled.dedup:
            stage_names.append("dedup")

    if not stage_names:
        echo_warning("No pipeline stages enabled in config.")
        return

    asyncio.run(_run_pipeline(pctx, entries, stage_names, full))


async def _run_pipeline(pctx, entries: list, stage_names: list[str], full: bool) -> None:
    """Execute pipeline stages asynchronously."""
    total = len(entries)

    # ---- Embedding Stage ----
    if "embed" in stage_names:
        embedder = pctx.get_embedder()
        store = pctx.get_embedding_store()

        # Fit embedder on all entries if not fitted
        if not embedder._fitted:
            bodies = [e.body for e in entries]
            embedder.fit(bodies)
            embedder_path = pctx.settings.kb_path / ".pkbo_embedder.json"
            embedder.save(embedder_path)

        # Filter pending if incremental
        pending = pctx.get_pending_entries(entries, ["embed"], full=full) if pctx.settings.pipeline.incremental else entries

        if pending:
            echo_info(f"Embedding {len(pending)} entries...")
            with create_progress("Embedding") as progress:
                task = progress.add_task("Embedding", total=len(pending))
                count = store.upsert_batch(pending, embedder, force=True)
                progress.update(task, completed=len(pending))

            # Mark processed
            for e in pending:
                pctx.state.mark_processed(str(e.relative_path), e.content_hash, ["embed"])
            pctx.state.flush()
            echo_success(f"Embedded {count} entries.")
        else:
            echo_info("All entries already embedded (incremental mode).")

    # ---- Classify Stage ----
    if "classify" in stage_names:
        from pkbo.agents.classifier import ClassifierAgent

        agent = ClassifierAgent(
            api_key=pctx.settings.anthropic_api_key,
            model=pctx.settings.anthropic_model,
        )
        pending = pctx.get_pending_entries(entries, ["classify"], full=full) if pctx.settings.pipeline.incremental else entries

        if pending:
            echo_info(f"Classifying {len(pending)} entries...")
            await agent.run(pending, pctx)
            for e in pending:
                pctx.state.mark_processed(str(e.relative_path), e.content_hash, ["classify"])
            pctx.state.flush()
        else:
            echo_info("All entries already classified (incremental mode).")

    # ---- Summarize Stage ----
    if "summarize" in stage_names:
        from pkbo.agents.summarizer import SummarizerAgent

        agent = SummarizerAgent(
            api_key=pctx.settings.anthropic_api_key,
            model=pctx.settings.anthropic_model,
            threshold_tokens=pctx.settings.pipeline.summary_token_threshold,
        )
        pending = pctx.get_pending_entries(entries, ["summarize"], full=full) if pctx.settings.pipeline.incremental else entries

        if pending:
            echo_info(f"Summarizing up to {len(pending)} entries...")
            await agent.run(pending, pctx)
            for e in pending:
                pctx.state.mark_processed(str(e.relative_path), e.content_hash, ["summarize"])
            pctx.state.flush()
        else:
            echo_info("All entries already summarized (incremental mode).")

    # ---- Link Stage ----
    if "link" in stage_names:
        from pkbo.agents.linker import LinkerAgent

        agent = LinkerAgent(
            api_key=pctx.settings.anthropic_api_key,
            model=pctx.settings.anthropic_model,
        )
        pending = pctx.get_pending_entries(entries, ["link"], full=full) if pctx.settings.pipeline.incremental else entries

        if pending:
            echo_info(f"Discovering links for {len(pending)} entries...")
            await agent.run(pending, pctx, auto_add=not pctx.dry_run)
            for e in pending:
                pctx.state.mark_processed(str(e.relative_path), e.content_hash, ["link"])
            pctx.state.flush()
        else:
            echo_info("All entries already linked (incremental mode).")

    # ---- Dedup Stage ----
    if "dedup" in stage_names:
        from pkbo.agents.deduplicator import DeduplicatorAgent

        agent = DeduplicatorAgent(
            api_key=pctx.settings.anthropic_api_key,
            model=pctx.settings.anthropic_model,
            similarity_threshold=pctx.settings.pipeline.dedup_similarity_threshold,
        )
        echo_info(f"Scanning for duplicates...")
        await agent.run(entries, pctx)

    pctx.state.mark_full_scan()
    echo_success("Organization complete!")


@click.command()
@click.option("--all", "all_notes", is_flag=True, help="Classify all notes")
@click.option("--dry-run", is_flag=True, help="Preview classifications without saving")
@click.argument("rel_path", type=click.Path(), required=False)
@click.pass_context
def classify(ctx: click.Context, all_notes: bool, dry_run: bool, rel_path: str | None) -> None:
    """Auto-assign categories and tags to notes using AI."""
    pctx = _get_context(ctx)
    if not pctx:
        return
    pctx.dry_run = dry_run
    pctx.kb.scan()

    if rel_path:
        entry = pctx.kb.get(rel_path)
        if not entry:
            echo_error(f"Entry not found: {rel_path}")
            return
        entries = [entry]
    elif all_notes:
        entries = pctx.kb.all()
    else:
        echo_error("Specify a path or use --all")
        return

    from pkbo.agents.classifier import ClassifierAgent
    agent = ClassifierAgent(
        api_key=pctx.settings.anthropic_api_key,
        model=pctx.settings.anthropic_model,
    )
    asyncio.run(agent.run(entries, pctx))
    echo_success(f"Classified {len(entries)} entry(s).")


@click.command()
@click.option("--all", "all_notes", is_flag=True, help="Summarize all notes")
@click.option("--threshold", type=int, help="Minimum token count to summarize")
@click.argument("rel_path", type=click.Path(), required=False)
@click.pass_context
def summarize(ctx: click.Context, all_notes: bool, threshold: int | None, rel_path: str | None) -> None:
    """Generate AI summaries for long notes."""
    pctx = _get_context(ctx)
    if not pctx:
        return
    pctx.kb.scan()

    if rel_path:
        entry = pctx.kb.get(rel_path)
        if not entry:
            echo_error(f"Entry not found: {rel_path}")
            return
        entries = [entry]
    elif all_notes:
        entries = pctx.kb.all()
    else:
        echo_error("Specify a path or use --all")
        return

    from pkbo.agents.summarizer import SummarizerAgent
    agent = SummarizerAgent(
        api_key=pctx.settings.anthropic_api_key,
        model=pctx.settings.anthropic_model,
        threshold_tokens=threshold or pctx.settings.pipeline.summary_token_threshold,
    )
    asyncio.run(agent.run(entries, pctx, force=True))
    echo_success(f"Summarized eligible entries.")


@click.command()
@click.option("--tag", help="Filter by tag")
@click.option("--category", help="Filter by category")
@click.option("--top", type=int, default=10, help="Number of results")
@click.option("--format", "output_format", type=click.Choice(["text", "json"]), default="text")
@click.argument("query")
@click.pass_context
def search(
    ctx: click.Context,
    tag: str | None,
    category: str | None,
    top: int,
    output_format: str,
    query: str,
) -> None:
    """Semantic search over the knowledge base."""
    pctx = _get_context(ctx)
    if not pctx:
        return
    pctx.kb.scan()

    from pkbo.embeddings.search import semantic_search

    embedder = pctx.get_embedder()
    store = pctx.get_embedding_store()

    if store.count() == 0:
        echo_warning("Vector store is empty. Run 'pkbo organize' first to index notes.")
        return

    filter_tags = [tag] if tag else None
    results = semantic_search(
        query=query,
        kb=pctx.kb,
        embedder=embedder,
        store=store,
        top_k=top,
        filter_tags=filter_tags,
        filter_category=category,
    )

    if output_format == "json":
        console.print_json(json.dumps(
            [r.to_dict() for r in results], indent=2, ensure_ascii=False
        ))
    else:
        display_search_results(
            [r.to_dict() for r in results], query
        )


@click.command()
@click.option("--all", "all_notes", is_flag=True, help="Link all notes")
@click.option("--auto", "auto_add", is_flag=True, help="Auto-add discovered links to frontmatter")
@click.option("--dry-run", is_flag=True, help="Preview links without saving")
@click.argument("rel_path", type=click.Path(), required=False)
@click.pass_context
def link(
    ctx: click.Context,
    all_notes: bool,
    auto_add: bool,
    dry_run: bool,
    rel_path: str | None,
) -> None:
    """Discover and create cross-note connections."""
    pctx = _get_context(ctx)
    if not pctx:
        return
    pctx.dry_run = dry_run
    pctx.kb.scan()

    if rel_path:
        entry = pctx.kb.get(rel_path)
        if not entry:
            echo_error(f"Entry not found: {rel_path}")
            return
        entries = [entry]
    elif all_notes:
        entries = pctx.kb.all()
    else:
        echo_error("Specify a path or use --all")
        return

    from pkbo.agents.linker import LinkerAgent
    agent = LinkerAgent(
        api_key=pctx.settings.anthropic_api_key,
        model=pctx.settings.anthropic_model,
    )
    asyncio.run(agent.run(entries, pctx, auto_add=auto_add))
    echo_success(f"Link discovery complete.")


@click.command()
@click.option("--all", "all_notes", is_flag=True, help="Check all notes for duplicates")
@click.option("--threshold", type=float, help="Cosine similarity threshold (0.0-1.0)")
@click.option("--report-only", is_flag=True, help="Only generate report, no interactive prompts")
@click.pass_context
def dedup(ctx: click.Context, all_notes: bool, threshold: float | None, report_only: bool) -> None:
    """Detect near-duplicate notes and suggest merges."""
    pctx = _get_context(ctx)
    if not pctx:
        return
    pctx.kb.scan()
    entries = pctx.kb.all()

    if len(entries) < 2:
        echo_info("Need at least 2 entries for dedup scan.")
        return

    from pkbo.agents.deduplicator import DeduplicatorAgent
    agent = DeduplicatorAgent(
        api_key=pctx.settings.anthropic_api_key,
        model=pctx.settings.anthropic_model,
        similarity_threshold=threshold or pctx.settings.pipeline.dedup_similarity_threshold,
    )
    echo_info(f"Scanning {len(entries)} entries for duplicates...")
    asyncio.run(agent.run(entries, pctx))

    # Read and display report
    report_path = pctx.settings.merge_report_path
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        duplicates = [s for s in report.get("suggestions", []) if s["is_duplicate"]]
        console.print(f"\n[bold]Merge Report:[/bold] {report_path}")
        console.print(f"  Pairs evaluated: {report['total_pairs_evaluated']}")
        console.print(f"  Duplicates found: [yellow]{report['duplicates_found']}[/yellow]")

        if duplicates:
            console.print("\n[bold]Duplicate Pairs:[/bold]")
            for dup in duplicates:
                console.print(f"  [cyan]{dup['title_a']}[/cyan] <-> [cyan]{dup['title_b']}[/cyan]")
                console.print(f"    Similarity: {dup['cosine_similarity']:.4f} | Confidence: {dup['confidence']:.2f}")
                console.print(f"    Recommendation: [yellow]{dup['recommendation']}[/yellow]")
                console.print(f"    {dup['explanation']}\n")


@click.group()
def schedule() -> None:
    """Manage periodic organization tasks."""


@schedule.command()
@click.pass_context
def start(ctx: click.Context) -> None:
    """Start the background scheduler daemon."""
    pctx = _get_context(ctx)
    if not pctx:
        return

    from pkbo.scheduler.daemon import SchedulerDaemon
    daemon = SchedulerDaemon(pctx.settings)

    if daemon.is_running:
        echo_warning("Daemon is already running.")
        return

    echo_info("Starting scheduler daemon...")
    try:
        daemon.start()
    except KeyboardInterrupt:
        echo_info("Daemon stopped.")


@schedule.command()
@click.pass_context
def stop(ctx: click.Context) -> None:
    """Stop the background scheduler daemon."""
    pctx = _get_context(ctx)
    if not pctx:
        return

    from pkbo.scheduler.daemon import SchedulerDaemon
    daemon = SchedulerDaemon(pctx.settings)
    if not daemon.is_running:
        echo_warning("Daemon is not running.")
        return

    daemon.stop()
    echo_success("Daemon stopped.")


@schedule.command()
@click.pass_context
def status_cmd(ctx: click.Context) -> None:
    """Show scheduler status."""
    pctx = _get_context(ctx)
    if not pctx:
        return

    from pkbo.scheduler.daemon import SchedulerDaemon
    daemon = SchedulerDaemon(pctx.settings)
    status = daemon.status()

    console.print(f"Running: [{'green' if status['running'] else 'red'}]{status['running']}[/]")
    if status.get("pid"):
        console.print(f"PID: {status['pid']}")
    if status.get("schedule"):
        console.print("\n[bold]Scheduled Jobs:[/bold]")
        for s in status["schedule"]:
            console.print(f"  [cyan]{s['expression']}[/cyan] -> {s['description']}")


@schedule.command()
@click.option("--job", required=True, help="Job name to run (full_organization, classify_incoming, dedup_scan, rebuild_embeddings)")
@click.pass_context
def run(ctx: click.Context, job: str) -> None:
    """Run a scheduled job once (one-shot)."""
    pctx = _get_context(ctx)
    if not pctx:
        return

    from pkbo.scheduler.jobs import JobRunner
    runner = JobRunner(pctx.settings)
    fn = runner.get(job)
    if not fn:
        echo_error(f"Unknown job: {job}. Available: {runner.list_jobs()}")
        return

    echo_info(f"Running job: {job}")
    result = asyncio.run(fn())
    if result.success:
        echo_success(f"Job completed: {result.message}")
    else:
        echo_error(f"Job failed: {result.message}")


@click.group()
def config() -> None:
    """View and validate configuration."""


@config.command()
@click.pass_context
def show(ctx: click.Context) -> None:
    """Show current configuration."""
    settings = ctx.obj.get("settings")
    if not settings:
        echo_error("No config loaded.")
        return
    data = settings.model_dump()
    console.print_json(json.dumps(data, indent=2, default=str, ensure_ascii=False))


@config.command()
@click.pass_context
def validate(ctx: click.Context) -> None:
    """Validate the configuration file."""
    from pkbo.core.config import Settings

    config_path = ctx.obj.get("config_path")
    try:
        settings = Settings.load(config_path)
        echo_success("Configuration is valid.")
        echo_info(f"KB Path: {settings.kb_path}")
        echo_info(f"Model: {settings.anthropic_model}")
        echo_info(f"Embedding backend: {settings.embedding.backend}")
        echo_info(f"Pipeline stages: classify={settings.pipeline.classify}, "
                  f"embed={settings.pipeline.embed}, summarize={settings.pipeline.summarize}, "
                  f"link={settings.pipeline.link}, dedup={settings.pipeline.dedup}")
    except Exception as e:
        echo_error(f"Configuration error: {e}")
