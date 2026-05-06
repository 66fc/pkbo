"""Main CLI entry point for PKBO."""

import logging
import os
import sys
from pathlib import Path

import click

from pkbo.cli.commands import (
    add,
    classify,
    config,
    dedup,
    init,
    link,
    organize,
    schedule,
    search,
    status,
    summarize,
)


@click.group()
@click.option("--config", "-c", "config_path", type=click.Path(exists=True), help="Path to config YAML")
@click.option("--kb-path", type=click.Path(), help="Override KB path from config")
@click.option("--verbose", is_flag=True, help="Enable verbose (DEBUG) logging")
@click.option("--quiet", is_flag=True, help="Suppress non-essential output")
@click.option("--dry-run", is_flag=True, help="Preview actions without writing changes")
@click.option("--model", help="Override the Claude model")
@click.pass_context
def cli(
    ctx: click.Context,
    config_path: str | None,
    kb_path: str | None,
    verbose: bool,
    quiet: bool,
    dry_run: bool,
    model: str | None,
) -> None:
    """PKBO - Personal Knowledge Base Auto-Organization Agent System.

    A CLI tool that uses Claude AI to automatically organize your
    markdown-based knowledge base with tagging, summarization,
    semantic search, and more.
    """
    ctx.ensure_object(dict)

    # Configure logging
    from pkbo.utils.logging import setup_logging
    log_level = "DEBUG" if verbose else ("WARNING" if quiet else "INFO")
    setup_logging(level=log_level)

    # Store globals for subcommands
    ctx.obj["verbose"] = verbose
    ctx.obj["quiet"] = quiet
    ctx.obj["dry_run"] = dry_run
    ctx.obj["config_path"] = Path(config_path) if config_path else None
    ctx.obj["model_override"] = model

    # Load settings if config exists
    try:
        from pkbo.core.config import Settings
        settings = Settings.load(ctx.obj["config_path"])
        if kb_path:
            settings.kb_path = Path(kb_path).expanduser().resolve()
        ctx.obj["settings"] = settings
        # Re-configure logging from settings
        json_file = Path(settings.logging.json_file) if settings.logging.json_file else None
        setup_logging(level=settings.logging.level, json_file=json_file)
    except FileNotFoundError:
        ctx.obj["settings"] = None
    except Exception as e:
        click.echo(f"Warning: Could not load config: {e}", err=True)
        ctx.obj["settings"] = None


# Register all subcommands
cli.add_command(init)
cli.add_command(status)
cli.add_command(add)
cli.add_command(organize)
cli.add_command(classify)
cli.add_command(summarize)
cli.add_command(search)
cli.add_command(link)
cli.add_command(dedup)
cli.add_command(schedule)
cli.add_command(config)
