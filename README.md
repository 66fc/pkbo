# PKBO — Personal Knowledge Base Auto-Organization

A CLI tool that uses Claude AI to automatically organize your markdown-based knowledge base with tagging, summarization, semantic search, and more.

## Features

- **AI Classification** — Auto-assign categories and tags using Claude
- **AI Summarization** — Generate TL;DR summaries for long notes
- **Cross-Note Linking** — Discover relationships and suggest wikilinks
- **Duplicate Detection** — Find near-duplicate notes and suggest merges
- **Semantic Search** — TF-IDF powered search with tag/category filters
- **Scheduled Automation** — Cron-based daemon + file watcher for hands-free organization
- **Incremental Processing** — Only reprocess changed files

## Installation

```bash
pip install -e .
```

Set your API key:

```bash
set ANTHROPIC_API_KEY=sk-ant-...
```

## Quick Start

```bash
# Initialize a knowledge base
pkbo init ~/my-notes

# Add a note
pkbo add --title "My Note" --content "Some content here"

# Run full organization pipeline
pkbo organize

# Classify a specific note
pkbo classify --all

# Semantic search
pkbo search "async python patterns"

# Find duplicates
pkbo dedup --all

# Start background scheduler
pkbo schedule start
```

## Configuration

See `config/config.example.yaml` for all options.

## Requirements

- Python >= 3.10
- Anthropic API key

## License

MIT
