"""Shared test fixtures for PKBO."""

import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def temp_kb_path():
    """Create a temporary knowledge base directory with sample notes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        kb = Path(tmpdir)
        # Create some sample .md files with frontmatter
        (kb / "programming").mkdir()
        (kb / "projects").mkdir()

        note1 = kb / "programming" / "async-python.md"
        note1.write_text("""---
title: "Async Python Patterns"
tags: []
category: null
created: 2026-04-29
---
# Async Python Patterns

This is a note about async programming in Python.
It covers asyncio, coroutines, and event loops.

## Key Concepts
- asyncio.run() starts the event loop
- await suspends execution
- Tasks run concurrently
""", encoding="utf-8")

        note2 = kb / "programming" / "docker-tips.md"
        note2.write_text("""---
title: "Docker Tips"
tags: [docker]
category: devops
created: 2026-04-28
---
# Docker Tips

Useful Docker commands and best practices.

## Common Commands
- docker build -t name .
- docker compose up -d
- docker exec -it container sh
""", encoding="utf-8")

        note3 = kb / "projects" / "project-alpha.md"
        note3.write_text("""---
title: "Project Alpha Notes"
tags: [project]
category: projects
created: 2026-04-27
---
# Project Alpha

This is a long document about Project Alpha deployment using Docker.
We use async Python for the backend services.

## Architecture
- Docker containers for each service
- Async Python with FastAPI
- PostgreSQL for data storage

## Deployment
The deployment process involves multiple Docker compose steps.
Async patterns are heavily used in the API layer.
""", encoding="utf-8")

        yield kb


@pytest.fixture
def sample_markdown_with_frontmatter():
    """Return a sample markdown string with YAML frontmatter."""
    return """---
title: "Test Note"
tags: [python, test]
category: programming
created: 2026-04-29
---
# Test Note

This is the body content.
"""


@pytest.fixture
def sample_markdown_without_frontmatter():
    """Return a sample markdown string without frontmatter."""
    return """# Simple Note

Just body content, no frontmatter.
"""


@pytest.fixture
def mock_anthropic_response():
    """Return a mock Claude API response."""
    class MockContent:
        def __init__(self, text):
            self.text = text

    class MockResponse:
        def __init__(self, text):
            self.content = [MockContent(text)]
            self.model = "claude-sonnet-4-20250514"
            self.usage = type("Usage", (), {"input_tokens": 100, "output_tokens": 50})()

    return MockResponse


# Disable real API calls during tests
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")
