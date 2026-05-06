"""Logging configuration for PKBO."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    json_file: Optional[Path] = None,
) -> None:
    """Configure PKBO logging.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        json_file: Optional path for JSON-structured log output.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = []

    # Console handler
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(log_level)
    console.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)-5s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    handlers.append(console)

    # Optional JSON file handler
    if json_file:
        try:
            import structlog
            json_file_path = Path(json_file)
            json_file_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(json_file_path, encoding="utf-8")
            file_handler.setLevel(log_level)
            file_handler.setFormatter(
                logging.Formatter(
                    '{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}',
                    datefmt="%Y-%m-%dT%H:%M:%S",
                )
            )
            handlers.append(file_handler)
        except ImportError:
            logging.getLogger(__name__).warning("structlog not available, JSON file logging disabled")

    # Configure root logger (clear existing handlers for idempotency)
    root = logging.getLogger("pkbo")
    root.handlers.clear()
    root.setLevel(log_level)
    for handler in handlers:
        root.addHandler(handler)

    # Silence noisy third-party loggers
    for noisy in ["chromadb", "sentence_transformers", "urllib3", "httpx", "watchdog"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
