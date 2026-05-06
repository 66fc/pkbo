"""YAML frontmatter read/write with surgical updates for Obsidian compatibility."""

import logging
from typing import Any, Tuple

import frontmatter

from pkbo.utils.constants import PKBO_MANAGED_KEYS

logger = logging.getLogger(__name__)


class FrontmatterManager:
    """Parse, update, and serialize YAML frontmatter for markdown files.

    Surgical update principle: only PKBO-managed keys are modified.
    All user-defined keys are preserved exactly as-is.
    """

    @staticmethod
    def parse(raw_content: str) -> Tuple[dict, str]:
        """Parse markdown content into (frontmatter_dict, body).

        For files without frontmatter, returns (empty_dict, raw_content).
        """
        try:
            metadata, body = frontmatter.parse(raw_content)
            return dict(metadata) if metadata else {}, body.strip()
        except Exception:
            logger.debug("Failed to parse frontmatter, treating as raw body")
            return {}, raw_content

    @staticmethod
    def update(original_raw: str, updates: dict[str, Any]) -> str:
        """Surgically update only PKBO-managed keys in the frontmatter.

        Args:
            original_raw: The complete raw markdown file content.
            updates: Dict of PKBO-managed keys to update (tags, category, summary, links).

        Returns:
            Complete markdown string ready to write to disk.
        """
        try:
            post = frontmatter.loads(original_raw)
        except Exception:
            logger.debug("Cannot parse existing frontmatter, creating new one")
            post = frontmatter.Post("")

        metadata = dict(post.metadata) if post.metadata else {}

        # Only update PKBO-managed keys
        for key in PKBO_MANAGED_KEYS & set(updates.keys()):
            value = updates[key]
            # Clean null-like values for category
            if key == "category":
                if value is None or value == "null":
                    metadata.pop(key, None)
                    continue
                metadata[key] = value
            elif key == "tags":
                if value is None:
                    metadata.pop(key, None)
                else:
                    metadata[key] = sorted(set(value)) if isinstance(value, list) else value
            elif key == "links":
                if value is None:
                    metadata.pop(key, None)
                else:
                    metadata[key] = list(value)
            elif key == "summary":
                if value is None:
                    metadata.pop(key, None)
                else:
                    metadata[key] = value

        body = post.content or ""
        post_new = frontmatter.Post(body, **metadata)
        return frontmatter.dumps(post_new)

    @staticmethod
    def emit(frontmatter_dict: dict, body: str) -> str:
        """Serialize a frontmatter dict and body into a complete .md file string."""
        post = frontmatter.Post(body, **frontmatter_dict)
        return frontmatter.dumps(post)

    @staticmethod
    def has_frontmatter(raw_content: str) -> bool:
        """Check if content starts with YAML frontmatter delimiters."""
        stripped = raw_content.lstrip()
        return stripped.startswith("---")
