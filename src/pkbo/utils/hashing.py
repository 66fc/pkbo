"""Content-based file fingerprinting for incremental processing."""

import hashlib

import frontmatter


def compute_content_hash(file_path_or_content: str, is_path: bool = True) -> str:
    """Compute SHA-256 hash of normalized markdown content.

    Normalization strips YAML frontmatter whitespace variations
    so that trivial formatting changes don't trigger reprocessing.
    """
    if is_path:
        with open(file_path_or_content, "r", encoding="utf-8") as f:
            raw = f.read()
    else:
        raw = file_path_or_content

    _, content = frontmatter.parse(raw)
    normalized = content.strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Estimate token count without tiktoken dependency.

    Uses simple word-based approximation: ~1.3 tokens per word for English.
    For CJK text, ~1 character per token.
    """
    import re

    words = len(re.findall(r'[a-zA-Z0-9]+', text))
    cjk = len(re.findall(r'[一-鿿㐀-䶿]', text))

    # Rough estimate: 1.3 tokens per English word, 1 token per CJK char
    return max(1, int(words * 1.3 + cjk))
