"""Text chunking utilities for embedding long documents."""

from typing import List


def chunk_text(
    text: str,
    max_tokens: int = 8000,
    overlap_tokens: int = 200,
) -> List[str]:
    """Split text into overlapping chunks at natural boundaries.

    Prefers splitting at paragraph breaks, then sentence breaks,
    then falls back to word-level splitting.
    """
    if not text.strip():
        return []

    # Estimate: ~1.3 tokens per character for English text
    max_chars = int(max_tokens * 3.5)
    overlap_chars = int(overlap_tokens * 3.5)

    if len(text) <= max_chars:
        return [text]

    chunks = []

    # First, try splitting by double newlines (paragraphs)
    paragraphs = text.split("\n\n")
    current_chunk = ""
    current_len = 0

    for para in paragraphs:
        para_len = len(para)
        if current_len + para_len > max_chars and current_chunk:
            chunks.append(current_chunk.strip())
            # Keep overlap from the end of the previous chunk
            overlap_start = max(0, len(current_chunk) - overlap_chars)
            current_chunk = current_chunk[overlap_start:] + "\n\n" + para
            current_len = len(current_chunk)
        else:
            if current_chunk:
                current_chunk += "\n\n"
                current_len += 2
            current_chunk += para
            current_len += para_len

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    # If still too large, split by sentences
    final_chunks = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            final_chunks.append(chunk)
        else:
            sentences = chunk.replace("\n", " ").split(". ")
            sub_chunk = ""
            for sent in sentences:
                if len(sub_chunk) + len(sent) > max_chars and sub_chunk:
                    final_chunks.append(sub_chunk.strip())
                    overlap_start = max(0, len(sub_chunk) - overlap_chars)
                    sub_chunk = sub_chunk[overlap_start:] + ". " + sent
                else:
                    if sub_chunk:
                        sub_chunk += ". "
                    sub_chunk += sent
            if sub_chunk.strip():
                # If still too large after sentence split, force-split by words
                if len(sub_chunk) > max_chars:
                    words = sub_chunk.split()
                    wc = ""
                    for w in words:
                        if len(wc) + len(w) + 1 > max_chars and wc:
                            final_chunks.append(wc.strip())
                            overlap_start = max(0, len(wc) - overlap_chars)
                            wc = wc[overlap_start:] + " " + w
                        else:
                            wc = (wc + " " + w) if wc else w
                    if wc.strip():
                        final_chunks.append(wc.strip())
                else:
                    final_chunks.append(sub_chunk.strip())

    return final_chunks if final_chunks else [text[:max_chars]]


def chunk_entry(body: str, max_tokens: int = 8000) -> List[str]:
    """Chunk a knowledge entry's body for embedding, preserving markdown sections."""
    chunks = chunk_text(body, max_tokens=max_tokens)

    if len(chunks) == 1:
        return chunks

    # Add context markers to each chunk
    result = []
    for i, chunk in enumerate(chunks):
        prefix = ""
        suffix = ""
        if i > 0:
            prefix = "(continued...)\n\n"
        if i < len(chunks) - 1:
            suffix = "\n\n(...continued)"
        result.append(f"{prefix}{chunk}{suffix}")

    return result
