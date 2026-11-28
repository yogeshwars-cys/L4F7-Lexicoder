"""Split text into overlapping windows of whitespace-delimited words."""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_WINDOW_WORDS = 256
CHUNK_OVERLAP_WORDS = 32
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class TextChunk:
    id: str
    file_name: str
    content: str


def chunk_text(file_name: str, content: str, *,
                window: int = CHUNK_WINDOW_WORDS,
                overlap: int = CHUNK_OVERLAP_WORDS) -> list[TextChunk]:
    if not 0 <= overlap < window:
        raise ValueError("overlap must be >= 0 and < window")
    words = [w for w in _WHITESPACE.split(content.strip()) if w]
    if not words:
        return []

    stride = window - overlap
    chunks: list[TextChunk] = []
    start = 0
    index = 0
    n = len(words)
    while start < n:
        end = min(start + window, n)
        text = " ".join(words[start:end])
        chunks.append(TextChunk(
            id=f"{file_name}_chunk_{index:03d}",
            file_name=file_name,
            content=text,
        ))
        index += 1
        if end == n:
            break
        start += stride
    return chunks
