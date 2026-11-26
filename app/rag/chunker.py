"""Text chunking for RAG (Milestone 8.1).

Chunks are the unit of retrieval: small enough to fit several in a prompt,
large enough to keep a thought together. Overlap keeps a sentence that
straddles a boundary retrievable from both sides.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    index: int
    start: int
    text: str


def chunk_text(
    text: str,
    source: str,
    size: int = 800,
    overlap: int = 100,
) -> list[Chunk]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""

    if size <= 0:
        raise ValueError("size must be positive")

    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    cleaned = text.strip()

    if not cleaned:
        return []

    chunks: list[Chunk] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + size, length)

        if end < length:
            window = cleaned[start:end]
            boundary = max(window.rfind("\n\n"), window.rfind(". "))

            # Only honour a boundary if it is not too close to the start,
            # otherwise chunks become tiny.
            if boundary >= size // 2:
                end = start + boundary + 1

        piece = cleaned[start:end].strip()

        if piece:
            chunks.append(
                Chunk(
                    id=f"{source}#{len(chunks)}",
                    source=source,
                    index=len(chunks),
                    start=start,
                    text=piece,
                )
            )

        if end >= length:
            break

        # Step back by `overlap` so context is not lost at the boundary.
        start = max(end - overlap, start + 1)

    return chunks
