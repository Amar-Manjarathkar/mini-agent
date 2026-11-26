"""Index building (Milestone 8.5, incremental since the retrieval hardening).

Unchanged files are reused by content hash, so re-indexing after editing one
document does not re-embed the whole corpus.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .chunker import chunk_text
from .store import StoredChunk


SUPPORTED_SUFFIXES = {".md", ".txt"}


def iter_documents(docs_dir: Path) -> list[Path]:
    docs_dir = Path(docs_dir)

    if not docs_dir.exists():
        raise ValueError(f"docs folder not found: {docs_dir}")

    return [
        path
        for path in sorted(docs_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_index(
    docs_dir: Path,
    store,
    embedder,
    chunk_size: int = 800,
    overlap: int = 100,
    batch_size: int = 16,
    incremental: bool = True,
) -> dict:
    """Chunk, embed and save. With incremental=True, reuse unchanged files."""

    docs_dir = Path(docs_dir)
    paths = iter_documents(docs_dir)

    model = getattr(embedder, "model", "")

    # A different embedding model invalidates every stored vector.
    same_model = not store.model or store.model == model
    reuse_allowed = incremental and same_model

    existing: dict[str, list[StoredChunk]] = {}

    if reuse_allowed:
        for chunk in store.chunks:
            existing.setdefault(chunk.source, []).append(chunk)

    chunks: list[StoredChunk] = []
    files: dict[str, str] = {}
    embedded_files = 0
    reused_files = 0

    for path in paths:
        source = path.relative_to(docs_dir).as_posix()
        digest = _digest(path)
        files[source] = digest

        if (
            reuse_allowed
            and store.files.get(source) == digest
            and existing.get(source)
        ):
            chunks.extend(existing[source])
            reused_files += 1
            continue

        text = path.read_bytes().decode("utf-8", errors="replace")
        file_chunks = chunk_text(text, source, size=chunk_size, overlap=overlap)

        for offset in range(0, len(file_chunks), batch_size):
            batch = file_chunks[offset : offset + batch_size]
            vectors = embedder.embed_documents([chunk.text for chunk in batch])

            for chunk, vector in zip(batch, vectors):
                chunks.append(
                    StoredChunk(
                        id=chunk.id,
                        source=chunk.source,
                        index=chunk.index,
                        start=chunk.start,
                        text=chunk.text,
                        embedding=list(vector),
                    )
                )

        embedded_files += 1

    removed = len(set(store.files) - set(files)) if reuse_allowed else 0

    store.chunks = chunks
    store.files = files
    store.model = model
    store.save()

    return {
        "documents": len(paths),
        "chunks": len(chunks),
        "embedded": embedded_files,
        "reused": reused_files,
        "removed": removed,
    }
