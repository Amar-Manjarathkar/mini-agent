"""Vector store (Milestone 8.3).

Deliberately boring: a JSON file and brute-force cosine similarity. At a few
thousand chunks that is fast enough, and it keeps every step inspectable.
FAISS or sqlite-vec can replace the search method later without touching
the tool contract.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk


INDEX_PATH = Path(
    os.getenv(
        "MINI_AGENT_INDEX",
        Path(__file__).resolve().parents[2] / "index" / "docs.json",
    )
)


@dataclass
class StoredChunk:
    id: str
    source: str
    index: int
    start: int
    text: str
    embedding: list[float]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")

    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))

    if norm_left == 0 or norm_right == 0:
        return 0.0

    return dot / (norm_left * norm_right)


class VectorStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else None
        self.model = ""
        self.chunks: list[StoredChunk] = []
        # source -> sha256 of the file it came from (incremental indexing)
        self.files: dict[str, str] = {}
        self.load()

    def __len__(self) -> int:
        return len(self.chunks)

    def clear(self) -> None:
        self.chunks = []
        self.files = {}

    def add_many(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        for chunk, embedding in zip(chunks, embeddings):
            self.chunks.append(
                StoredChunk(
                    id=chunk.id,
                    source=chunk.source,
                    index=chunk.index,
                    start=chunk.start,
                    text=chunk.text,
                    embedding=list(embedding),
                )
            )

    def search(
        self,
        query_vector: list[float],
        k: int = 3,
    ) -> list[tuple[float, StoredChunk]]:
        if not self.chunks or k <= 0:
            return []

        scored = [
            (cosine_similarity(query_vector, chunk.embedding), chunk)
            for chunk in self.chunks
        ]
        scored.sort(key=lambda entry: entry[0], reverse=True)

        return scored[:k]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "dimension": len(self.chunks[0].embedding) if self.chunks else 0,
            "files": self.files,
            "chunks": [
                {
                    "id": chunk.id,
                    "source": chunk.source,
                    "index": chunk.index,
                    "start": chunk.start,
                    "text": chunk.text,
                    # 5 decimals is well below the precision that affects cosine
                    # similarity, and roughly halves the JSON size.
                    "embedding": [round(value, 5) for value in chunk.embedding],
                }
                for chunk in self.chunks
            ],
        }

    def save(self) -> None:
        if self.path is None:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.model = data.get("model", "")
        self.files = data.get("files", {})
        self.chunks = [
            StoredChunk(
                id=entry["id"],
                source=entry["source"],
                index=entry.get("index", 0),
                start=entry.get("start", 0),
                text=entry["text"],
                embedding=entry["embedding"],
            )
            for entry in data.get("chunks", [])
        ]


_store: VectorStore | None = None


def doc_store() -> VectorStore:
    global _store

    if _store is None:
        _store = VectorStore(INDEX_PATH)

    return _store


def configure_index(store: VectorStore | None = None) -> VectorStore:
    """Replace the process store. Tests pass an in-memory store."""

    global _store
    _store = store if store is not None else VectorStore(INDEX_PATH)
    return _store
