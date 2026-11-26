"""Long-term memory (Milestone 7.4).

Two halves, on purpose:

  * the model can write memory through the remember/recall tools, and
  * the agent injects stored facts into the system prompt, so recall works
    even when a small model forgets to call the tool.

Storage is a plain JSON file so it stays inspectable while learning.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


MEMORY_PATH = Path(
    os.getenv(
        "MINI_AGENT_MEMORY",
        Path(__file__).resolve().parents[1] / "memory" / "memory.json",
    )
)

MAX_ITEMS = 200


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _similar(left: str, right: str) -> bool:
    """Cheap stemming: compare the first four characters of long words."""

    if left == right:
        return True

    if len(left) >= 4 and len(right) >= 4:
        return left[:4] == right[:4]

    return False


@dataclass
class MemoryItem:
    text: str
    created_at: str = field(default_factory=_now)
    source: str = "agent"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "created_at": self.created_at,
            "source": self.source,
        }


class MemoryStore:
    """An ordered list of short facts, newest last."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else None
        self.items: list[MemoryItem] = []
        self.load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.items = [
            MemoryItem(
                text=entry.get("text", ""),
                created_at=entry.get("created_at", _now()),
                source=entry.get("source", "agent"),
            )
            for entry in data
            if entry.get("text")
        ]

    def save(self) -> None:
        if self.path is None:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps([item.to_dict() for item in self.items], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    def add(self, text: str, source: str = "agent") -> MemoryItem:
        cleaned = " ".join(text.split())

        if not cleaned:
            raise ValueError("memory text must not be empty")

        for item in self.items:
            if item.text.lower() == cleaned.lower():
                return item

        item = MemoryItem(text=cleaned, source=source)
        self.items.append(item)

        if len(self.items) > MAX_ITEMS:
            self.items = self.items[-MAX_ITEMS:]

        self.save()
        return item

    def all(self) -> list[MemoryItem]:
        return list(self.items)

    def clear(self) -> None:
        self.items = []
        self.save()

    def search(self, query: str, limit: int = 5) -> list[MemoryItem]:
        """Keyword overlap search; no embeddings yet (that is Milestone 8).

        Matching is prefix-aware on the first four characters, so "preferences"
        finds "prefers". Tokens shorter than four characters are ignored.
        """

        query_tokens = {
            token for token in _tokens(query) if len(token) >= 4
        }

        if not query_tokens:
            return []

        scored = []

        for item in self.items:
            item_tokens = set(_tokens(item.text))
            score = sum(
                1
                for query_token in query_tokens
                if any(
                    _similar(query_token, item_token)
                    for item_token in item_tokens
                )
            )

            if score:
                scored.append((score, item.created_at, item))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)

        return [item for _, _, item in scored[:limit]]

    def render(self, limit: int = 10) -> str:
        """The newest `limit` facts as prompt-ready bullet points."""

        if not self.items:
            return ""

        recent = self.items[-limit:]
        return "\n".join(f"- {item.text}" for item in recent)


# ---------------------------------------------------------------------------
# Process-level store (same pattern as the workspace sandbox)
# ---------------------------------------------------------------------------

_store: MemoryStore | None = None


def memory_store() -> MemoryStore:
    global _store

    if _store is None:
        _store = MemoryStore(MEMORY_PATH)

    return _store


def configure_memory(path: Path | None = None) -> MemoryStore:
    """Replace the process store. Tests pass None for a throwaway store."""

    global _store
    _store = MemoryStore(path)
    return _store
