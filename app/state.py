"""Conversation state and session persistence (Milestone 7.1 / 7.2).

A Conversation is the durable record of a chat. The agent never mutates a
global: the caller owns the Conversation, passes it to Agent.run(), and the
agent appends new messages and saves it.

Messages are grouped into *turns*. A turn starts at a user message and
contains everything that followed it (assistant tool_calls, tool replies,
final assistant answer). Windowing drops whole turns only, so an assistant
tool_calls message can never be separated from its tool replies.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.planning import Plan


SESSIONS_DIR = Path(
    os.getenv(
        "MINI_AGENT_SESSIONS",
        Path(__file__).resolve().parents[1] / "sessions",
    )
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_session_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


@dataclass
class Conversation:
    session_id: str
    messages: list[dict] = field(default_factory=list)
    plan: Plan | None = None
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    directory: Path | None = field(default=None, repr=False)

    @classmethod
    def new(
        cls,
        session_id: str | None = None,
        directory: Path | None = None,
    ) -> "Conversation":
        return cls(session_id=session_id or new_session_id(), directory=directory)

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def add(self, message: dict) -> None:
        self.messages.append(message)
        self.updated_at = _now()

    def turns(self) -> list[list[dict]]:
        """Group messages into turns, each starting with a user message."""

        turns: list[list[dict]] = []

        for message in self.messages:
            if message.get("role") == "user" or not turns:
                turns.append([message])
            else:
                turns[-1].append(message)

        return turns

    def windowed_messages(self, max_turns: int) -> list[dict]:
        """The last `max_turns` complete turns, flattened.

        max_turns <= 0 means "no history" (the current turn is added by the
        caller, so it is never lost).
        """

        if max_turns <= 0:
            return []

        return [
            message
            for turn in self.turns()[-max_turns:]
            for message in turn
        ]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @property
    def path(self) -> Path | None:
        if self.directory is None:
            return None

        return Path(self.directory) / f"{self.session_id}.json"

    def to_dict(self) -> dict:
        data = {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": self.messages,
        }

        if self.plan is not None:
            data["plan"] = self.plan.to_dict()

        return data

    def save(self) -> None:
        """Write the session atomically. In-memory conversations are a no-op."""

        path = self.path

        if path is None:
            return

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    @classmethod
    def load(
        cls,
        session_id: str,
        directory: Path | None = None,
    ) -> "Conversation":
        directory = Path(directory or SESSIONS_DIR)
        path = directory / f"{session_id}.json"

        if not path.exists():
            raise FileNotFoundError(f"session not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8"))

        return cls(
            session_id=data.get("session_id", session_id),
            messages=data.get("messages", []),
            plan=Plan.from_dict(data["plan"]) if data.get("plan") else None,
            created_at=data.get("created_at", _now()),
            updated_at=data.get("updated_at", _now()),
            directory=directory,
        )


def list_sessions(directory: Path | None = None) -> list[str]:
    """Session ids on disk, newest first."""

    directory = Path(directory or SESSIONS_DIR)

    if not directory.exists():
        return []

    return sorted(
        (path.stem for path in directory.glob("*.json")),
        reverse=True,
    )
