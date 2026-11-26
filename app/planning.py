"""Plan state for Milestone 9 (9.1).

A plan is deliberately data, not prose: a bounded list of subgoals, each with
a status and the observation it produced. Python owns the structure, the model
only proposes it, exactly like tool arguments.

Why store it on the Conversation: a plan spans several LLM calls, and a session
can be resumed tomorrow. If the plan lived only in a local variable, `/trace`
would have nothing to show and a restarted session would lose its place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


# An upper bound, not a target. A weak model will happily emit 30 steps.
MAX_PLAN_STEPS = 6

STEP_STATUSES = ("pending", "running", "done", "failed", "skipped")
PLAN_STATUSES = ("active", "done", "failed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class PlanStep:
    goal: str
    index: int = 0
    status: str = "pending"
    observation: str = ""
    error: str | None = None
    attempts: int = 0
    # ReAct lines: "thought: ..." and "action: tool(args)".
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "goal": self.goal,
            "status": self.status,
            "observation": self.observation,
            "error": self.error,
            "attempts": self.attempts,
            "trace": self.trace,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PlanStep":
        status = data.get("status", "pending")

        return cls(
            goal=data.get("goal", ""),
            index=int(data.get("index", 0)),
            status=status if status in STEP_STATUSES else "pending",
            observation=data.get("observation", ""),
            error=data.get("error"),
            attempts=int(data.get("attempts", 0)),
            trace=list(data.get("trace", [])),
        )


@dataclass
class Plan:
    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    status: str = "active"
    notes: str = ""
    truncated: bool = False
    replans: int = 0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    # ------------------------------------------------------------------
    # Derived state
    # ------------------------------------------------------------------

    def step_at(self, index: int) -> PlanStep | None:
        if 0 <= index < len(self.steps):
            return self.steps[index]

        return None

    def next_pending(self) -> PlanStep | None:
        for step in self.steps:
            if step.status in ("pending", "running"):
                return step

        return None

    @property
    def finished(self) -> bool:
        return all(step.status in ("done", "skipped") for step in self.steps)

    @property
    def failed(self) -> bool:
        return any(step.status == "failed" for step in self.steps)

    def render(self) -> str:
        """Compact text for the prompt and for `/trace`."""

        marks = {
            "pending": " ",
            "running": ">",
            "done": "x",
            "failed": "!",
            "skipped": "-",
        }

        lines = [f"Goal: {self.goal}"]

        if self.notes:
            lines.append(f"Notes: {self.notes}")

        for step in self.steps:
            line = f"[{marks.get(step.status, '?')}] {step.index + 1}. {step.goal}"

            for entry in step.trace:
                line += f"\n      {entry}"

            if step.observation:
                observation = " ".join(step.observation.split())
                line += f"\n      observation: {observation[:300]}"

            if step.status == "failed" and step.error:
                line += f"\n      error: {step.error[:300]}"

            lines.append(line)

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
            "status": self.status,
            "notes": self.notes,
            "truncated": self.truncated,
            "replans": self.replans,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Plan":
        status = data.get("status", "active")

        return cls(
            goal=data.get("goal", ""),
            steps=[
                PlanStep.from_dict(entry)
                for entry in data.get("steps", [])
            ],
            status=status if status in PLAN_STATUSES else "active",
            notes=data.get("notes", ""),
            truncated=bool(data.get("truncated", False)),
            replans=int(data.get("replans", 0)),
            created_at=data.get("created_at", _now()),
            updated_at=data.get("updated_at", _now()),
        )


def parse_plan(
    payload: dict,
    goal: str,
    max_steps: int = MAX_PLAN_STEPS,
) -> Plan:
    """Validate planner output with the same discipline as tool arguments.

    The model proposes; Python decides whether the plan is usable. Anything
    malformed raises ValueError with a specific message, which the caller can
    log and turn into a fallback rather than a crash.
    """

    if not isinstance(payload, dict):
        raise ValueError("plan must be a JSON object")

    raw_steps = payload.get("steps")

    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("plan.steps must be a non-empty list")

    notes = payload.get("notes", "")

    if not isinstance(notes, str):
        raise ValueError("plan.notes must be a string")

    steps: list[PlanStep] = []
    truncated = False

    for position, entry in enumerate(raw_steps):
        if not isinstance(entry, dict):
            raise ValueError(f"plan step {position + 1} must be an object")

        text = entry.get("goal")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"plan step {position + 1} needs a non-empty 'goal'"
            )

        if len(steps) >= max_steps:
            truncated = True
            break

        steps.append(PlanStep(goal=text.strip(), index=len(steps)))

    return Plan(
        goal=goal,
        steps=steps,
        notes=notes.strip(),
        truncated=truncated,
    )
