"""Planner step (Milestone 9.2).

One extra LLM call turns a request into JSON steps. The planner is deliberately
dumb: it sees the question, not the tool list, because its job is to decompose
the task, not to execute it. Tools remain the executor's business.

The parser is lenient on purpose. A 1.7B model wraps JSON in prose or code
fences; rejecting everything it actually writes would make planning useless.
Leniency applies to *framing* only — once JSON is found, `parse_plan` validates
it strictly.

A failed plan never fails the run: `fallback_plan` returns a one-step plan
whose goal is the original question, which is exactly the pre-M9 behaviour.
"""

from __future__ import annotations

import json
import logging

from app.planning import MAX_PLAN_STEPS, Plan, PlanStep, parse_plan


logger = logging.getLogger("mini_agent.planner")


PLANNER_PROMPT = (
    "You are a planning assistant. Break the user's request into 2 to 6 "
    "concrete, sequential steps. Each step is one action, written as a short "
    "imperative sentence, for example 'Read sales.csv' or 'Total the revenue "
    "column'. Steps may use tools later; you do not call tools yourself. "
    "When the user asks a question, plan how to find the answer. Do not plan "
    "changes to files or code unless the user explicitly asks for changes. "
    "Reply with JSON only, using exactly this shape:\n"
    '{"steps": [{"goal": "first step"}, {"goal": "second step"}], '
    '"notes": "optional"}\n'
    "No prose, no markdown, no explanations."
)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of model output.

    Handles code fences and leading/trailing prose. Raises ValueError when no
    parseable object exists, so the caller can fall back.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("planner returned empty output")

    cleaned = text.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        # Drop the opening fence (possibly ```json) and the closing fence.
        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end <= start:
        raise ValueError("planner output contains no JSON object")

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"planner output is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("planner JSON must be an object")

    return parsed


def fallback_plan(question: str, reason: str) -> Plan:
    """One step equal to the request — the pre-M9 behaviour, explicitly."""

    return Plan(
        goal=question,
        steps=[PlanStep(goal=question, index=0)],
        notes=f"single-step fallback: {reason}",
    )


def make_replan(
    plan,
    failed_step,
    client,
    max_steps: int = MAX_PLAN_STEPS,
    max_tokens: int = 400,
) -> list:
    """Ask for a replacement for the remaining work after a failed step.

    Returns [] when the model produces nothing usable. Empty means "do not
    replan": the executor then ends the plan instead of pretending it can
    continue. Replanning never touches completed steps.
    """

    completed = [
        f"- {step.goal}: {' '.join(step.observation.split())[:300]}"
        for step in plan.steps
        if step.status == "done" and step.observation
    ]

    context = "\n".join(
        [
            f"Original goal: {plan.goal}",
            "Completed steps:",
            "\n".join(completed) or "- none",
            "",
            f"The step '{failed_step.goal}' failed: "
            f"{' '.join((failed_step.error or '').split())[:300]}",
            "",
            "Produce a revised plan for the remaining work only. Do not repeat "
            "completed steps. Reply with JSON only.",
        ]
    )

    messages = [
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": context},
    ]

    try:
        response = client.chat(
            messages,
            temperature=0.1,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        payload = extract_json(content)
        revised = parse_plan(payload, goal=plan.goal, max_steps=max_steps)
    except Exception as exc:  # noqa: BLE001 - a bad replan just ends the plan
        logger.warning("replan rejected: %s", exc)
        return []

    logger.info("replan produced %d step(s)", len(revised.steps))

    return revised.steps


def make_plan(
    question: str,
    client,
    max_steps: int = MAX_PLAN_STEPS,
    max_tokens: int = 400,
) -> Plan:
    """Ask the model for a plan; always return a usable Plan."""

    messages = [
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": question},
    ]

    try:
        response = client.chat(
            messages,
            temperature=0.1,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
    except Exception as exc:  # noqa: BLE001 - planning must never crash a run
        logger.warning("planner call failed: %s", exc)
        return fallback_plan(question, "planner call failed")

    try:
        payload = extract_json(content)
        plan = parse_plan(payload, goal=question, max_steps=max_steps)
    except ValueError as exc:
        logger.warning("planner output rejected: %s", exc)
        return fallback_plan(question, str(exc))

    if plan.truncated:
        logger.warning(
            "planner produced more than %d steps; extra steps dropped",
            max_steps,
        )

    logger.info(
        "plan: %d step(s) for %r", len(plan.steps), question
    )

    return plan
