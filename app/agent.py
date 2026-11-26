import logging
from dataclasses import dataclass

from app.llm_client import LLMClient
from app.memory import memory_store
from app.planner import make_plan, make_replan
from app.planning import Plan
from app.state import Conversation
from app.tools.registry import execute_tool, get_tool_schemas


logger = logging.getLogger("mini_agent.agent")


BASE_SYSTEM_PROMPT = (
    "You are a helpful AI agent running locally. "
    "Use the available tools whenever they help. "
    "File tools work inside a workspace folder, so use relative paths "
    "such as 'sales.csv' or 'report.md'. "
    "You may call several tools in a row when a task needs several steps. "
    "When one call depends on the result of another, wait for the result "
    "before making the dependent call instead of calling both at once. "
    "Never invent values: copy exact numbers and text from tool results. "
    "Never write placeholders such as '<summary from csv_summary>' into a "
    "file; the content must contain real values. "
    "Use the remember tool when the user asks you to remember something "
    "or states a lasting preference. "
    "Use search_docs FIRST for any question about company policy, "
    "procedures, error codes, runbooks, or this project. The documents are "
    "the source of truth; never guess policy or procedure steps from your "
    "own knowledge. Always mention which file the answer came from. "
    "When you have the answer, reply in plain text without calling a tool."
)


def build_system_prompt() -> str:
    """System prompt plus injected long-term memory.

    Injection is what makes memory work with a small model: the facts are
    already in context, so the model does not have to decide to call recall.
    """

    parts = [BASE_SYSTEM_PROMPT]
    remembered = memory_store().render()

    if remembered:
        parts.append(
            "Facts you already know about the user. Use them when the user "
            "asks about themselves, their preferences, or earlier work. You "
            "do not need to call recall for facts listed here:\n" + remembered
        )

    return "\n\n".join(parts)


def _public(message: dict) -> dict:
    """Strip private bookkeeping keys before sending a message to the LLM."""

    return {
        key: value
        for key, value in message.items()
        if not key.startswith("_")
    }


@dataclass
class Budget:
    """Counters shared by every step of one plan.

    Without sharing, a six-step plan would get six fresh `max_tool_calls`
    allowances. Sharing keeps the whole plan inside one predictable ceiling.
    """

    llm_calls: int = 0
    tool_calls: int = 0
    max_llm_calls: int = 6
    max_tool_calls: int = 8


FAILURE_PREFIXES = (
    "Agent stopped because",
    "The model returned an empty answer",
    "The model returned no text",
)


def build_step_prompt(
    plan: Plan,
    step,
    position: int,
    observation_cap: int = 600,
    retry: bool = False,
) -> str:
    """The instruction for one plan step.

    Earlier observations are included, squashed to one line and capped: a step
    answers a question, it does not need the raw 4000-character tool output.
    """

    lines = [
        f"Plan step {position} of {len(plan.steps)}.",
        f"Overall goal: {plan.goal}",
    ]

    completed = [
        earlier
        for earlier in plan.steps
        if earlier.status == "done" and earlier.observation
    ]

    if completed:
        lines.append("")
        lines.append("Results of completed steps:")

        for earlier in completed:
            text = " ".join(earlier.observation.split())

            if len(text) > observation_cap:
                text = text[:observation_cap] + " ..."

            lines.append(f"- {earlier.goal}: {text}")

    lines.extend(
        [
            "",
            f"Now do only this step: {step.goal}",
        ]
    )

    if retry and step.error:
        lines.append(
            "Your previous attempt at this step failed: "
            f"{' '.join(step.error.split())[:300]}"
        )
        lines.append("Try a different approach.")

    lines.append(
        "Use tools if needed. Reply with the result of this step in plain text."
    )

    return "\n".join(lines)


def _is_failure_answer(answer: str) -> bool:
    return answer.startswith(FAILURE_PREFIXES)


SYNTHESIS_PROMPT = (
    "All plan steps are complete. Answer the user's original question directly "
    "and concisely, using the step results above. Do not describe the plan or "
    "the steps, and do not add new work. If the answer came from a document, "
    "mention the source file."
)


def _plan_failure_summary(plan: Plan, last_observation: str) -> str:
    stuck = next(
        (step for step in plan.steps if step.status == "failed"),
        None,
    ) or next(
        (step for step in plan.steps if step.status == "skipped"),
        None,
    )

    if stuck is None:  # defensive: only called when something failed
        return last_observation or "The plan did not complete."

    lines = [
        f"Plan stopped at step {stuck.index + 1} of {len(plan.steps)} "
        f"({stuck.goal})."
    ]

    if stuck.error:
        lines.append(f"Reason: {stuck.error}")

    if last_observation:
        lines.append(f"Last successful result: {last_observation}")

    lines.append("")
    lines.append(plan.render())

    return "\n".join(lines)


class Agent:
    """A bounded tool-calling loop with conversation state.

    The agent never runs forever and never lets the model bypass validation:
    every tool call goes through registry.execute_tool.
    """

    def __init__(
        self,
        llm: LLMClient,
        max_steps: int = 6,
        max_tool_calls: int = 8,
        max_calls_per_step: int = 4,
        max_repeats: int = 2,
        max_history_turns: int = 6,
        max_step_attempts: int = 2,
        max_replans: int = 1,
    ):
        self.llm = llm
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_calls_per_step = max_calls_per_step
        self.max_repeats = max_repeats
        self.max_history_turns = max_history_turns
        self.max_step_attempts = max_step_attempts
        self.max_replans = max_replans

    def run(
        self,
        user_input: str,
        conversation: Conversation | None = None,
    ) -> str:
        conversation = conversation or Conversation.new()

        # Window the past *before* adding the new turn, so max_history_turns
        # means "this many previous turns" and the current question is never
        # dropped.
        history = conversation.windowed_messages(self.max_history_turns)
        conversation.add({"role": "user", "content": user_input})

        messages = [
            {"role": "system", "content": build_system_prompt()},
            *history,
            {"role": "user", "content": user_input},
        ]

        start = len(messages)

        try:
            return self._loop(messages)
        finally:
            self._persist(conversation, messages[start:])

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def run_plan(
        self,
        user_input: str,
        conversation: Conversation | None = None,
        plan: Plan | None = None,
        planner=None,
        replanner=None,
    ) -> str:
        """Plan first, then execute each step with the normal loop.

        The planner only produces goals; every tool call still goes through
        this loop and `execute_tool`, so a plan cannot bypass any limit.
        """

        conversation = conversation or Conversation.new()

        history = conversation.windowed_messages(self.max_history_turns)
        conversation.add({"role": "user", "content": user_input})

        if plan is None:
            plan = (planner or (lambda question: make_plan(question, self.llm)))(
                user_input
            )

        conversation.plan = plan

        # Save the plan before executing: if the run is interrupted, the
        # session still shows what was attempted.
        conversation.save()

        messages = [
            {"role": "system", "content": build_system_prompt()},
            *history,
            {"role": "user", "content": user_input},
        ]
        start = len(messages)

        steps = max(1, len(plan.steps))
        budget = Budget(
            max_llm_calls=self.max_steps * steps,
            max_tool_calls=self.max_tool_calls * steps,
        )

        logger.info("plan: %d step(s)", len(plan.steps))

        answer = self._execute_plan(plan, messages, budget, replanner)

        last = messages[-1]

        if not (last.get("role") == "assistant" and last.get("content") == answer):
            messages.append({"role": "assistant", "content": answer})

        try:
            self._persist(conversation, messages[start:])
        finally:
            conversation.save()

        return answer

    def _execute_plan(
        self,
        plan: Plan,
        messages: list[dict],
        budget: Budget,
        replanner=None,
    ) -> str:
        """Run steps in order until done, failed, or out of budget.

        A step may be retried (bounded by max_step_attempts) and, once its
        retries are spent, the remainder of the plan may be replaced once by a
        fresh plan (bounded by max_replans). Both bounds are what stop a weak
        model from looping forever on a step it cannot solve.
        """

        replanner = replanner or (
            lambda current, step: make_replan(current, step, self.llm)
        )

        aborted = False

        while True:
            step = plan.next_pending()

            if step is None:
                break

            position = step.index + 1

            if budget.llm_calls >= budget.max_llm_calls:
                step.status = "skipped"
                step.error = "plan LLM budget exhausted"
                logger.warning(
                    "plan budget exhausted before step %d/%d",
                    position,
                    len(plan.steps),
                )
                aborted = True
                break

            step.status = "running"
            step.attempts += 1

            messages.append(
                {
                    "role": "user",
                    "content": build_step_prompt(
                        plan,
                        step,
                        position,
                        retry=step.attempts > 1,
                    ),
                    "_step": True,
                }
            )

            logger.info(
                "plan step %d/%d attempt %d: %s",
                position,
                len(plan.steps),
                step.attempts,
                step.goal,
            )

            failure: str | None = None
            answer = ""
            signals = {"tool_calls": 0, "tool_failures": 0}

            try:
                answer = self._loop(messages, budget, step.trace, signals)

                if _is_failure_answer(answer):
                    failure = answer
                elif signals["tool_calls"] and (
                    signals["tool_failures"] == signals["tool_calls"]
                ):
                    # A step that only touched broken tools did not accomplish
                    # anything, even if the model produced confident text.
                    failure = (
                        "Every tool call in this step failed; the answer is "
                        "not grounded in tool results."
                    )
            except Exception as exc:  # noqa: BLE001 - a plan must not crash the run
                failure = str(exc)

            if failure is None:
                step.observation = answer
                step.status = "done"
                logger.info("plan step %d done", position)
                continue

            step.status = "failed"
            step.error = failure
            logger.error(
                "plan step %d failed (attempt %d): %s",
                position,
                step.attempts,
                failure[:200],
            )

            if budget.llm_calls >= budget.max_llm_calls:
                logger.error("not retrying: plan LLM budget exhausted")
                break

            if step.attempts < self.max_step_attempts:
                step.status = "pending"  # retry the same goal
                continue

            if plan.replans < self.max_replans:
                new_steps = replanner(plan, step)

                if new_steps:
                    plan.replans += 1
                    step.status = "skipped"  # superseded, trace kept
                    logger.warning(
                        "replanned after step %d (%d new step(s))",
                        position,
                        len(new_steps),
                    )

                    for new_step in new_steps:
                        new_step.index = len(plan.steps)
                        plan.steps.append(new_step)

                    continue

            break

        last_observation = ""

        for finished in plan.steps:
            if finished.status == "done" and finished.observation:
                last_observation = finished.observation

        plan.status = "failed" if (plan.failed or aborted) else "done"

        if plan.status == "failed":
            return _plan_failure_summary(plan, last_observation)

        # A plan often ends with an implementation step, so the last
        # observation is not the answer to the question. Synthesise once, at
        # the end, so the plan's shape never leaks into the reply.
        finished_steps = sum(
            1 for step in plan.steps if step.status == "done"
        )

        if finished_steps > 1 and budget.llm_calls < budget.max_llm_calls:
            messages.append(
                {"role": "user", "content": SYNTHESIS_PROMPT, "_step": True}
            )

            try:
                synthesis = self._loop(messages, budget)

                if not _is_failure_answer(synthesis):
                    last_observation = synthesis
            except Exception as exc:  # noqa: BLE001 - synthesis is best effort
                logger.warning("final synthesis failed: %s", exc)

        return last_observation

    # ------------------------------------------------------------------
    # The loop
    # ------------------------------------------------------------------

    def _loop(
        self,
        messages: list[dict],
        budget: Budget | None = None,
        trace: list[str] | None = None,
        signals: dict | None = None,
    ) -> str:
        budget = budget or Budget(
            max_llm_calls=self.max_steps,
            max_tool_calls=self.max_tool_calls,
        )

        seen_calls: dict[tuple[str, str], int] = {}
        last_tool_result: str | None = None
        nudged = False

        for step in range(1, self.max_steps + 1):
            if budget.llm_calls >= budget.max_llm_calls:
                logger.error(
                    "stopped after %d LLM call(s): budget exhausted",
                    budget.llm_calls,
                )
                return (
                    "Agent stopped because the maximum number of steps "
                    f"({budget.max_llm_calls}) was reached."
                )

            logger.info(
                "step %d/%d: calling LLM (%d messages)",
                step,
                self.max_steps,
                len(messages),
            )

            budget.llm_calls += 1

            response = self.llm.chat(
                messages=[_public(message) for message in messages],
                tools=get_tool_schemas(),
            )

            choice = response.choices[0]
            message = choice.message

            logger.info("step %d: finish_reason=%s", step, choice.finish_reason)

            # -------------------------------------------------
            # CASE 1: the LLM wants to call tools
            # -------------------------------------------------
            if choice.finish_reason == "tool_calls" and message.tool_calls:
                thought = (message.content or "").strip()

                if thought and trace is not None:
                    trace.append(f"thought: {thought[:300]}")

                messages.append(message.model_dump())

                for index, tool_call in enumerate(message.tool_calls, start=1):
                    tool_name = tool_call.function.name
                    tool_arguments = tool_call.function.arguments

                    if trace is not None:
                        trace.append(
                            f"action: {tool_name}({tool_arguments[:200]})"
                        )

                    logger.info(
                        "step %d: tool call %d/%d %s %s",
                        step,
                        index,
                        len(message.tool_calls),
                        tool_name,
                        tool_arguments,
                    )

                    tool_result, executed = self._run_tool_call(
                        tool_name=tool_name,
                        tool_arguments=tool_arguments,
                        budget=budget,
                        seen_calls=seen_calls,
                        index=index,
                    )

                    if executed:
                        budget.tool_calls += 1
                        last_tool_result = tool_result

                        if signals is not None:
                            signals["tool_calls"] = (
                                signals.get("tool_calls", 0) + 1
                            )

                            if tool_result.startswith(
                                ("Tool execution error:", "Error:")
                            ):
                                signals["tool_failures"] = (
                                    signals.get("tool_failures", 0) + 1
                                )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_result,
                        }
                    )

                continue

            # -------------------------------------------------
            # CASE 2: the LLM produced an answer
            # -------------------------------------------------
            content = (message.content or "").strip()

            if content:
                # Keep the answer in the working history so it can be saved
                # and shown to the model in the next turn.
                messages.append(message.model_dump())
                logger.info("final answer after %d step(s)", step)
                return content

            if not nudged:
                nudged = True
                logger.warning(
                    "step %d: empty answer, asking the model once more", step
                )
                messages.append(message.model_dump())
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You did not provide an answer. Reply now in plain "
                            "text, using the tool results above."
                        ),
                        "_nudge": True,
                    }
                )
                continue

            logger.error("step %d: empty answer again, using fallback", step)

            if last_tool_result is not None:
                return (
                    "The model returned no text. Last tool result: "
                    f"{last_tool_result}"
                )

            return "The model returned an empty answer."

        logger.error("stopped after %d steps without a final answer", self.max_steps)
        return (
            "Agent stopped because the maximum number of steps "
            f"({self.max_steps}) was reached."
        )

    # ------------------------------------------------------------------
    # Limits and persistence
    # ------------------------------------------------------------------

    def _run_tool_call(
        self,
        tool_name: str,
        tool_arguments: str,
        budget: Budget,
        seen_calls: dict[tuple[str, str], int],
        index: int,
    ) -> tuple[str, bool]:
        """Apply the execution limits, then delegate to the registry.

        Returns (result text, whether the tool actually ran).
        """

        if budget.tool_calls >= budget.max_tool_calls:
            logger.warning(
                "tool budget exhausted (%d calls)", budget.max_tool_calls
            )
            return (
                f"Error: tool budget exhausted ({budget.max_tool_calls} calls). "
                "Answer with the information you already have.",
                False,
            )

        if index > self.max_calls_per_step:
            logger.warning(
                "too many tool calls in one step (limit %d)",
                self.max_calls_per_step,
            )
            return (
                f"Error: at most {self.max_calls_per_step} tool calls are "
                "allowed per step.",
                False,
            )

        signature = (tool_name, tool_arguments)
        seen_calls[signature] = seen_calls.get(signature, 0) + 1

        if seen_calls[signature] > self.max_repeats:
            logger.warning(
                "blocked repeated identical call: %s %s", tool_name, tool_arguments
            )
            return (
                "Error: this exact tool call was already executed "
                f"{self.max_repeats} times. Use the existing result instead.",
                False,
            )

        return (
            execute_tool(
                tool_name=tool_name,
                raw_arguments=tool_arguments,
            ),
            True,
        )

    def _persist(
        self,
        conversation: Conversation,
        new_messages: list[dict],
    ) -> None:
        """Store this turn's messages, then save the session."""

        for message in new_messages:
            if message.get("_nudge"):
                continue

            role = message.get("role")

            # An empty assistant message carries no information and would
            # confuse the next turn.
            if role == "assistant" and not message.get("content") and not message.get("tool_calls"):
                continue

            conversation.add(
                {
                    key: value
                    for key, value in message.items()
                    if not key.startswith("_")
                }
            )

        conversation.save()

        logger.info(
            "session %s saved (%d messages)",
            conversation.session_id,
            len(conversation.messages),
        )
