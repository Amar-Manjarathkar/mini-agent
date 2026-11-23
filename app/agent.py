import logging

from app.llm_client import LLMClient
from app.tools.registry import execute_tool, get_tool_schemas


logger = logging.getLogger("mini_agent.agent")


SYSTEM_PROMPT = (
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
    "When you have the answer, reply in plain text without calling a tool."
)


class Agent:
    """A bounded tool-calling loop.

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
    ):
        self.llm = llm
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_calls_per_step = max_calls_per_step
        self.max_repeats = max_repeats

    def run(self, user_input: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ]

        tool_calls_made = 0
        seen_calls: dict[tuple[str, str], int] = {}
        last_tool_result: str | None = None
        nudged = False

        for step in range(1, self.max_steps + 1):
            logger.info("step %d/%d: calling LLM", step, self.max_steps)

            response = self.llm.chat(
                messages=messages,
                tools=get_tool_schemas(),
            )

            choice = response.choices[0]
            message = choice.message

            logger.info("step %d: finish_reason=%s", step, choice.finish_reason)

            # -------------------------------------------------
            # CASE 1: the LLM wants to call tools
            # -------------------------------------------------
            if choice.finish_reason == "tool_calls" and message.tool_calls:
                messages.append(message.model_dump())

                for index, tool_call in enumerate(message.tool_calls, start=1):
                    tool_name = tool_call.function.name
                    tool_arguments = tool_call.function.arguments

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
                        tool_calls_made=tool_calls_made,
                        seen_calls=seen_calls,
                        index=index,
                    )

                    if executed:
                        tool_calls_made += 1
                        last_tool_result = tool_result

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
                logger.info("final answer after %d step(s)", step)
                return content

            # The model stopped without saying anything. Give it one chance
            # to answer before falling back to what we already know.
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

    def _run_tool_call(
        self,
        tool_name: str,
        tool_arguments: str,
        tool_calls_made: int,
        seen_calls: dict[tuple[str, str], int],
        index: int,
    ) -> tuple[str, bool]:
        """Apply the execution limits, then delegate to the registry.

        Returns (result text, whether the tool actually ran).
        """

        if tool_calls_made >= self.max_tool_calls:
            logger.warning("tool budget exhausted (%d calls)", self.max_tool_calls)
            return (
                f"Error: tool budget exhausted ({self.max_tool_calls} calls). "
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
