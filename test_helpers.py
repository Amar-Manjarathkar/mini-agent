"""Shared helpers for the plain-script test files.

No pytest, no server: a FakeLLM replays scripted responses so the agent loop
and the execution limits can be tested deterministically.
"""

import sys
from types import SimpleNamespace


def text_response(content: str):
    message = SimpleNamespace(
        content=content,
        tool_calls=None,
        model_dump=lambda: {"role": "assistant", "content": content},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=message)]
    )


def tool_calls_response(*calls: tuple[str, str]):
    """Build a response asking for one or more tool calls."""

    tool_calls = []
    dumped = []

    for index, (name, arguments) in enumerate(calls, start=1):
        call_id = f"call_{index}"
        tool_calls.append(
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=arguments),
            )
        )
        dumped.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )

    message = SimpleNamespace(
        content=None,
        tool_calls=tool_calls,
        model_dump=lambda: {
            "role": "assistant",
            "content": None,
            "tool_calls": dumped,
        },
    )

    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="tool_calls", message=message)]
    )


class FakeLLM:
    """Replays a fixed list of responses and records every request."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": tools,
            }
        )

        if not self.responses:
            raise AssertionError("FakeLLM ran out of scripted responses")

        return self.responses.pop(0)

    def tool_messages(self) -> list[dict]:
        """Tool-role messages from the most recent request."""

        return [
            message
            for message in self.calls[-1]["messages"]
            if message.get("role") == "tool"
        ]


def run_tests(tests: list) -> None:
    failures = 0

    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - test report
            failures += 1
            print(f"FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS  {test.__name__}")

    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")

    if failures:
        sys.exit(1)
