"""Milestone 5.4 / 5.6: agent loop, execution limits and failure handling."""

import time

from app.agent import Agent
from app.logging_config import setup_logging
from app.tools.registry import register_tool, unregister_tool

from test_helpers import FakeLLM, run_tests, text_response, tool_calls_response


setup_logging("CRITICAL")  # keep test output clean; logs still go to logs/agent.log


COUNTER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "counter",
        "description": "Test tool that counts how often it runs.",
        "parameters": {
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
        },
    },
}

SLOW_SCHEMA = {
    "type": "function",
    "function": {
        "name": "sleepy",
        "description": "Test tool that hangs.",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "number"}},
            "required": ["seconds"],
        },
    },
}


def make_counter():
    state = {"calls": 0}

    def counter(label: str) -> str:
        state["calls"] += 1
        return f"counted {label} ({state['calls']})"

    return counter, state


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_valid_tool_call():
    llm = FakeLLM(
        [
            tool_calls_response(("calculator", '{"expression": "25 * 45"}')),
            text_response("The answer is 1125."),
        ]
    )

    result = Agent(llm=llm).run("What is 25 * 45?")

    assert result == "The answer is 1125."
    assert llm.tool_messages()[0]["content"] == "1125"
    assert llm.calls[1]["messages"][-1]["role"] == "tool"


def test_two_tools_in_one_step():
    llm = FakeLLM(
        [
            tool_calls_response(
                ("calculator", '{"expression": "2 * 3"}'),
                ("calculator", '{"expression": "3 * 4"}'),
            ),
            text_response("6 and 12"),
        ]
    )

    result = Agent(llm=llm).run("Multiply both")

    assert result == "6 and 12"
    assert [m["content"] for m in llm.tool_messages()] == ["6", "12"]


def test_direct_answer_without_tools():
    llm = FakeLLM([text_response("Hello!")])

    assert Agent(llm=llm).run("Hi") == "Hello!"
    assert len(llm.calls) == 1


# ---------------------------------------------------------------------------
# Bad tool requests must not crash the loop
# ---------------------------------------------------------------------------

def test_unknown_tool_is_reported():
    llm = FakeLLM(
        [
            tool_calls_response(("delete_everything", "{}")),
            text_response("I cannot do that."),
        ]
    )

    assert Agent(llm=llm).run("Delete everything") == "I cannot do that."
    assert llm.tool_messages()[0]["content"] == "Error: unknown tool 'delete_everything'"


def test_invalid_json_is_reported():
    llm = FakeLLM(
        [
            tool_calls_response(("calculator", "not json")),
            text_response("The tool failed."),
        ]
    )

    assert Agent(llm=llm).run("Calculate") == "The tool failed."
    assert llm.tool_messages()[0]["content"] == "Error: tool arguments must be valid JSON."


def test_missing_argument_is_reported():
    llm = FakeLLM(
        [
            tool_calls_response(("calculator", '{"wrong": "1"}')),
            text_response("ok"),
        ]
    )

    Agent(llm=llm).run("Calculate")

    assert llm.tool_messages()[0]["content"].startswith(
        "Error: missing required arguments"
    )


def test_tool_exception_is_caught():
    llm = FakeLLM(
        [
            tool_calls_response(("calculator", '{"expression": "25 *"}')),
            text_response("The expression was invalid."),
        ]
    )

    result = Agent(llm=llm).run("Calculate 25 *")

    assert result == "The expression was invalid."
    assert llm.tool_messages()[0]["content"].startswith("Tool execution error:")


def test_slow_tool_times_out():
    def sleepy(seconds: float) -> str:
        time.sleep(seconds)
        return "finished"

    register_tool(SLOW_SCHEMA, sleepy, timeout=0.2)

    try:
        llm = FakeLLM(
            [
                tool_calls_response(("sleepy", '{"seconds": 5}')),
                text_response("The tool timed out."),
            ]
        )

        started = time.perf_counter()
        result = Agent(llm=llm).run("Sleep")
        elapsed = time.perf_counter() - started

        assert result == "The tool timed out."
        assert llm.tool_messages()[0]["content"].startswith("Tool execution error:")
        assert elapsed < 2, f"agent waited {elapsed:.1f}s instead of timing out"
    finally:
        unregister_tool("sleepy")


# ---------------------------------------------------------------------------
# Execution limits
# ---------------------------------------------------------------------------

def test_max_steps_stops_the_agent():
    llm = FakeLLM(
        [
            tool_calls_response(("calculator", '{"expression": "1 + 1"}')),
            tool_calls_response(("calculator", '{"expression": "2 + 2"}')),
            tool_calls_response(("calculator", '{"expression": "3 + 3"}')),
        ]
    )

    result = Agent(llm=llm, max_steps=3).run("Keep going")

    assert result == (
        "Agent stopped because the maximum number of steps (3) was reached."
    )
    assert len(llm.calls) == 3


def test_tool_budget_is_enforced():
    llm = FakeLLM(
        [
            tool_calls_response(
                ("calculator", '{"expression": "1 + 1"}'),
                ("calculator", '{"expression": "2 + 2"}'),
            ),
            text_response("done"),
        ]
    )

    result = Agent(llm=llm, max_tool_calls=1).run("Calculate twice")

    assert result == "done"
    messages = llm.tool_messages()
    assert messages[0]["content"] == "2"
    assert messages[1]["content"].startswith("Error: tool budget exhausted")


def test_repeated_identical_call_is_blocked():
    counter, state = make_counter()
    register_tool(COUNTER_SCHEMA, counter)

    try:
        same_call = ("counter", '{"label": "x"}')
        llm = FakeLLM(
            [
                tool_calls_response(same_call),
                tool_calls_response(same_call),
                tool_calls_response(same_call),
                text_response("done"),
            ]
        )

        result = Agent(llm=llm, max_steps=5, max_repeats=2).run("Count")

        assert result == "done"
        assert state["calls"] == 2, "the tool ran more than max_repeats times"
        assert llm.tool_messages()[-1]["content"].startswith(
            "Error: this exact tool call was already executed"
        )
    finally:
        unregister_tool("counter")


def test_calls_per_step_is_limited():
    llm = FakeLLM(
        [
            tool_calls_response(
                ("calculator", '{"expression": "1"}'),
                ("calculator", '{"expression": "2"}'),
                ("calculator", '{"expression": "3"}'),
            ),
            text_response("done"),
        ]
    )

    Agent(llm=llm, max_calls_per_step=2).run("Three calls")

    contents = [m["content"] for m in llm.tool_messages()]
    assert contents[0] == "1"
    assert contents[1] == "2"
    assert contents[2] == "Error: at most 2 tool calls are allowed per step."


# ---------------------------------------------------------------------------
# Empty answers
# ---------------------------------------------------------------------------

def test_empty_answer_is_retried_once():
    llm = FakeLLM([text_response(""), text_response("The answer is 42.")])

    result = Agent(llm=llm).run("What is the answer?")

    assert result == "The answer is 42."
    assert len(llm.calls) == 2
    assert llm.calls[1]["messages"][-1]["role"] == "user"


def test_empty_answer_falls_back():
    llm = FakeLLM([text_response(""), text_response("")])

    result = Agent(llm=llm).run("What is the answer?")

    assert result == "The model returned an empty answer."
    assert len(llm.calls) == 2


if __name__ == "__main__":
    run_tests(
        [
            test_valid_tool_call,
            test_two_tools_in_one_step,
            test_direct_answer_without_tools,
            test_unknown_tool_is_reported,
            test_invalid_json_is_reported,
            test_missing_argument_is_reported,
            test_tool_exception_is_caught,
            test_slow_tool_times_out,
            test_max_steps_stops_the_agent,
            test_tool_budget_is_enforced,
            test_repeated_identical_call_is_blocked,
            test_calls_per_step_is_limited,
            test_empty_answer_is_retried_once,
            test_empty_answer_falls_back,
        ]
    )
