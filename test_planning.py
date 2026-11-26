"""Milestone 9 tests: plan state, validation and persistence (9.1)."""

import json
import tempfile
from pathlib import Path

from app.logging_config import setup_logging
from app.agent import Agent, Budget, build_step_prompt
from app.planning import (
    MAX_PLAN_STEPS,
    Plan,
    PlanStep,
    parse_plan,
)
from app.planner import extract_json, fallback_plan, make_plan
from app.state import Conversation

from test_helpers import FakeLLM, run_tests, text_response, tool_calls_response


setup_logging("CRITICAL")


# ---------------------------------------------------------------------------
# 9.1 Plan state
# ---------------------------------------------------------------------------

def test_parse_plan_accepts_valid_payload():
    plan = parse_plan(
        {
            "steps": [
                {"goal": "Read sales.csv"},
                {"goal": "Total the revenue column"},
                {"goal": "Write report.md"},
            ],
            "notes": "three independent steps",
        },
        goal="Write a revenue report",
    )

    assert plan.goal == "Write a revenue report"
    assert [step.goal for step in plan.steps] == [
        "Read sales.csv",
        "Total the revenue column",
        "Write report.md",
    ]
    assert [step.index for step in plan.steps] == [0, 1, 2]
    assert all(step.status == "pending" for step in plan.steps)
    assert plan.notes == "three independent steps"
    assert plan.truncated is False


def test_parse_plan_rejects_non_object():
    try:
        parse_plan("not a plan", goal="x")  # type: ignore[arg-type]
    except ValueError as exc:
        assert "JSON object" in str(exc)
        return

    raise AssertionError("expected ValueError for a non-object plan")


def test_parse_plan_rejects_missing_or_empty_steps():
    for payload in ({}, {"steps": []}, {"steps": "read the file"}):
        try:
            parse_plan(payload, goal="x")
        except ValueError as exc:
            assert "non-empty list" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {payload!r}")


def test_parse_plan_rejects_bad_step_goal():
    for step in ({"goal": ""}, {"goal": "   "}, {"goal": 5}, {"note": "no goal"}):
        try:
            parse_plan({"steps": [{"goal": "ok"}, step]}, goal="x")
        except ValueError as exc:
            assert "step 2" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {step!r}")


def test_parse_plan_requires_string_notes():
    try:
        parse_plan({"steps": [{"goal": "a"}], "notes": 7}, goal="x")
    except ValueError as exc:
        assert "notes" in str(exc)
        return

    raise AssertionError("expected ValueError for numeric notes")


def test_parse_plan_truncates_long_plans():
    payload = {"steps": [{"goal": f"step {i}"} for i in range(MAX_PLAN_STEPS + 4)]}

    plan = parse_plan(payload, goal="x")

    assert len(plan.steps) == MAX_PLAN_STEPS
    assert plan.truncated is True
    assert plan.steps[-1].goal == f"step {MAX_PLAN_STEPS - 1}"


def test_plan_tracks_progress():
    plan = parse_plan(
        {"steps": [{"goal": "one"}, {"goal": "two"}, {"goal": "three"}]},
        goal="x",
    )

    assert plan.next_pending() is plan.steps[0]
    assert plan.finished is False
    assert plan.failed is False

    plan.steps[0].status = "done"
    plan.steps[1].status = "failed"
    plan.steps[1].error = "file not found"

    assert plan.next_pending() is plan.steps[2]
    assert plan.failed is True

    plan.steps[2].status = "skipped"
    lines = plan.render().splitlines()
    assert lines[2] == "[!] 2. two"
    assert lines[3] == "      error: file not found"


def test_plan_roundtrip_preserves_state():
    plan = parse_plan(
        {"steps": [{"goal": "read"}, {"goal": "write"}], "notes": "n"},
        goal="goal",
    )
    plan.steps[0].status = "done"
    plan.steps[0].observation = "5 rows"
    plan.steps[1].status = "failed"
    plan.steps[1].error = "disk full"
    plan.steps[1].attempts = 2
    plan.status = "failed"
    plan.replans = 1

    restored = Plan.from_dict(json.loads(json.dumps(plan.to_dict())))

    assert restored.goal == plan.goal
    assert restored.notes == "n"
    assert restored.status == "failed"
    assert restored.replans == 1
    assert [step.status for step in restored.steps] == ["done", "failed"]
    assert restored.steps[0].observation == "5 rows"
    assert restored.steps[1].error == "disk full"
    assert restored.steps[1].attempts == 2


def test_plan_from_dict_tolerates_unknown_status():
    step = PlanStep.from_dict({"goal": "x", "status": "exploded"})
    plan = Plan.from_dict({"goal": "g", "steps": [], "status": "exploded"})

    assert step.status == "pending"
    assert plan.status == "active"


def test_conversation_persists_plan():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        conversation = Conversation.new("plan-session", directory=directory)
        conversation.add({"role": "user", "content": "make a report"})
        conversation.plan = parse_plan(
            {"steps": [{"goal": "read"}, {"goal": "write"}]},
            goal="make a report",
        )
        conversation.plan.steps[0].status = "done"
        conversation.save()

        loaded = Conversation.load("plan-session", directory=directory)

        assert loaded.plan is not None
        assert loaded.plan.goal == "make a report"
        assert loaded.plan.steps[0].status == "done"
        assert loaded.messages[0]["content"] == "make a report"


def test_session_without_plan_still_loads():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        path = directory / "legacy.json"
        path.write_text(
            json.dumps(
                {
                    "session_id": "legacy",
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ),
            encoding="utf-8",
        )

        loaded = Conversation.load("legacy", directory=directory)

        assert loaded.plan is None
        assert loaded.messages[0]["content"] == "hi"


# ---------------------------------------------------------------------------
# 9.2 Planner step
# ---------------------------------------------------------------------------

def test_make_plan_parses_plain_json():
    client = FakeLLM(
        [
            text_response(
                '{"steps": [{"goal": "Read sales.csv"}, '
                '{"goal": "Total the revenue column"}]}'
            )
        ]
    )

    plan = make_plan("Summarise sales", client)

    assert [step.goal for step in plan.steps] == [
        "Read sales.csv",
        "Total the revenue column",
    ]
    assert client.calls[0]["tools"] is None, "planner must not receive tools"
    assert client.calls[0]["messages"][-1]["content"] == "Summarise sales"


def test_extract_json_handles_fences_and_prose():
    fenced = '```json\n{"steps": [{"goal": "a"}]}\n```'
    assert extract_json(fenced)["steps"][0]["goal"] == "a"

    chatty = 'Sure! Here is the plan:\n{"steps": [{"goal": "b"}]}\nHope that helps.'
    assert extract_json(chatty)["steps"][0]["goal"] == "b"


def test_extract_json_rejects_noise():
    for text in ("", "   ", "I cannot plan this.", '{"steps": [}'):
        try:
            extract_json(text)
        except ValueError:
            continue

        raise AssertionError(f"expected ValueError for {text!r}")


def test_make_plan_falls_back_on_unusable_output():
    client = FakeLLM([text_response("I would rather not.")])

    plan = make_plan("do the thing", client)

    assert len(plan.steps) == 1
    assert plan.steps[0].goal == "do the thing"
    assert plan.notes.startswith("single-step fallback")
    assert plan.status == "active"


def test_make_plan_falls_back_when_the_call_fails():
    class Broken:
        def chat(self, *args, **kwargs):
            raise RuntimeError("chat server down")

    plan = make_plan("do the thing", Broken())

    assert len(plan.steps) == 1
    assert plan.steps[0].goal == "do the thing"
    assert "planner call failed" in plan.notes


def test_make_plan_enforces_the_step_cap():
    payload = '{"steps": [' + ", ".join(
        f'{{"goal": "step {i}"}}' for i in range(MAX_PLAN_STEPS + 3)
    ) + "]}"

    plan = make_plan("x", FakeLLM([text_response(payload)]))

    assert len(plan.steps) == MAX_PLAN_STEPS
    assert plan.truncated is True


def test_fallback_plan_is_a_usable_plan():
    plan = fallback_plan("question", "because")

    assert isinstance(plan, Plan)
    assert plan.steps == [PlanStep(goal="question", index=0)]
    assert plan.render().startswith("Goal: question")


# ---------------------------------------------------------------------------
# 9.3 Executor
# ---------------------------------------------------------------------------

def _three_step_plan() -> Plan:
    return parse_plan(
        {
            "steps": [
                {"goal": "Read sales.csv"},
                {"goal": "Total the revenue column"},
                {"goal": "Write report.md"},
            ]
        },
        goal="Write a revenue report",
    )


def test_run_plan_executes_steps_in_order():
    llm = FakeLLM(
        [
            text_response("sales.csv has 5 rows"),
            text_response("total revenue is 998.37"),
            text_response("Wrote report.md"),
            text_response("Revenue is 998.37 across 5 rows (report.md)."),
        ]
    )
    agent = Agent(llm)
    conversation = Conversation.new()
    plan = _three_step_plan()

    answer = agent.run_plan("Write a revenue report", conversation, plan=plan)

    assert answer == "Revenue is 998.37 across 5 rows (report.md)."
    assert [step.status for step in plan.steps] == ["done", "done", "done"]
    assert [step.observation for step in plan.steps] == [
        "sales.csv has 5 rows",
        "total revenue is 998.37",
        "Wrote report.md",
    ]
    assert plan.status == "done"
    assert len(llm.calls) == 4, "three steps plus one synthesis"

    synthesis_prompt = llm.calls[3]["messages"][-1]["content"]
    assert "Answer the user's original question directly" in synthesis_prompt
    assert "Do not describe the plan" in synthesis_prompt

    # Each later step sees the earlier observations in its instruction.
    second_instruction = llm.calls[1]["messages"][-1]["content"]
    assert "sales.csv has 5 rows" in second_instruction
    assert "Now do only this step: Total the revenue column" in second_instruction

    third_instruction = llm.calls[2]["messages"][-1]["content"]
    assert "total revenue is 998.37" in third_instruction


def test_run_plan_stops_when_a_step_fails():
    llm = FakeLLM(
        [
            text_response("sales.csv has 5 rows"),
            text_response(
                "Agent stopped because the maximum number of steps (6) was reached."
            ),
            text_response(
                "Agent stopped because the maximum number of steps (6) was reached."
            ),
        ]
    )
    agent = Agent(llm)
    plan = _three_step_plan()

    answer = agent.run_plan("Write a revenue report", Conversation.new(), plan=plan)

    assert [step.status for step in plan.steps] == [
        "done",
        "failed",
        "pending",
    ]
    assert plan.status == "failed"
    assert plan.steps[1].attempts == 2, "the step should be retried once"
    assert answer.startswith("Plan stopped at step 2 of 3")
    assert "sales.csv has 5 rows" in answer
    assert plan.steps[1].error.startswith("Agent stopped because")


def test_run_plan_uses_the_planner_by_default():
    llm = FakeLLM(
        [
            text_response('{"steps": [{"goal": "Say hello"}]}'),
            text_response("hello"),
        ]
    )
    agent = Agent(llm)

    answer = agent.run_plan("greet me", Conversation.new())

    assert answer == "hello"
    assert len(llm.calls) == 2
    assert llm.calls[0]["tools"] is None, "the planner must not see tool schemas"
    assert "greet me" in llm.calls[0]["messages"][-1]["content"]


def test_run_plan_shares_one_tool_budget():
    llm = FakeLLM(
        [
            # Step 1 spends both of the plan's tool calls (max_tool_calls=1
            # times two steps), so step 2 must be blocked. With a budget per
            # step, the third call would have executed.
            tool_calls_response(
                ("calculator", '{"expression": "1 + 1"}'),
                ("calculator", '{"expression": "2 + 2"}'),
            ),
            text_response("two sums"),
            tool_calls_response(("calculator", '{"expression": "3 + 3"}')),
            text_response("blocked"),
            text_response("synthesised answer"),
        ]
    )
    agent = Agent(llm, max_tool_calls=1)
    conversation = Conversation.new()
    plan = parse_plan(
        {"steps": [{"goal": "add twice"}, {"goal": "add again"}]},
        goal="do sums",
    )

    agent.run_plan("do sums", conversation, plan=plan)

    tool_replies = [
        message["content"]
        for message in conversation.messages
        if message.get("role") == "tool"
    ]

    assert len(tool_replies) == 3
    assert "2" in tool_replies[0]
    assert "4" in tool_replies[1]
    assert tool_replies[2].startswith("Error: tool budget exhausted")


def test_run_plan_skips_steps_already_done():
    llm = FakeLLM(
        [text_response("second result"), text_response("combined answer")]
    )
    plan = parse_plan(
        {"steps": [{"goal": "first"}, {"goal": "second"}]},
        goal="resume",
    )
    plan.steps[0].status = "done"
    plan.steps[0].observation = "first result"

    answer = Agent(llm).run_plan("resume", Conversation.new(), plan=plan)

    assert answer == "combined answer"
    assert plan.steps[0].observation == "first result"

    prompts = [call["messages"][-1]["content"] for call in llm.calls]
    assert not any("Now do only this step: first" in text for text in prompts), (
        "the finished step must not call the model again"
    )


def test_step_prompt_caps_long_observations():
    plan = parse_plan(
        {"steps": [{"goal": "first"}, {"goal": "second"}]},
        goal="goal",
    )
    plan.steps[0].status = "done"
    plan.steps[0].observation = "word " * 500

    prompt = build_step_prompt(plan, plan.steps[1], 2)

    assert "..." in prompt
    assert len(prompt) < 1500
    assert "Now do only this step: second" in prompt


def test_run_plan_persists_plan_and_trace():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        conversation = Conversation.new("planned", directory=directory)
        llm = FakeLLM([text_response("done reading")])
        plan = parse_plan({"steps": [{"goal": "read"}]}, goal="read it")

        Agent(llm).run_plan("read it", conversation, plan=plan)

        loaded = Conversation.load("planned", directory=directory)

        assert loaded.plan is not None
        assert loaded.plan.status == "done"
        assert loaded.plan.steps[0].observation == "done reading"

        contents = [message.get("content") or "" for message in loaded.messages]
        assert any("Plan step 1 of 1" in text for text in contents)
        assert "done reading" in contents


def test_run_plan_records_react_trace():
    llm = FakeLLM(
        [
            tool_calls_response(
                ("calculator", '{"expression": "2 + 2"}'),
                content="I need to add the numbers.",
            ),
            text_response("4"),
        ]
    )
    plan = parse_plan({"steps": [{"goal": "compute 2+2"}]}, goal="compute")

    Agent(llm).run_plan("compute", Conversation.new(), plan=plan)

    trace = plan.steps[0].trace

    assert trace == [
        "thought: I need to add the numbers.",
        'action: calculator({"expression": "2 + 2"})',
    ]
    assert "action: calculator" in plan.render()
    assert "observation: 4" in plan.render()


def test_trace_is_persisted_with_the_plan():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        conversation = Conversation.new("traced", directory=directory)
        llm = FakeLLM(
            [
                tool_calls_response(("calculator", '{"expression": "6 * 7"}')),
                text_response("42"),
            ]
        )
        plan = parse_plan({"steps": [{"goal": "multiply"}]}, goal="multiply")

        Agent(llm).run_plan("multiply", conversation, plan=plan)

        loaded = Conversation.load("traced", directory=directory)

        assert loaded.plan.steps[0].trace == [
            'action: calculator({"expression": "6 * 7"})'
        ]
        assert loaded.plan.steps[0].observation == "42"


# ---------------------------------------------------------------------------
# 9.5 Guards: retry, replan, budget
# ---------------------------------------------------------------------------

def test_a_failed_step_is_retried_and_can_recover():
    llm = FakeLLM(
        [
            text_response(
                "Agent stopped because the maximum number of steps (6) was reached."
            ),
            text_response("recovered"),
        ]
    )
    plan = parse_plan({"steps": [{"goal": "finish it"}]}, goal="finish")
    agent = Agent(llm, max_step_attempts=2, max_replans=0)

    answer = agent.run_plan("finish", Conversation.new(), plan=plan)

    assert answer == "recovered"
    assert plan.steps[0].status == "done"
    assert plan.steps[0].attempts == 2
    assert plan.status == "done"

    retry_prompt = llm.calls[-1]["messages"][-1]["content"]
    assert "previous attempt at this step failed" in retry_prompt
    assert "Try a different approach." in retry_prompt


def test_retry_budget_is_bounded():
    failure = "Agent stopped because the maximum number of steps (6) was reached."
    llm = FakeLLM([text_response(failure) for _ in range(5)])
    plan = parse_plan({"steps": [{"goal": "impossible"}]}, goal="impossible")
    agent = Agent(llm, max_step_attempts=2, max_replans=0)

    agent.run_plan("impossible", Conversation.new(), plan=plan)

    assert plan.steps[0].attempts == 2
    assert len(llm.calls) == 2, "no more attempts than the retry budget"
    assert plan.status == "failed"


def test_replan_replaces_the_remaining_work():
    failure = "Agent stopped because the maximum number of steps (6) was reached."
    llm = FakeLLM(
        [
            text_response(failure),
            text_response(failure),
            text_response("recovered by the new step"),
        ]
    )
    plan = parse_plan(
        {"steps": [{"goal": "original plan"}]},
        goal="recover",
    )

    replans = []

    def fake_replanner(current_plan, failed_step):
        replans.append(failed_step.goal)
        return [PlanStep(goal="alternative step")]

    agent = Agent(llm, max_step_attempts=2, max_replans=1)

    answer = agent.run_plan(
        "recover",
        Conversation.new(),
        plan=plan,
        replanner=fake_replanner,
    )

    assert replans == ["original plan"]
    assert answer == "recovered by the new step"
    assert [step.goal for step in plan.steps] == [
        "original plan",
        "alternative step",
    ]
    assert plan.steps[0].status == "skipped", "superseded step keeps its trace"
    assert plan.steps[1].status == "done"
    assert plan.replans == 1
    assert plan.status == "done"


def test_replanning_is_bounded():
    failure = "Agent stopped because the maximum number of steps (6) was reached."
    llm = FakeLLM(
        [
            text_response(failure),
            text_response(failure),
            text_response(failure),
            text_response(failure),
        ]
    )
    plan = parse_plan({"steps": [{"goal": "never works"}]}, goal="stuck")
    calls = []

    def fake_replanner(current_plan, failed_step):
        calls.append(failed_step.goal)
        return [PlanStep(goal="also fails")]

    agent = Agent(llm, max_step_attempts=2, max_replans=1)

    agent.run_plan(
        "stuck",
        Conversation.new(),
        plan=plan,
        replanner=fake_replanner,
    )

    assert calls == ["never works"], "only one replan is allowed"
    assert plan.replans == 1
    assert plan.status == "failed"
    assert plan.steps[-1].status == "failed"


def test_a_step_whose_tools_all_failed_is_not_successful():
    llm = FakeLLM(
        [
            tool_calls_response(("calculator", '{"expression": "25 *"}')),
            text_response("The answer is probably 5."),
        ]
    )
    plan = parse_plan({"steps": [{"goal": "compute"}]}, goal="compute")
    agent = Agent(llm, max_step_attempts=1, max_replans=0)

    answer = agent.run_plan("compute", Conversation.new(), plan=plan)

    assert plan.steps[0].status == "failed"
    assert "Every tool call in this step failed" in plan.steps[0].error
    assert plan.status == "failed"
    assert answer.startswith("Plan stopped at step 1 of 1")


def test_budget_exhaustion_skips_remaining_steps():
    plan = parse_plan(
        {"steps": [{"goal": "first"}, {"goal": "second"}]},
        goal="budget",
    )
    exhausted = Budget(max_llm_calls=0, max_tool_calls=0)
    agent = Agent(FakeLLM([]), max_steps=1)

    answer = agent._execute_plan(plan, [], exhausted)

    assert plan.steps[0].status == "skipped"
    assert plan.steps[0].error == "plan LLM budget exhausted"
    assert plan.steps[1].status == "pending"
    assert plan.status == "failed"
    assert answer.startswith("Plan stopped at step 1 of 2")


if __name__ == "__main__":
    run_tests(
        [
            test_parse_plan_accepts_valid_payload,
            test_parse_plan_rejects_non_object,
            test_parse_plan_rejects_missing_or_empty_steps,
            test_parse_plan_rejects_bad_step_goal,
            test_parse_plan_requires_string_notes,
            test_parse_plan_truncates_long_plans,
            test_plan_tracks_progress,
            test_plan_roundtrip_preserves_state,
            test_plan_from_dict_tolerates_unknown_status,
            test_conversation_persists_plan,
            test_session_without_plan_still_loads,
            test_make_plan_parses_plain_json,
            test_extract_json_handles_fences_and_prose,
            test_extract_json_rejects_noise,
            test_make_plan_falls_back_on_unusable_output,
            test_make_plan_falls_back_when_the_call_fails,
            test_make_plan_enforces_the_step_cap,
            test_fallback_plan_is_a_usable_plan,
            test_run_plan_executes_steps_in_order,
            test_run_plan_stops_when_a_step_fails,
            test_run_plan_uses_the_planner_by_default,
            test_run_plan_shares_one_tool_budget,
            test_run_plan_skips_steps_already_done,
            test_step_prompt_caps_long_observations,
            test_run_plan_persists_plan_and_trace,
            test_run_plan_records_react_trace,
            test_trace_is_persisted_with_the_plan,
            test_a_failed_step_is_retried_and_can_recover,
            test_retry_budget_is_bounded,
            test_replan_replaces_the_remaining_work,
            test_replanning_is_bounded,
            test_a_step_whose_tools_all_failed_is_not_successful,
            test_budget_exhaustion_skips_remaining_steps,
        ]
    )
