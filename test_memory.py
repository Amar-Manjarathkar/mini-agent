"""Milestone 7: conversation state, persistence, windowing and memory."""

import json
import tempfile
from pathlib import Path

from app.agent import Agent, build_system_prompt
from app.logging_config import setup_logging
from app.memory import configure_memory
from app.state import Conversation, list_sessions
from app.tools.registry import execute_tool

from test_helpers import FakeLLM, run_tests, text_response, tool_calls_response


setup_logging("CRITICAL")


def _turn(conversation: Conversation, question: str, answer: str) -> None:
    conversation.add({"role": "user", "content": question})
    conversation.add({"role": "assistant", "content": answer})


# ---------------------------------------------------------------------------
# 7.1 Conversation state
# ---------------------------------------------------------------------------

def test_new_conversation_has_id():
    conversation = Conversation.new()

    assert conversation.session_id
    assert conversation.messages == []
    assert conversation.path is None  # in-memory only


def test_turns_group_tool_messages():
    conversation = Conversation.new()
    conversation.add({"role": "user", "content": "q1"})
    conversation.add(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": "{}"},
                }
            ],
        }
    )
    conversation.add({"role": "tool", "tool_call_id": "c1", "content": "1"})
    conversation.add({"role": "assistant", "content": "a1"})
    _turn(conversation, "q2", "a2")

    turns = conversation.turns()

    assert len(turns) == 2
    assert len(turns[0]) == 4, "a tool call and its reply belong to one turn"
    assert turns[1][0]["content"] == "q2"


# ---------------------------------------------------------------------------
# 7.3 Windowing
# ---------------------------------------------------------------------------

def test_windowing_keeps_last_turns():
    conversation = Conversation.new()

    for index in range(8):
        _turn(conversation, f"q{index}", f"a{index}")

    window = conversation.windowed_messages(3)

    assert len(window) == 6
    assert window[0]["content"] == "q5"
    assert window[-1]["content"] == "a7"


def test_windowing_never_splits_tool_calls():
    conversation = Conversation.new()
    _turn(conversation, "old", "old answer")
    conversation.add({"role": "user", "content": "new"})
    conversation.add(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": '{"expression": "1"}'},
                }
            ],
        }
    )
    conversation.add({"role": "tool", "tool_call_id": "c1", "content": "1"})
    conversation.add({"role": "assistant", "content": "done"})

    window = conversation.windowed_messages(1)

    assert [message["role"] for message in window] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert window[1]["tool_calls"][0]["id"] == "c1"
    assert window[2]["tool_call_id"] == "c1"


# ---------------------------------------------------------------------------
# 7.2 Persistence
# ---------------------------------------------------------------------------

def test_persistence_roundtrip():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        conversation = Conversation.new(directory=directory)
        _turn(conversation, "hello", "hi there")
        conversation.save()

        loaded = Conversation.load(conversation.session_id, directory)

        assert loaded.messages == conversation.messages
        assert loaded.session_id == conversation.session_id
        assert loaded.created_at == conversation.created_at
        assert not (directory / f"{conversation.session_id}.tmp").exists()


def test_load_missing_session_raises():
    with tempfile.TemporaryDirectory() as temporary:
        try:
            Conversation.load("does-not-exist", Path(temporary))
        except FileNotFoundError:
            return

        raise AssertionError("expected FileNotFoundError")


def test_list_sessions():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        first = Conversation.new("20260101-000000-aaaaaa", directory)
        second = Conversation.new("20260102-000000-bbbbbb", directory)
        first.save()
        second.save()

        assert list_sessions(directory) == [second.session_id, first.session_id]


def test_session_persisted_to_disk():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        conversation = Conversation.new(directory=directory)
        llm = FakeLLM([text_response("hi")])

        Agent(llm=llm).run("hello", conversation)

        path = directory / f"{conversation.session_id}.json"
        assert path.exists(), "Agent.run did not save the session"

        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["messages"][0]["content"] == "hello"
        assert data["messages"][-1]["content"] == "hi"


# ---------------------------------------------------------------------------
# 7.4 Memory
# ---------------------------------------------------------------------------

def test_memory_add_search_render():
    store = configure_memory(None)

    store.add("The user's name is Amar.")
    store.add("The user prefers metric units.")

    assert "Amar" in store.render()

    hits = store.search("which units do I prefer")
    assert hits and "metric" in hits[0].text

    store.add("  the user's name is amar.  ")
    assert len(store.all()) == 2, "duplicates should not be stored"


def test_remember_and_recall_tools():
    store = configure_memory(None)

    written = execute_tool("remember", '{"text": "The project deadline is Friday"}')
    assert written.startswith("Remembered:")

    found = execute_tool("recall", '{"query": "deadline"}')
    assert "Friday" in found

    # Wrong keyword: fall back to the newest facts instead of answering nothing.
    fallback = execute_tool("recall", '{"query": "zzzzz"}')
    assert fallback.startswith("No exact match")
    assert "Friday" in fallback

    assert len(store.all()) == 1

    # Empty store still says so plainly.
    empty = configure_memory(None)
    assert execute_tool("recall", '{"query": "deadline"}').startswith(
        "No memories match"
    )
    assert empty.all() == []


def test_recall_matches_word_prefixes():
    store = configure_memory(None)
    store.add("Amar prefers metric units.")

    assert store.search("preferences"), "prefix matching should find 'prefers'"
    assert store.search("units")


def test_memory_injected_into_prompt():
    store = configure_memory(None)

    assert "Facts you already know" not in build_system_prompt()

    store.add("The user's name is Amar.")

    prompt = build_system_prompt()
    assert "Facts you already know" in prompt
    assert "Amar" in prompt


# ---------------------------------------------------------------------------
# 7.5 Agent + conversation + memory
# ---------------------------------------------------------------------------

def test_agent_carries_conversation_history():
    configure_memory(None)
    conversation = Conversation.new()

    llm = FakeLLM(
        [text_response("Nice to meet you."), text_response("Your name is Amar.")]
    )
    agent = Agent(llm=llm)

    agent.run("My name is Amar.", conversation)
    agent.run("What is my name?", conversation)

    sent = [message.get("content") for message in llm.calls[1]["messages"]]

    assert "My name is Amar." in sent
    assert sent[-1] == "What is my name?"
    assert len(conversation.messages) == 4


def test_agent_applies_history_window():
    configure_memory(None)
    conversation = Conversation.new()
    _turn(conversation, "old question", "old answer")
    _turn(conversation, "recent question", "recent answer")

    llm = FakeLLM([text_response("ok")])
    Agent(llm=llm, max_history_turns=1).run("new question", conversation)

    sent = [message.get("content") for message in llm.calls[0]["messages"]]

    assert "old question" not in sent
    assert "recent question" in sent
    assert sent[-1] == "new question"


def test_agent_persists_turn_with_tool_call():
    configure_memory(None)
    conversation = Conversation.new()

    llm = FakeLLM(
        [
            tool_calls_response(("calculator", '{"expression": "2 + 2"}')),
            text_response("4"),
        ]
    )
    Agent(llm=llm).run("2 + 2?", conversation)

    roles = [message["role"] for message in conversation.messages]

    assert roles == ["user", "assistant", "tool", "assistant"]
    assert conversation.messages[1]["tool_calls"][0]["function"]["name"] == "calculator"
    assert conversation.messages[2]["content"] == "4"
    assert conversation.messages[-1]["content"] == "4"


def test_nudge_is_not_persisted():
    configure_memory(None)
    conversation = Conversation.new()

    llm = FakeLLM([text_response(""), text_response("42")])
    Agent(llm=llm).run("What is the answer?", conversation)

    assert [message["role"] for message in conversation.messages] == [
        "user",
        "assistant",
    ]
    assert conversation.messages[-1]["content"] == "42"
    assert "_nudge" not in json.dumps(conversation.messages)
    assert all(
        "_nudge" not in message for message in llm.calls[1]["messages"]
    ), "private keys must be stripped before the request"


def test_agent_uses_remember_tool():
    store = configure_memory(None)

    llm = FakeLLM(
        [
            tool_calls_response(
                ("remember", '{"text": "The user prefers metric units"}')
            ),
            text_response("Noted."),
        ]
    )
    Agent(llm=llm).run("Remember that I prefer metric units")

    assert any("metric" in item.text for item in store.all())

    # The next session must see the fact without calling recall.
    llm_again = FakeLLM([text_response("ok")])
    Agent(llm=llm_again).run("hello")

    assert "metric" in llm_again.calls[0]["messages"][0]["content"]


if __name__ == "__main__":
    run_tests(
        [
            test_new_conversation_has_id,
            test_turns_group_tool_messages,
            test_windowing_keeps_last_turns,
            test_windowing_never_splits_tool_calls,
            test_persistence_roundtrip,
            test_load_missing_session_raises,
            test_list_sessions,
            test_session_persisted_to_disk,
            test_memory_add_search_render,
            test_remember_and_recall_tools,
            test_recall_matches_word_prefixes,
            test_memory_injected_into_prompt,
            test_agent_carries_conversation_history,
            test_agent_applies_history_window,
            test_agent_persists_turn_with_tool_call,
            test_nudge_is_not_persisted,
            test_agent_uses_remember_tool,
        ]
    )
