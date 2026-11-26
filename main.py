import argparse
import logging
import sys

from app.agent import Agent
from app.llm_client import LLMClient
from app.logging_config import setup_logging
from app.memory import memory_store
from app.state import SESSIONS_DIR, Conversation, list_sessions


DEFAULT_PROMPT = "What is 100 / 34624365?"

HELP_TEXT = """
Commands:
  /help      show this help
  /history   show the last 10 stored messages
  /memory    show long-term memory
  /plan      toggle planning mode on/off
  /trace     show the plan and how each step ran
  /new       start a new session
  /exit      save and quit

Anything else is sent to the agent. The session is saved after every turn.
""".strip()


def build_agent() -> Agent:
    return Agent(
        llm=LLMClient(),
        max_steps=6,
        max_tool_calls=8,
        max_history_turns=6,
    )


def print_answer(result: str) -> None:
    print("\n==============================")
    print("FINAL ANSWER")
    print("==============================")
    print(result)


def print_history(conversation: Conversation, limit: int = 10) -> None:
    messages = conversation.messages[-limit:]

    if not messages:
        print("(no messages yet)")
        return

    for message in messages:
        role = message.get("role", "?")
        content = (message.get("content") or "").strip().replace("\n", " ")

        if message.get("tool_calls"):
            names = ", ".join(
                call.get("function", {}).get("name", "?")
                for call in message["tool_calls"]
            )
            content = f"[tool calls: {names}]"

        if len(content) > 110:
            content = content[:110] + "..."

        print(f"  {role:<9} {content}")


def print_memory() -> None:
    rendered = memory_store().render(limit=20)
    print(rendered or "(memory is empty)")


def print_plan(conversation: Conversation) -> None:
    if conversation.plan is None:
        print("(no plan yet — use /plan then ask something)")
        return

    print(conversation.plan.render())
    print(f"Status: {conversation.plan.status}")


def chat(
    agent: Agent,
    conversation: Conversation,
    plan_mode: bool = False,
) -> Conversation:
    print(f"Session {conversation.session_id}")
    print("Type /help for commands, /exit to quit.")

    if plan_mode:
        print("Planning mode is ON (/plan to turn it off).")

    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        command = line.lower()

        if command in ("/exit", "/quit"):
            break

        if command == "/help":
            print(HELP_TEXT)
            continue

        if command == "/history":
            print_history(conversation)
            continue

        if command == "/memory":
            print_memory()
            continue

        if command == "/plan":
            plan_mode = not plan_mode
            print(f"Planning mode {'ON' if plan_mode else 'OFF'}.")
            continue

        if command == "/trace":
            print_plan(conversation)
            continue

        if command == "/new":
            conversation = Conversation.new(directory=SESSIONS_DIR)
            print(f"Started session {conversation.session_id}")
            continue

        if plan_mode:
            answer = agent.run_plan(line, conversation)
        else:
            answer = agent.run(line, conversation)

        print(f"\nAgent: {answer}")

    return conversation


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-agent CLI")
    parser.add_argument("prompt", nargs="*", help="one-shot question")
    parser.add_argument("--session", help="session id to resume or create")
    parser.add_argument("--chat", action="store_true", help="interactive chat")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="plan first, then execute the plan step by step",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="list saved session ids and exit",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("mini_agent.main")

    if args.list_sessions:
        sessions = list_sessions(SESSIONS_DIR)

        if not sessions:
            print(f"No sessions in {SESSIONS_DIR}")
        else:
            print("\n".join(sessions))

        return

    if args.session:
        try:
            conversation = Conversation.load(args.session, SESSIONS_DIR)
            logger.info("resumed session %s", args.session)
        except FileNotFoundError:
            conversation = Conversation.new(args.session, SESSIONS_DIR)
            logger.info("new session %s", args.session)
    else:
        conversation = Conversation.new(directory=SESSIONS_DIR)

    agent = build_agent()

    if args.chat:
        conversation = chat(agent, conversation, plan_mode=args.plan)
        print(f"\nSession saved to {conversation.path}")
        return

    user_input = " ".join(args.prompt).strip() or DEFAULT_PROMPT
    logger.info("user: %s", user_input)

    if args.plan:
        result = agent.run_plan(user_input, conversation)
    else:
        result = agent.run(user_input, conversation)

    print_answer(result)
    print(f"\nSession: {conversation.session_id}")
    print(f"Saved to: {conversation.path}")


if __name__ == "__main__":
    sys.exit(main())
