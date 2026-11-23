import logging
import sys

from app.agent import Agent
from app.llm_client import LLMClient
from app.logging_config import setup_logging


DEFAULT_PROMPT = "What is 100 / 34624365?"


def main():
    setup_logging()

    logger = logging.getLogger("mini_agent.main")

    user_input = " ".join(sys.argv[1:]).strip() or DEFAULT_PROMPT

    logger.info("user: %s", user_input)

    llm = LLMClient()

    agent = Agent(
        llm=llm,
        max_steps=6,
        max_tool_calls=8,
    )

    result = agent.run(user_input)

    print("\n==============================")
    print("FINAL ANSWER")
    print("==============================")
    print(result)


if __name__ == "__main__":
    main()
