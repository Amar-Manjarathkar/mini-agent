from app.llm_client import LLMClient
from app.tools.registry import TOOL_SCHEMAS


def main():
    llm = LLMClient()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. "
                "Use the calculator tool whenever a mathematical "
                "calculation is requested."
            ),
        },
        {
            "role": "user",
            "content": "Use the calculator tool to calculate 25 * 45.",
        },
    ]

    response = llm.chat(
        messages=messages,
        tools=TOOL_SCHEMAS,
        tool_choice="required",
    )

    choice = response.choices[0]

    print("\nFinish reason:")
    print(choice.finish_reason)

    print("\nContent:")
    print(choice.message.content)

    print("\nTool calls:")

    if choice.message.tool_calls:
        for tool_call in choice.message.tool_calls:
            print("Tool:", tool_call.function.name)
            print("Arguments:", tool_call.function.arguments)
    else:
        print("No tool call")


if __name__ == "__main__":
    main()