from app.llm_client import LLMClient


def main():
    llm = LLMClient()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant.",
        },
        {
            "role": "user",
            "content": "What is an AI agent? Explain it clearly in about 150 words.",
        },
    ]

    response = llm.chat(messages)

    choice = response.choices[0]

    print("\nAssistant:")
    print(choice.message.content)

    print("\n--- DEBUG ---")
    print("Finish reason:", choice.finish_reason)

    if hasattr(response, "usage") and response.usage:
        print("Usage:", response.usage)


if __name__ == "__main__":
    main()