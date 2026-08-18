from openai import OpenAI


class LLMClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M",
    ):
        self.client = OpenAI(
            base_url=base_url,
            api_key="local",
        )

        self.model = model

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if tools:
            kwargs["tools"] = tools

        if tool_choice:
            kwargs["tool_choice"] = tool_choice

        return self.client.chat.completions.create(**kwargs)