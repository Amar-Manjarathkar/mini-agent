"""Shared helpers for the plain-script test files.

No pytest, no server: a FakeLLM replays scripted responses so the agent loop
and the execution limits can be tested deterministically.
"""

import re
import sys
import zlib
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


def tool_calls_response(*calls: tuple[str, str], content: str | None = None):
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
        content=content,
        tool_calls=tool_calls,
        model_dump=lambda: {
            "role": "assistant",
            "content": content,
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


class FakeEmbedder:
    """Deterministic bag-of-words embedder, so RAG tests never need the server."""

    model = "fake-embedder"

    def __init__(self, dimension: int = 64):
        self.dimension = dimension
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension

        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode("utf-8")) % self.dimension] += 1.0

        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeReranker:
    """Deterministic reranker: keyword overlap, or fixed scores, or an error."""

    def __init__(self, scores: list[float] | None = None, error: Exception | None = None):
        self.scores = scores
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: list[str], top_n: int | None = None):
        self.calls.append((query, list(documents)))

        if self.error is not None:
            raise self.error

        if self.scores is not None:
            results = [
                (index, self.scores[index])
                for index in range(min(len(documents), len(self.scores)))
            ]
        else:
            terms = set(re.findall(r"[a-z0-9]+", query.lower()))
            results = []

            for index, document in enumerate(documents):
                words = set(re.findall(r"[a-z0-9]+", document.lower()))
                results.append((index, float(len(terms & words))))

        results.sort(key=lambda entry: entry[1], reverse=True)

        return results[:top_n] if top_n is not None else results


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
