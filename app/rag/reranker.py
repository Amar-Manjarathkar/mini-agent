"""Cross-encoder reranker client (retrieval hardening).

Dense retrieval compares independent vectors; a reranker reads the query and
the passage *together* and scores relevance. That fixes the classic failure
where a chunk is semantically nearby but does not actually answer the query.

Served by llama-server with `--reranking` on port 8082.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request


RERANK_BASE_URL = os.getenv(
    "MINI_AGENT_RERANK_URL", "http://127.0.0.1:8082/v1"
)
RERANK_MODEL = os.getenv(
    "MINI_AGENT_RERANK_MODEL",
    "gpustack/bge-reranker-v2-m3-GGUF:Q8_0",
)


def parse_rerank_response(payload: dict) -> list[tuple[int, float]]:
    """Normalise the server payload into [(document_index, score)], best first."""

    results = payload.get("results") or []

    parsed = [
        (int(entry["index"]), float(entry["relevance_score"]))
        for entry in results
        if "index" in entry and "relevance_score" in entry
    ]

    parsed.sort(key=lambda entry: entry[1], reverse=True)
    return parsed


def _sigmoid(value: float) -> float:
    # Clamped to keep exp() from overflowing on extreme logits.
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def to_probabilities(scores: list[float]) -> list[float]:
    """Map raw cross-encoder logits to 0..1.

    llama-server returns logits (e.g. 4.70 vs -11.03), which are hard to read
    next to cosine similarities. The sigmoid is monotonic, so the ranking is
    unchanged; only the printed number becomes interpretable. If a future
    server build returns probabilities already, they are passed through.
    """

    if not scores:
        return []

    if all(0.0 <= score <= 1.0 for score in scores):
        return list(scores)

    return [_sigmoid(score) for score in scores]


class RerankerClient:
    def __init__(
        self,
        base_url: str = RERANK_BASE_URL,
        model: str = RERANK_MODEL,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
        }

        if top_n is not None:
            payload["top_n"] = top_n

        request = urllib.request.Request(
            f"{self.base_url}/rerank",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))

        parsed = parse_rerank_response(body)
        probabilities = to_probabilities([score for _, score in parsed])

        return [
            (index, score)
            for (index, _), score in zip(parsed, probabilities)
        ]


_client: RerankerClient | None = None
_disabled = False


def reranker() -> RerankerClient | None:
    global _client

    if _disabled:
        return None

    if _client is None:
        _client = RerankerClient()

    return _client


def configure_reranker(client: RerankerClient) -> RerankerClient:
    """Use a specific client (tests pass a fake) and enable reranking."""

    global _client, _disabled
    _client = client
    _disabled = False
    return client


def disable_reranker() -> None:
    global _disabled
    _disabled = True
