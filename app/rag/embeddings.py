"""Embedding client (Milestone 8.2).

Talks to a dedicated llama-server started with `--embeddings`.
nomic-embed-text expects task prefixes, which is why documents and queries
go through separate methods.
"""

from __future__ import annotations

import os

from openai import OpenAI


EMBEDDING_BASE_URL = os.getenv(
    "MINI_AGENT_EMBEDDING_URL", "http://127.0.0.1:8081/v1"
)
EMBEDDING_MODEL = os.getenv(
    "MINI_AGENT_EMBEDDING_MODEL",
    "nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0",
)

DOCUMENT_PREFIX = "search_document"
QUERY_PREFIX = "search_query"


class EmbeddingClient:
    def __init__(
        self,
        base_url: str = EMBEDDING_BASE_URL,
        model: str = EMBEDDING_MODEL,
        timeout: float = 60.0,
    ):
        self.client = OpenAI(base_url=base_url, api_key="local", timeout=timeout)
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, DOCUMENT_PREFIX)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], QUERY_PREFIX)[0]

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []

        response = self.client.embeddings.create(
            model=self.model,
            input=[f"{prefix}: {text}" for text in texts],
        )

        return [item.embedding for item in response.data]


_client: EmbeddingClient | None = None


def embedding_client() -> EmbeddingClient:
    global _client

    if _client is None:
        _client = EmbeddingClient()

    return _client


def configure_embeddings(client: EmbeddingClient | None = None) -> EmbeddingClient:
    """Replace the process client. Tests pass a deterministic fake."""

    global _client
    _client = client if client is not None else EmbeddingClient()
    return _client
