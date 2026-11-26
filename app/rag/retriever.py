"""Hybrid retrieval (dense + BM25) and reranking orchestration.

Pipeline for one query:

    dense cosine  ─┐
                   ├─ reciprocal rank fusion -> top 20 candidates -> reranker -> top k
    BM25 keyword  ─┘

Why both rankers: embeddings capture meaning ("time off" ~ "annual leave"),
BM25 nails exact tokens ("ZZZ-42", error codes, names). Fusion merges the two
rankings without having to calibrate their scores, because only positions
matter. The reranker then reads query+passage jointly for the final order.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .store import StoredChunk, VectorStore, cosine_similarity


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def bm25_scores(
    query: str,
    texts: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Okapi BM25 over the chunk texts. Small corpus, plain Python."""

    query_terms = set(tokenize(query))

    if not query_terms or not texts:
        return [0.0] * len(texts)

    document_tokens = [tokenize(text) for text in texts]
    document_lengths = [len(tokens) for tokens in document_tokens]
    average_length = (sum(document_lengths) / len(document_lengths)) or 1.0
    total = len(texts)

    document_frequency = {
        term: sum(1 for tokens in document_tokens if term in tokens)
        for term in query_terms
    }

    scores: list[float] = []

    for tokens, length in zip(document_tokens, document_lengths):
        counts: dict[str, int] = {}

        for token in tokens:
            counts[token] = counts.get(token, 0) + 1

        score = 0.0

        for term in query_terms:
            frequency = counts.get(term, 0)

            if not frequency:
                continue

            df = document_frequency[term]
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += idf * (frequency * (k1 + 1)) / denominator

        scores.append(score)

    return scores


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k: int = 60,
) -> dict[int, float]:
    """RRF: score = sum(1 / (k + rank)). Position-based, scale-free."""

    scores: dict[int, float] = {}

    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank)

    return scores


@dataclass
class Candidate:
    chunk: StoredChunk
    dense_score: float
    keyword_score: float
    fusion_score: float
    rerank_score: float | None = None

    @property
    def stage(self) -> str:
        return "reranked" if self.rerank_score is not None else "hybrid"

    @property
    def score(self) -> float:
        if self.rerank_score is not None:
            return self.rerank_score

        return self.fusion_score


def retrieve(
    store: VectorStore,
    query: str,
    query_vector: list[float],
    limit: int = 20,
) -> list[Candidate]:
    """Dense + BM25 rankings fused with RRF."""

    chunks = store.chunks

    if not chunks:
        return []

    dense = [cosine_similarity(query_vector, chunk.embedding) for chunk in chunks]
    keyword = bm25_scores(query, [chunk.text for chunk in chunks])

    dense_ranking = sorted(
        range(len(chunks)), key=lambda index: dense[index], reverse=True
    )

    # Chunks with no matching term must not earn RRF credit from the keyword
    # ranking, otherwise every chunk gets a boost for being listed at all.
    keyword_ranking = [
        index
        for index in sorted(
            range(len(chunks)), key=lambda index: keyword[index], reverse=True
        )
        if keyword[index] > 0
    ]

    fusion = reciprocal_rank_fusion([dense_ranking, keyword_ranking])
    ordered = sorted(fusion.items(), key=lambda entry: entry[1], reverse=True)[:limit]

    return [
        Candidate(
            chunk=chunks[index],
            dense_score=dense[index],
            keyword_score=keyword[index],
            fusion_score=score,
        )
        for index, score in ordered
    ]


def rerank_candidates(
    query: str,
    candidates: list[Candidate],
    client,
    top_n: int | None = None,
) -> list[Candidate]:
    """Reorder candidates with a cross-encoder. Raises if the client fails."""

    if not candidates or client is None:
        return candidates

    results = client.rerank(
        query,
        [candidate.chunk.text for candidate in candidates],
        top_n=top_n,
    )

    for index, score in results:
        if 0 <= index < len(candidates):
            candidates[index].rerank_score = score

    ranked = [candidate for candidate in candidates if candidate.rerank_score is not None]
    ranked.sort(key=lambda candidate: candidate.rerank_score, reverse=True)

    # Keep anything the reranker did not score, at the end.
    ranked.extend(
        candidate for candidate in candidates if candidate.rerank_score is None
    )

    return ranked
