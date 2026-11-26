import logging

from app.rag.embeddings import embedding_client
from app.rag.reranker import reranker
from app.rag.retriever import rerank_candidates, retrieve
from app.rag.store import doc_store


logger = logging.getLogger("mini_agent.tools.docs")

MAX_K = 10
CANDIDATE_LIMIT = 20


def _label(candidate) -> str:
    """Score label that states which ranker produced the order.

    RRF scores are positional (about 1/61 for the best hit), so printing them
    alone looks like a poor match. The dense cosine is shown alongside so the
    two signals stay comparable and the trace stays honest.
    """

    if candidate.rerank_score is not None:
        return f"{candidate.rerank_score:.3f} rerank"

    return f"{candidate.fusion_score:.3f} rrf / {candidate.dense_score:.3f} dense"


def search_docs(query: str, k: int = 3) -> str:
    """Search indexed documents: dense + BM25, then rerank."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("k must be an integer")

    k = max(1, min(k, MAX_K))
    cleaned = query.strip()

    store = doc_store()

    if not len(store):
        raise ValueError(
            "document index is empty; run 'python index.py' first"
        )

    query_vector = embedding_client().embed_query(cleaned)
    candidates = retrieve(store, cleaned, query_vector, limit=CANDIDATE_LIMIT)

    # The reranker is an optional upgrade: if it is down, hybrid order is
    # still a good answer. Never fail the tool because of it.
    try:
        candidates = rerank_candidates(cleaned, candidates, reranker(), top_n=k)
    except Exception as exc:  # noqa: BLE001 - degraded mode is intentional
        logger.warning("reranker unavailable, using hybrid order: %s", exc)

    top = candidates[:k]

    if not top:
        return "No documents matched."

    blocks = [
        f"[{_label(candidate)}] {candidate.chunk.source} "
        f"(chunk {candidate.chunk.index})\n"
        f"{candidate.chunk.text}"
        for candidate in top
    ]

    return "\n\n".join(blocks)
