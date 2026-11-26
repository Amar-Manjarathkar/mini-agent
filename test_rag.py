"""Milestone 8: chunking, embeddings plumbing, vector store and search_docs."""

import json
import tempfile
from pathlib import Path

from app.logging_config import setup_logging
from app.rag.chunker import Chunk, chunk_text
from app.rag.embeddings import configure_embeddings
from app.rag.indexer import build_index
from app.rag.reranker import (
    configure_reranker,
    disable_reranker,
    parse_rerank_response,
    to_probabilities,
)
from app.rag.retriever import bm25_scores, reciprocal_rank_fusion, retrieve
from app.rag.store import (
    VectorStore,
    configure_index,
    cosine_similarity,
)
from app.tools.registry import execute_tool, get_tool

from test_helpers import FakeEmbedder, FakeReranker, run_tests


setup_logging("CRITICAL")

# Tool tests must be deterministic: no reranker unless a fake is installed.
disable_reranker()


def _chunk(index: int, text: str, source: str = "handbook.md") -> Chunk:
    return Chunk(
        id=f"{source}#{index}",
        source=source,
        index=index,
        start=0,
        text=text,
    )


# ---------------------------------------------------------------------------
# 8.1 Chunking
# ---------------------------------------------------------------------------

def test_chunk_empty_text():
    assert chunk_text("   \n\n  ", "doc.md") == []


def test_chunk_short_text_is_one_chunk():
    chunks = chunk_text("A short note about leave.", "doc.md")

    assert len(chunks) == 1
    assert chunks[0].text == "A short note about leave."
    assert chunks[0].id == "doc.md#0"


def test_chunk_long_text_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, "doc.md", size=300, overlap=50)

    assert len(chunks) > 3
    assert all(len(chunk.text) <= 300 for chunk in chunks)

    for previous, current in zip(chunks, chunks[1:]):
        assert current.start < previous.start + len(previous.text), (
            "consecutive chunks must overlap"
        )


def test_chunk_ids_are_unique():
    text = "sentence. " * 300
    chunks = chunk_text(text, "doc.md", size=200, overlap=20)

    ids = [chunk.id for chunk in chunks]

    assert len(ids) == len(set(ids))
    assert ids[0] == "doc.md#0"


def test_chunk_rejects_bad_overlap():
    try:
        chunk_text("text", "doc.md", size=100, overlap=100)
    except ValueError:
        return

    raise AssertionError("expected ValueError for overlap >= size")


# ---------------------------------------------------------------------------
# 8.3 Vector store
# ---------------------------------------------------------------------------

def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == -1.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    try:
        cosine_similarity([1.0], [1.0, 2.0])
    except ValueError:
        return

    raise AssertionError("expected ValueError for mismatched dimensions")


def test_store_ranks_relevant_chunk_first():
    embedder = FakeEmbedder()
    store = VectorStore()

    leave = _chunk(0, "Employees get 25 days of annual leave.")
    expenses = _chunk(1, "Receipts are required above 50 EUR for expenses.")

    store.add_many(
        [leave, expenses],
        embedder.embed_documents([leave.text, expenses.text]),
    )

    results = store.search(embedder.embed_query("how many leave days"), k=1)

    assert results[0][1].id == "handbook.md#0"
    assert results[0][0] > 0.3


def test_store_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "index.json"
        embedder = FakeEmbedder()

        store = VectorStore(path)
        store.model = "fake-embedder"
        chunk = _chunk(0, "On-call rotation lasts one week.")
        store.add_many([chunk], embedder.embed_documents([chunk.text]))
        store.save()

        reloaded = VectorStore(path)

        assert len(reloaded) == 1
        assert reloaded.model == "fake-embedder"
        assert reloaded.chunks[0].text == chunk.text
        assert reloaded.chunks[0].embedding == store.chunks[0].embedding


# ---------------------------------------------------------------------------
# 8.4 search_docs tool
# ---------------------------------------------------------------------------

def test_search_docs_returns_sources():
    embedder = FakeEmbedder()
    store = VectorStore()

    leave = _chunk(0, "Employees get 25 days of annual leave.")
    expenses = _chunk(1, "Receipts are required above 50 EUR for expenses.")
    store.add_many(
        [leave, expenses],
        embedder.embed_documents([leave.text, expenses.text]),
    )

    configure_index(store)
    configure_embeddings(embedder)

    result = execute_tool("search_docs", '{"query": "annual leave", "k": 1}')

    assert "handbook.md" in result
    assert "25 days" in result
    assert result.startswith("[0.")


def test_search_docs_empty_index():
    configure_index(VectorStore())

    result = execute_tool("search_docs", '{"query": "anything"}')

    assert result.startswith("Tool execution error:")
    assert "index.py" in result


def test_search_docs_rejects_bad_k():
    configure_index(VectorStore())

    result = execute_tool("search_docs", '{"query": "x", "k": "many"}')

    assert result == "Error: 'k' must be a integer."


def test_search_docs_is_registered():
    assert get_tool("search_docs") is not None


# ---------------------------------------------------------------------------
# 8.5 Indexing end to end
# ---------------------------------------------------------------------------

def test_indexer_builds_and_persists():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        docs = root / "docs"
        docs.mkdir()

        (docs / "handbook.md").write_text(
            "# Leave\n\nEmployees get 25 days of annual leave.\n", encoding="utf-8"
        )
        (docs / "notes.txt").write_text(
            "Receipts are required above 50 EUR.\n", encoding="utf-8"
        )
        (docs / "ignored.bin").write_text("not a document", encoding="utf-8")

        index_path = root / "index.json"
        embedder = FakeEmbedder()
        store = VectorStore(index_path)

        stats = build_index(docs, store, embedder, chunk_size=200, overlap=20)

        assert stats["documents"] == 2
        assert stats["chunks"] == 2
        assert index_path.exists()
        assert not index_path.with_suffix(".tmp").exists()

        reloaded = VectorStore(index_path)
        results = reloaded.search(embedder.embed_query("leave days"), k=1)

        assert "25 days" in results[0][1].text
        assert results[0][1].source == "handbook.md"


def test_indexer_requires_docs_folder():
    try:
        build_index(Path("does-not-exist"), VectorStore(), FakeEmbedder())
    except ValueError as exc:
        assert "docs folder not found" in str(exc)
        return

    raise AssertionError("expected ValueError for a missing docs folder")


def test_search_docs_json_contract():
    embedder = FakeEmbedder()
    store = VectorStore()
    chunk = _chunk(0, "Remote work is allowed three days per week.")
    store.add_many([chunk], embedder.embed_documents([chunk.text]))

    configure_index(store)
    configure_embeddings(embedder)

    payload = json.dumps({"query": "remote work", "k": 1})
    result = execute_tool("search_docs", payload)

    assert "Remote work is allowed" in result


# ---------------------------------------------------------------------------
# Retrieval hardening: BM25, RRF, reranking
# ---------------------------------------------------------------------------

def test_bm25_prefers_exact_token():
    texts = [
        "general policy overview",
        "the secret code is ZZZ-42",
        "unrelated notes",
    ]

    scores = bm25_scores("ZZZ-42", texts)

    assert scores[1] == max(scores)
    assert scores[0] == 0.0


def test_rrf_rewards_agreement():
    scores = reciprocal_rank_fusion([[0, 1], [1, 2]])

    assert scores[1] > scores[0] > scores[2]


def test_hybrid_retrieval_rescues_exact_code():
    store = VectorStore()
    store.add_many(
        [
            _chunk(0, "general overview of the system"),
            _chunk(1, "the deployment code is ZZZ-42"),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    candidates = retrieve(store, "ZZZ-42", [1.0, 0.0], limit=2)

    assert candidates[0].chunk.index == 1, "BM25 must rescue the exact code"
    assert candidates[0].keyword_score > 0
    assert candidates[1].dense_score > candidates[0].dense_score, (
        "dense retrieval alone would have ranked the wrong chunk first"
    )


def test_rerank_response_parsing():
    payload = {
        "results": [
            {"index": 2, "relevance_score": 0.2},
            {"index": 0, "relevance_score": 0.9},
        ]
    }

    assert parse_rerank_response(payload) == [(0, 0.9), (2, 0.2)]


def test_reranker_logits_become_probabilities():
    # A server already returning probabilities must be left untouched.
    assert to_probabilities([0.9, 0.1]) == [0.9, 0.1]

    probabilities = to_probabilities([4.7, -11.0])

    assert probabilities[0] > 0.99
    assert probabilities[1] < 0.001
    assert probabilities[0] > probabilities[1]


def test_search_docs_reranker_reorders():
    embedder = FakeEmbedder()
    store = VectorStore()
    leave = _chunk(0, "Annual leave is 25 days.")
    expenses = _chunk(1, "Expenses need receipts.")
    store.add_many(
        [leave, expenses], embedder.embed_documents([leave.text, expenses.text])
    )

    configure_index(store)
    configure_embeddings(embedder)
    fake = FakeReranker(scores=[0.1, 0.9])
    configure_reranker(fake)

    try:
        result = execute_tool("search_docs", '{"query": "leave", "k": 1}')
    finally:
        disable_reranker()

    assert "Expenses need receipts" in result
    assert "rerank" in result
    assert fake.calls, "the reranker was never called"


def test_search_docs_falls_back_when_reranker_fails():
    embedder = FakeEmbedder()
    store = VectorStore()
    leave = _chunk(0, "Annual leave is 25 days.")
    store.add_many([leave], embedder.embed_documents([leave.text]))

    configure_index(store)
    configure_embeddings(embedder)
    configure_reranker(FakeReranker(error=RuntimeError("connection refused")))

    try:
        result = execute_tool("search_docs", '{"query": "annual leave", "k": 1}')
    finally:
        disable_reranker()

    assert "25 days" in result
    assert "rrf" in result, "should fall back to the fused order"


# ---------------------------------------------------------------------------
# Incremental indexing
# ---------------------------------------------------------------------------

def test_indexer_reuses_unchanged_documents():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        docs = root / "docs"
        docs.mkdir()

        (docs / "handbook.md").write_text(
            "Employees get 25 days of leave.", encoding="utf-8"
        )
        (docs / "notes.txt").write_text(
            "Receipts above 50 EUR.", encoding="utf-8"
        )

        store = VectorStore(root / "index.json")
        embedder = FakeEmbedder()

        first = build_index(docs, store, embedder, chunk_size=200, overlap=20)
        calls_after_first = embedder.calls

        second = build_index(docs, store, embedder, chunk_size=200, overlap=20)

        assert first["embedded"] == 2
        assert second["embedded"] == 0
        assert second["reused"] == 2
        assert second["chunks"] == first["chunks"]
        assert embedder.calls == calls_after_first, "unchanged files were re-embedded"


def test_indexer_reembeds_changed_and_drops_removed():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        docs = root / "docs"
        docs.mkdir()

        handbook = docs / "handbook.md"
        notes = docs / "notes.txt"
        handbook.write_text("Employees get 25 days of leave.", encoding="utf-8")
        notes.write_text("Receipts above 50 EUR.", encoding="utf-8")

        store = VectorStore(root / "index.json")
        embedder = FakeEmbedder()
        build_index(docs, store, embedder, chunk_size=200, overlap=20)

        handbook.write_text("Employees get 30 days of leave.", encoding="utf-8")
        notes.unlink()

        stats = build_index(docs, store, embedder, chunk_size=200, overlap=20)

        assert stats["embedded"] == 1
        assert stats["reused"] == 0
        assert stats["removed"] == 1
        assert [chunk.source for chunk in store.chunks] == ["handbook.md"]
        assert "30 days" in store.chunks[0].text


def test_indexer_full_rebuild_when_model_changes():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        docs = root / "docs"
        docs.mkdir()
        (docs / "handbook.md").write_text(
            "Employees get 25 days of leave.", encoding="utf-8"
        )

        store = VectorStore(root / "index.json")
        build_index(docs, store, FakeEmbedder(), chunk_size=200, overlap=20)

        other = FakeEmbedder()
        other.model = "different-model"

        stats = build_index(docs, store, other, chunk_size=200, overlap=20)

        assert stats["embedded"] == 1
        assert stats["reused"] == 0
        assert store.model == "different-model"


if __name__ == "__main__":
    run_tests(
        [
            test_chunk_empty_text,
            test_chunk_short_text_is_one_chunk,
            test_chunk_long_text_respects_size_and_overlap,
            test_chunk_ids_are_unique,
            test_chunk_rejects_bad_overlap,
            test_cosine_similarity,
            test_store_ranks_relevant_chunk_first,
            test_store_save_load_roundtrip,
            test_search_docs_returns_sources,
            test_search_docs_empty_index,
            test_search_docs_rejects_bad_k,
            test_search_docs_is_registered,
            test_indexer_builds_and_persists,
            test_indexer_requires_docs_folder,
            test_search_docs_json_contract,
            test_bm25_prefers_exact_token,
            test_rrf_rewards_agreement,
            test_hybrid_retrieval_rescues_exact_code,
            test_rerank_response_parsing,
            test_reranker_logits_become_probabilities,
            test_search_docs_reranker_reorders,
            test_search_docs_falls_back_when_reranker_fails,
            test_indexer_reuses_unchanged_documents,
            test_indexer_reembeds_changed_and_drops_removed,
            test_indexer_full_rebuild_when_model_changes,
        ]
    )
