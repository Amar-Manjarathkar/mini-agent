"""Build the document index.

    python index.py
    python index.py --docs workspace/docs --chunk-size 600 --overlap 80
"""

import argparse
import sys
from pathlib import Path

from app.logging_config import setup_logging
from app.rag.embeddings import EMBEDDING_BASE_URL, embedding_client
from app.rag.indexer import build_index
from app.rag.store import INDEX_PATH, VectorStore


DEFAULT_DOCS = Path(__file__).resolve().parent / "workspace" / "docs"


def main() -> int:
    parser = argparse.ArgumentParser(description="Index documents for search_docs")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    setup_logging()

    print(f"Embedding server: {EMBEDDING_BASE_URL}")
    print(f"Docs:  {args.docs}")
    print(f"Index: {args.index}")

    store = VectorStore(args.index)
    embedder = embedding_client()

    try:
        stats = build_index(
            docs_dir=args.docs,
            store=store,
            embedder=embedder,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
        )
    except Exception as exc:  # noqa: BLE001 - CLI report
        print(f"\nIndexing failed: {exc}")
        print("Is the embedding server running on port 8081?")
        return 1

    print(
        f"\nIndexed {stats['chunks']} chunks from "
        f"{stats['documents']} document(s)."
    )
    print(
        f"Embedded {stats['embedded']} file(s), reused {stats['reused']}, "
        f"removed {stats['removed']}."
    )
    print(f"Dimension: {len(store.chunks[0].embedding) if store.chunks else 0}")
    print(f"Saved to {args.index}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
