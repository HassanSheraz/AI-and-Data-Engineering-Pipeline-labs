"""Build and persist the FAISS index.

Run:
    python scripts/ingest.py
"""

from __future__ import annotations

import time

from app.chunking import chunk_documents, preview_chunks
from app.config import load_settings
from app.loaders import load_corpus
from app.vectorstore import build_local_index


def main() -> None:
    settings = load_settings(require_api_key=True)

    start = time.time()
    documents = load_corpus("data/clean")
    print(f"Loaded {len(documents)} documents/pages from data/clean.")

    chunks = chunk_documents(documents, settings)
    preview_chunks(chunks, limit=2)

    vectorstore = build_local_index(chunks, settings, save=True)
    elapsed = time.time() - start

    print(f"Saved FAISS index to: {settings.vectorstore_path}")
    print(f"Total vectors stored: {vectorstore.index.ntotal}")
    print(f"Ingestion time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
