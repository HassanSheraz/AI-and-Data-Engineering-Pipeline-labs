"""Sanity-check retrieval before running the full RAG chain.

Run:
    python scripts/test_retrieval.py
"""

from __future__ import annotations

from app.config import load_settings
from app.retriever import get_configured_retriever
from app.vectorstore import load_local_index

SAMPLE_QUESTIONS = [
    "What is the attendance requirement?",
    "Can students use AI tools for assignments?",
    "How are final grades calculated?",
]


def main() -> None:
    settings = load_settings(require_api_key=True)
    vectorstore = load_local_index(settings)
    retriever = get_configured_retriever(vectorstore, settings)

    for question in SAMPLE_QUESTIONS:
        print("=" * 100)
        print(f"QUESTION: {question}")
        docs = retriever.invoke(question)
        for i, doc in enumerate(docs, start=1):
            print("-" * 80)
            print(f"Result {i}")
            print(f"Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')} | Chunk: {doc.metadata.get('chunk_id')}")
            print(doc.page_content[:700].replace("\n", " "))


if __name__ == "__main__":
    main()
