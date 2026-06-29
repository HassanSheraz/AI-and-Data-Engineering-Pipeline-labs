"""Command-line interface for the RAG assistant.

Run with:
    python -m app.cli
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.citations import format_answer_with_citations
from app.config import load_settings
from app.memory import ChatSession
from app.rag_chain import build_conversational_rag_chain
from app.retriever import get_configured_retriever
from app.vectorstore import index_exists, load_local_index


def log_query(question: str, answer: str, log_path: Path = Path("logs/rag_queries.log")) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] QUESTION: {question}\n")
        f.write(f"[{timestamp}] ANSWER: {answer}\n")
        f.write("-" * 80 + "\n")


def main() -> None:
    settings = load_settings(require_api_key=True)

    if not index_exists(settings.vectorstore_path):
        print("FAISS index not found.")
        print("Run this first: python scripts/ingest.py")
        return

    vectorstore = load_local_index(settings)
    retriever = get_configured_retriever(vectorstore, settings)
    chain = build_conversational_rag_chain(retriever, settings)
    session = ChatSession(chain)

    print("University Policy RAG Assistant")
    print("Type your question. Type 'reset' to clear memory or 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if question.lower() == "reset":
            session.reset()
            print("Chat memory cleared.")
            continue

        try:
            response = session.ask(question)
            formatted = format_answer_with_citations(response)
            print("\nAssistant:")
            print(formatted)
            log_query(question, response.get("answer", ""))
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
