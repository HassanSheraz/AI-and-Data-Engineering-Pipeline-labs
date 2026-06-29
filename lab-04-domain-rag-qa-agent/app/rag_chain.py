"""RAG chain assembly."""

from __future__ import annotations

from typing import Any

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_openai import ChatOpenAI

from app.config import Settings, load_settings
from app.prompts import get_contextualize_question_prompt, get_qa_prompt


def get_llm(settings: Settings | None = None) -> ChatOpenAI:
    if settings is None:
        settings = load_settings(require_api_key=True)

    return ChatOpenAI(
        model=settings.chat_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )


def build_conversational_rag_chain(retriever: Any, settings: Settings | None = None) -> Any:
    """Build a history-aware RAG chain with query rewriting."""

    if settings is None:
        settings = load_settings(require_api_key=True)

    llm = get_llm(settings)

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        get_contextualize_question_prompt(),
    )

    document_chain = create_stuff_documents_chain(llm, get_qa_prompt())
    return create_retrieval_chain(history_aware_retriever, document_chain)


def ask_question(chain: Any, question: str, chat_history: list | None = None) -> dict:
    """Invoke the RAG chain using the expected input schema."""

    if chat_history is None:
        chat_history = []
    return chain.invoke({"input": question, "chat_history": chat_history})
