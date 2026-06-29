"""Retriever configuration."""

from __future__ import annotations

from typing import Any

from langchain_community.vectorstores import FAISS

from app.config import Settings, load_settings
from app.vectorstore import load_local_index


def get_configured_retriever(
    vectorstore: FAISS,
    settings: Settings | None = None,
    search_type: str | None = None,
    k: int | None = None,
) -> Any:
    """Expose FAISS through LangChain's retriever interface."""

    if settings is None:
        settings = load_settings(require_api_key=False)

    chosen_search_type = search_type or settings.retriever_search_type
    chosen_k = k or settings.retriever_k

    if chosen_search_type == "similarity_score_threshold":
        return vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.70, "k": chosen_k},
        )

    if chosen_search_type == "mmr":
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": chosen_k, "fetch_k": max(20, chosen_k * 4)},
        )

    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": chosen_k},
    )


def load_retriever(settings: Settings | None = None) -> Any:
    """Load the saved FAISS index and return a configured retriever."""

    if settings is None:
        settings = load_settings(require_api_key=True)
    vectorstore = load_local_index(settings)
    return get_configured_retriever(vectorstore, settings)
