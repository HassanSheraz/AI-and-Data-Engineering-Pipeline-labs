"""Embedding model configuration."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from app.config import Settings, load_settings


def get_embedding_model(settings: Settings | None = None) -> OpenAIEmbeddings:
    """Return the OpenAI embedding client used for FAISS ingestion and search."""

    if settings is None:
        settings = load_settings(require_api_key=True)

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


def inspect_embedding(sample_text: str = "student attendance policy") -> None:
    """Embed a short sample and print vector information for the lab report."""

    settings = load_settings(require_api_key=True)
    model = get_embedding_model(settings)
    vector = model.embed_query(sample_text)
    print(f"Model: {settings.embedding_model}")
    print(f"Vector dimension: {len(vector)}")
    print(f"First five values: {vector[:5]}")
