"""FAISS vector store helpers."""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from app.config import Settings, load_settings
from app.embeddings import get_embedding_model


def build_local_index(
    chunks: List[Document],
    settings: Settings | None = None,
    save: bool = True,
) -> FAISS:
    """Create a FAISS index from chunks and optionally persist it to disk."""

    if not chunks:
        raise ValueError("Cannot build FAISS index from an empty chunk list.")

    if settings is None:
        settings = load_settings(require_api_key=True)

    embeddings = get_embedding_model(settings)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    if save:
        settings.vectorstore_path.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(settings.vectorstore_path))

    return vectorstore


def index_exists(index_path: str | Path = "faiss_index") -> bool:
    path = Path(index_path)
    return (path / "index.faiss").exists() and (path / "index.pkl").exists()


def load_local_index(settings: Settings | None = None) -> FAISS:
    """Load a previously saved FAISS index."""

    if settings is None:
        settings = load_settings(require_api_key=True)

    if not index_exists(settings.vectorstore_path):
        raise FileNotFoundError(
            f"FAISS index not found at {settings.vectorstore_path}. Run: python scripts/ingest.py"
        )

    embeddings = get_embedding_model(settings)
    return FAISS.load_local(
        str(settings.vectorstore_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
