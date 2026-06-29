"""Application configuration for the RAG lab.

The lab guide asks for a small loader that reads configuration at startup
and fails loudly when important settings are missing. This module keeps all
configuration in one place and avoids hard-coding secrets in source files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    embedding_model: str
    chat_model: str
    vectorstore_path: Path
    chunk_size: int
    chunk_overlap: int
    retriever_k: int
    retriever_search_type: str


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer. Received: {raw!r}") from exc


def load_settings(require_api_key: bool = True) -> Settings:
    """Load settings from .env/environment variables.

    Args:
        require_api_key: When True, raise an error if OPENAI_API_KEY is missing.
            Scripts that do not call OpenAI, such as the corpus cleaner, can set
            this to False.
    """

    load_dotenv()

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if require_api_key and not openai_api_key:
        raise ValueError(
            "Missing OPENAI_API_KEY. Copy .env.example to .env and add your key."
        )

    settings = Settings(
        openai_api_key=openai_api_key,
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        vectorstore_path=Path(os.getenv("VECTORSTORE_PATH", "faiss_index")),
        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 150),
        retriever_k=_get_int("RETRIEVER_K", 4),
        retriever_search_type=os.getenv("RETRIEVER_SEARCH_TYPE", "similarity"),
    )

    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    return settings
