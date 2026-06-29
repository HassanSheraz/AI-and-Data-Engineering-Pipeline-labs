"""Document chunking utilities."""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, load_settings


def chunk_documents(
    documents: List[Document],
    settings: Settings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """Split documents into overlapping chunks while preserving metadata."""

    if settings is None:
        settings = load_settings(require_api_key=False)

    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["chunk_size"] = size
        chunk.metadata["chunk_overlap"] = overlap

    return chunks


def preview_chunks(chunks: List[Document], limit: int = 3) -> None:
    """Print a small chunk preview for validation."""

    print(f"Created {len(chunks)} chunks.")
    for i, chunk in enumerate(chunks[:limit], start=1):
        print("=" * 80)
        print(f"Chunk {i}")
        print(f"Metadata: {chunk.metadata}")
        print(chunk.page_content[:800])
