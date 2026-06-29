"""Document loading utilities.

This module walks a corpus directory and returns LangChain Document objects
with source metadata attached. It supports .txt, .md, and .pdf files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def _load_text_file(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8")
    return [
        Document(
            page_content=text,
            metadata={
                "source": path.name,
                "path": str(path),
                "file_type": path.suffix.lower().lstrip("."),
                "page": "N/A",
            },
        )
    ]


def _load_pdf_file(path: Path) -> List[Document]:
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = path.name
        doc.metadata["path"] = str(path)
        doc.metadata["file_type"] = "pdf"
    return docs


def iter_corpus_files(directory_path: str | Path) -> Iterable[Path]:
    directory = Path(directory_path)
    if not directory.exists():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")

    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def load_corpus(directory_path: str | Path = "data/clean") -> List[Document]:
    """Load all supported files from a corpus directory."""

    documents: List[Document] = []
    for path in iter_corpus_files(directory_path):
        if path.suffix.lower() == ".pdf":
            documents.extend(_load_pdf_file(path))
        else:
            documents.extend(_load_text_file(path))

    if not documents:
        raise ValueError(
            f"No documents found in {directory_path}. Add .txt, .md, or .pdf files first."
        )

    return documents
