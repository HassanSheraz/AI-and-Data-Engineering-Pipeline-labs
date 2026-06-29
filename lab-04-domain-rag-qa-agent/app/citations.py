"""Citation and source formatting helpers."""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, List

from langchain_core.documents import Document


def format_source(doc: Document) -> str:
    source = doc.metadata.get("source", "Unknown source")
    page = doc.metadata.get("page", "N/A")
    chunk_id = doc.metadata.get("chunk_id", "N/A")

    page_text = f", page {page}" if page not in (None, "N/A") else ""
    return f"{source}{page_text}, chunk {chunk_id}"


def unique_sources(documents: Iterable[Document]) -> List[str]:
    sources = OrderedDict()
    for doc in documents:
        label = format_source(doc)
        sources[label] = True
    return list(sources.keys())


def format_answer_with_citations(response: dict) -> str:
    answer = response.get("answer", "")
    retrieved_docs = response.get("context", [])
    sources = unique_sources(retrieved_docs)

    lines = [answer.strip(), "", "Sources:"]
    if not sources:
        lines.append("- No retrieved sources returned.")
    else:
        for source in sources:
            lines.append(f"- {source}")

    return "\n".join(lines)


def print_answer_with_citations(response: dict) -> None:
    print(format_answer_with_citations(response))
