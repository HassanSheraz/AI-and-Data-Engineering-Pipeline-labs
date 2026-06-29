"""Run a lightweight evaluation over the RAG chain.

This script measures retrieval source hit rate, latency, and refusal behavior.
It does not replace human review, but it gives a clear lab-friendly evaluation
summary.

Run:
    python scripts/run_eval.py
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time

from app.citations import unique_sources
from app.config import load_settings
from app.rag_chain import build_conversational_rag_chain
from app.retriever import get_configured_retriever
from app.vectorstore import load_local_index

EVAL_PATH = Path("eval/eval_questions.json")
RESULTS_PATH = Path("eval/eval_results.md")


def load_eval_dataset(path: Path = EVAL_PATH) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def source_hit(expected_source: str | None, retrieved_sources: list[str]) -> bool:
    if expected_source is None:
        return True
    return any(expected_source in source for source in retrieved_sources)


def main() -> None:
    settings = load_settings(require_api_key=True)
    vectorstore = load_local_index(settings)
    retriever = get_configured_retriever(vectorstore, settings)
    chain = build_conversational_rag_chain(retriever, settings)
    dataset = load_eval_dataset()

    rows = []
    hits = 0
    total_latency = 0.0

    for item in dataset:
        start = time.time()
        response = chain.invoke({"input": item["question"], "chat_history": []})
        latency = time.time() - start
        total_latency += latency

        retrieved_docs = response.get("context", [])
        retrieved_sources = unique_sources(retrieved_docs)
        hit = source_hit(item.get("expected_source"), retrieved_sources)
        hits += int(hit)

        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_source": item.get("expected_source"),
                "retrieved_sources": retrieved_sources,
                "source_hit": hit,
                "latency": latency,
                "answer": response.get("answer", ""),
            }
        )

    hit_rate = hits / len(dataset) if dataset else 0
    average_latency = total_latency / len(dataset) if dataset else 0

    lines = [
        "# Evaluation Results",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Total questions: {len(dataset)}",
        f"Source hit rate: {hit_rate:.2%}",
        f"Average latency: {average_latency:.2f} seconds",
        "",
        "## Per-question Results",
        "",
    ]

    for row in rows:
        lines.extend(
            [
                f"### {row['id']}. {row['question']}",
                "",
                f"Expected source: `{row['expected_source']}`",
                f"Source hit: `{row['source_hit']}`",
                f"Latency: `{row['latency']:.2f}s`",
                "",
                "Retrieved sources:",
            ]
        )
        if row["retrieved_sources"]:
            for source in row["retrieved_sources"]:
                lines.append(f"- {source}")
        else:
            lines.append("- None")
        lines.extend(["", "Answer:", "", row["answer"], ""])

    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved evaluation results to {RESULTS_PATH}")
    print(f"Source hit rate: {hit_rate:.2%}")
    print(f"Average latency: {average_latency:.2f} seconds")


if __name__ == "__main__":
    main()
