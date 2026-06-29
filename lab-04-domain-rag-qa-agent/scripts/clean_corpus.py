"""Clean raw corpus files and save them into data/clean.

Run:
    python scripts/clean_corpus.py
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_COPY_EXTENSIONS = {".pdf"}


def clean_document_text(text: str) -> str:
    """Apply simple, consistent cleaning rules."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip() + "\n"


def clean_raw_corpus(raw_dir: Path = RAW_DIR, clean_dir: Path = CLEAN_DIR) -> None:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw corpus directory not found: {raw_dir}")

    clean_dir.mkdir(parents=True, exist_ok=True)
    cleaned_count = 0

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue

        target = clean_dir / path.name
        if path.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS:
            raw_text = path.read_text(encoding="utf-8")
            target.write_text(clean_document_text(raw_text), encoding="utf-8")
            cleaned_count += 1
            print(f"Cleaned: {path} -> {target}")
        elif path.suffix.lower() in SUPPORTED_COPY_EXTENSIONS:
            shutil.copy2(path, target)
            cleaned_count += 1
            print(f"Copied PDF: {path} -> {target}")

    if cleaned_count == 0:
        raise ValueError("No supported files found in data/raw.")

    print(f"Done. Prepared {cleaned_count} files in {clean_dir}.")


if __name__ == "__main__":
    clean_raw_corpus()
