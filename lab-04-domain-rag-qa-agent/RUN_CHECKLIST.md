# Fast Run Checklist

1. Create virtual environment.
2. Install dependencies.
3. Copy `.env.example` to `.env` and add your OpenAI API key.
4. Run `python scripts/clean_corpus.py`.
5. Run `python scripts/ingest.py`.
6. Run `python -m app.cli`.
