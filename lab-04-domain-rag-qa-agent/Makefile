.PHONY: setup clean ingest retrieve chat eval

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

clean:
	python scripts/clean_corpus.py

ingest:
	python scripts/ingest.py

retrieve:
	python scripts/test_retrieval.py

chat:
	python -m app.cli

eval:
	python scripts/run_eval.py
