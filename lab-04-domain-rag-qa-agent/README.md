# Domain-Specific Q&A RAG Agent Lab

A complete lab project for building a domain-specific Q&A assistant using Retrieval-Augmented Generation (RAG). The assistant answers questions from a private university policy corpus, returns citations, supports conversational follow-up questions, and includes a lightweight evaluation script.

## 1. Problem Statement

University students often ask repeated questions about attendance, grading, AI usage, academic standing, late work, accommodations, and student support. This project builds a private-knowledge-base assistant that retrieves relevant policy passages and answers only from the provided documents. An acceptable answer should be clear, grounded in the retrieved source text, and include source attribution.

## 2. Domain and Corpus

**Domain:** University Student Policy Q&A

The sample corpus is stored in `data/raw/` and cleaned into `data/clean/`.

Documents included:

- `academic_policy.txt`
- `attendance_policy.txt`
- `grading_policy.txt`
- `ai_usage_policy.txt`
- `student_support_faq.txt`

A source manifest is available at `data/manifest.csv`.

## 3. Project Architecture

```text
User question
    ↓
History-aware retriever rewrites follow-up questions
    ↓
FAISS retriever returns relevant document chunks
    ↓
Prompt combines retrieved context + question
    ↓
OpenAI chat model generates grounded answer
    ↓
Answer is displayed with source citations
```

## 4. Project Structure

```text
domain-rag-qa-agent-lab/
├── app/
│   ├── config.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── retriever.py
│   ├── prompts.py
│   ├── rag_chain.py
│   ├── citations.py
│   ├── memory.py
│   └── cli.py
├── scripts/
│   ├── clean_corpus.py
│   ├── ingest.py
│   ├── test_retrieval.py
│   └── run_eval.py
├── data/
│   ├── raw/
│   ├── clean/
│   └── manifest.csv
├── eval/
│   ├── eval_questions.json
│   └── eval_results.md
├── examples/
├── logs/
├── faiss_index/
├── requirements.txt
├── .env.example
├── .gitignore
├── Makefile
└── README.md
```

## 5. Setup Instructions

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Then edit `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY="your-real-api-key-here"
OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
OPENAI_CHAT_MODEL="gpt-4o-mini"
VECTORSTORE_PATH="faiss_index"
CHUNK_SIZE="1000"
CHUNK_OVERLAP="150"
RETRIEVER_K="4"
RETRIEVER_SEARCH_TYPE="similarity"
```

Never commit `.env` to GitHub.

## 7. Corpus Cleaning

Raw files are stored in `data/raw/`. Cleaned files are written to `data/clean/`.

Run:

```bash
python scripts/clean_corpus.py
```

The cleaner removes repeated blank lines, common page-number patterns, and extra whitespace.

## 8. Document Loading and Chunking Strategy

Documents are loaded from `data/clean/` using `app/loaders.py`. The loader supports `.txt`, `.md`, and `.pdf` files and attaches metadata such as source filename, path, file type, and page number.

Chunking uses `RecursiveCharacterTextSplitter` with:

- `chunk_size = 1000`
- `chunk_overlap = 150`

This is a balanced setting for policy documents because each chunk keeps enough context for direct answers while avoiding overly large prompt context.

## 9. Embeddings and Vector Store

The project uses:

- Embedding model: `text-embedding-3-small`
- Vector store: local FAISS index

Build the index:

```bash
python scripts/ingest.py
```

This loads cleaned documents, splits them into chunks, embeds the chunks, and saves a FAISS index to `faiss_index/`.

## 10. Retrieval Design

The default retriever uses similarity search with `k=4`.

Test retrieval without the full chat chain:

```bash
python scripts/test_retrieval.py
```

This helps verify whether the returned chunks are semantically related to the question before connecting the LLM.

## 11. RAG Prompt Design

The system prompt instructs the model to:

1. Use only retrieved context.
2. Say it does not know when the answer is not present.
3. Avoid inventing policies, dates, percentages, or requirements.
4. Keep the answer student-friendly.
5. Mention relevant source documents when helpful.

Prompt code is stored in `app/prompts.py`.

## 12. Citations and Source Attribution

The chain returns both the answer and retrieved documents. `app/citations.py` extracts source metadata and displays a `Sources` section beneath the answer.

Example:

```text
Sources:
- attendance_policy.txt, chunk 2
- student_support_faq.txt, chunk 1
```

## 13. Conversational Memory

The project uses LangChain's history-aware retriever. Follow-up questions are rewritten into standalone questions before retrieval.

Example:

```text
User: Can students use AI tools?
User: Do they need to disclose it?
```

The second question is rewritten with chat history so retrieval can find the AI usage disclosure rule.

## 14. Evaluation

The evaluation set is stored in:

```text
eval/eval_questions.json
```

It includes 15 questions with expected source documents, difficulty labels, and out-of-scope examples.

Run evaluation:

```bash
python scripts/run_eval.py
```

The output is saved to:

```text
eval/eval_results.md
```

The evaluation checks:

- Whether the expected source appears in retrieved chunks
- Latency
- Retrieved sources
- Generated answer
- Refusal behavior for out-of-scope questions

## 15. Example Transcripts

Three example transcripts are included in the `examples/` folder:

- `examples/transcript_1.md`
- `examples/transcript_2.md`
- `examples/transcript_3.md`

## 16. How to Run the Full App

First clean the corpus:

```bash
python scripts/clean_corpus.py
```

Then build the FAISS index:

```bash
python scripts/ingest.py
```

Then start the chat app:

```bash
python -m app.cli
```

Ask questions such as:

```text
What is the attendance requirement?
Can students use AI tools for assignments?
How are final grades calculated?
What should I do if I miss an exam?
```

Type `reset` to clear chat memory or `exit` to quit.

## 17. GitHub Commands

```bash
git init
git add .
git commit -m "Complete domain-specific RAG Q&A lab"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/domain-rag-qa-agent-lab.git
git push -u origin main
```

## 18. Limitations and Future Improvements

- The sample corpus is small and should be replaced with real domain documents for production use.
- The evaluation script checks source retrieval, but human review is still needed for answer faithfulness.
- FAISS is local and simple, but Pinecone or another managed vector database may be better for deployment.
- Citations are source-level and chunk-level; future work could add exact sentence-level citations.
- Prompt-injection hardening is basic and should be improved before production use.
