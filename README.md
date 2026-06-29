# IB RAG

Retrieval-augmented generation system for IB Sciences. Answers questions using IB mark scheme terminology for Physics, Chemistry, and Biology.

## Setup

```bash
cd ib-rag
pip install -r requirements.txt
```

## Ingest Data

Place mark schemes, syllabi, and examiner reports in `data/<subject>/` as PDFs or text files, then run:

```bash
python -m ingest.indexer
```

This chunks, embeds, and indexes all documents into ChromaDB (stored in `data/chroma_db/`).

## Run

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 for the chat UI or POST to `/api/ask`:

```json
{
  "question": "Explain how a catalyst increases the rate of a reaction",
  "subject": "chemistry",
  "level": "HL"
}
```

Set `OPENAI_API_KEY` (or equivalent) in your environment for LLM access.

## Architecture

| Layer | Module | Purpose |
|-------|--------|---------|
| Ingest | `ingest/` | PDF/text chunking, embedding, ChromaDB indexing |
| Retrieve | `retrieve/` | Subject-aware search, command-term and level detection |
| Generate | `generate/` | IB mark-scheme prompt templates, OpenAI-compatible LLM client |
| App | `app/` | FastAPI server, `/api/ask` endpoint, chat UI |

## Data Sources

Place in `data/<subject>/`:

- Subject guides (syllabus PDFs)
- Past paper mark schemes
- Examiner reports
- Command term glossary

These are **not** included in the repo. You must source them from IB or publicly available resources.
