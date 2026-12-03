<h1 align="center">IB RAG</h1>

<p align="center">
  <b>A retrieval-augmented Q&A system for IB Physics, Chemistry and Biology that answers in the exact wording IB mark schemes award marks for, with every answer citing its source.</b>
</p>

<p align="center">
  <a href="https://github.com/ripasso/ib-rag/actions/workflows/ci.yml"><img src="https://github.com/ripasso/ib-rag/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/FastAPI-backend-009688" alt="FastAPI">
  <img src="https://img.shields.io/badge/ChromaDB-vector%20store-ff6f61" alt="ChromaDB">
  <img src="https://img.shields.io/badge/LLM-any%20OpenAI--compatible-412991" alt="Any OpenAI-compatible LLM">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
</p>

<p align="center">
  <img src="docs/images/chat-ui.png" alt="The IB RAG chat interface with subject and level selectors" width="850">
</p>

---

## The problem

You can revise IB science with any AI chatbot, but the answers come back polished in the wrong way. They use words the mark scheme doesn't accept, and they ignore what the command term ("state", "explain", "evaluate") is asking for. In IB exams, the wording is the marks.

## What it does

- **Retrieves before it writes.** Each question is matched against indexed subject guides, past-paper mark schemes and examiner reports, and the answer is generated only from those excerpts.
- **Reads the command term.** It detects the IB command term in the question. For the 11 defined in `config.yaml`, it applies that term's official requirement. For example, "explain" has to give reasons, while "state" has to give the answer with no elaboration.
- **Detects subject and level.** It works out Physics, Chemistry or Biology and SL or HL from the question, or lets you pick them.
- **Cites everything.** Answers carry inline `[Source: subject level, year Paper, Q#]` citations. If the sources don't cover a question, it says "I cannot answer this from the provided IB sources" instead of making something up.

## How it works

```mermaid
flowchart LR
    subgraph Ingest ["Ingest (python -m ingest)"]
        D["data/&lt;subject&gt;/<br/>mark_schemes · syllabus ·<br/>examiner_reports"] --> L["Chunk 800 / overlap 150<br/>+ year, paper, level metadata"]
        L --> E["Embed<br/>all-MiniLM-L6-v2"]
        E --> C[("ChromaDB<br/>one collection per<br/>subject × doc type")]
    end
    Q["Question"] --> A["Detect command term,<br/>subject, level"]
    A --> R["Top-k search across<br/>collections, dedupe"]
    C --> R
    R --> P["Examiner-style system prompt<br/>+ command-term rules"]
    P --> G["LLM (OpenAI-compatible)"]
    G --> O["Answer + sources"]
```

| Stage | Code |
|---|---|
| Load and chunk documents, extract year, paper, level and timezone from file names | [`ingest/loader.py`](ingest/loader.py) |
| Embed and index into per-subject ChromaDB collections | [`ingest/embedder.py`](ingest/embedder.py), [`ingest/indexer.py`](ingest/indexer.py) |
| Command-term, subject and level detection, then cross-collection search | [`retrieve/query.py`](retrieve/query.py) |
| Examiner-style prompt and LLM call | [`generate/prompt.py`](generate/prompt.py), [`generate/llm.py`](generate/llm.py) |
| `POST /api/ask`, `GET /api/health`, and the chat UI | [`app/`](app/) |

## Engineering decisions

- **One collection per subject and document type.** Retrieval can be scoped to a subject, and mark schemes, syllabus text and examiner reports are each searched separately.
- **Small local embedding model.** `all-MiniLM-L6-v2` runs on a laptop CPU, so indexing costs nothing and needs no API key.
- **The model is swappable.** The generator talks to any OpenAI-compatible endpoint, so it works with OpenAI or a fully local model through Ollama.
- **Command-term rules live in config, not code.** The IB's official definitions are in `config.yaml`, so they are easy to check against the guide.

## Run locally

```bash
git clone https://github.com/ripasso/ib-rag.git
cd ib-rag
pip install -r requirements.txt

# 1. Put your documents (.txt or .md) in data/<subject>/{mark_schemes,syllabus,examiner_reports}/
python -m ingest

# 2. Point it at an LLM: OpenAI...
export OPENAI_API_KEY=sk-...
# ...or a local model through Ollama
export OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama LLM_MODEL=llama3.2

# 3. Serve the API and chat UI
uvicorn app.main:app --port 8000      # open http://localhost:8000
```

```bash
curl -X POST localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "Explain how a catalyst increases the rate of a reaction", "subject": "chemistry", "level": "HL"}'
```

IB documents aren't included in the repo because they're IB copyright. Source them from your school or the IB.

## Limitations

- **Plain text only.** The loader reads `.txt` and `.md`, so PDFs have to be converted first.
- **Simple level detection.** SL or HL is read from file names, and documents with neither default to HL.

## Project structure

```
app/          FastAPI app, /api routes, static chat UI
ingest/       loading, chunking, embedding, indexing (python -m ingest)
retrieve/     question analysis and vector search
generate/     prompt construction and LLM client
config.yaml   models, chunking, retrieval and IB command-term rules
PRD.md        product requirements
```

## License

[MIT](LICENSE)
