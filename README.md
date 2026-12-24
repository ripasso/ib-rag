<h1 align="center">IB RAG</h1>

<p align="center">
  <b>A retrieval-augmented Q&A system for IB Physics, Chemistry and Biology that answers in mark-scheme style, cites its sources, and refuses when they do not cover the question.</b>
</p>

<p align="center">
  <a href="https://github.com/ripasso/ib-rag/actions/workflows/ci.yml"><img src="https://github.com/ripasso/ib-rag/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/FastAPI-backend-009688" alt="FastAPI">
  <img src="https://img.shields.io/badge/ChromaDB-vector%20store-ff6f61" alt="ChromaDB">
  <img src="https://img.shields.io/badge/LLM-any%20OpenAI--compatible-412991" alt="Any OpenAI-compatible LLM">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
</p>

<p align="center">
  <a href="docs/demo.mp4"><img src="docs/images/demo.gif" alt="Demo: a chemistry question gets an answer with numbered citations, a source is opened to check it, and a history question is refused" width="850"></a>
</p>
<p align="center"><sub>Recorded from the running app with a local Qwen2.5-7B model; waiting time shortened. Click for the sharper video.</sub></p>

---

## The problem

You can revise IB science with any AI chatbot, but the answers come back polished in the wrong way. They use words the mark scheme doesn't accept, and they ignore what the command term ("state", "explain", "evaluate") is asking for. In IB exams, the wording is the marks.

## What it does

- **Retrieves before it writes.** Each question is matched against your indexed notes, mark schemes and examiner reports, and the model is told to answer only from those excerpts.
- **Reads the command term.** It detects the IB command term in the question and applies that term's rule. For example, "explain" has to give reasons, while "state" has to give the answer with no elaboration. `config.yaml` holds rules for 11 terms.
- **Limits the search.** Pick a subject and level, or name them in the question. SL searches leave out HL-only documents.
- **Shows its sources.** Answers cite numbered sources you can open and read. Citations to sources that were never retrieved are removed.
- **Refuses when it should.** If nothing relevant is found, it says so without calling the model.

## How it works

```mermaid
flowchart LR
    subgraph Ingest ["Ingest (python -m ingest)"]
        D["data/&lt;subject&gt;/<br/>mark_schemes · syllabus ·<br/>examiner_reports"] --> L["Chunk 800 / overlap 150<br/>+ year, paper, level metadata"]
        L --> E["Embed<br/>all-MiniLM-L6-v2"]
        E --> C[("ChromaDB<br/>one collection per<br/>subject × doc type")]
    end
    Q["Question"] --> A["Detect command term,<br/>subject, level"]
    A --> R["Top-k search within subject<br/>and level, relevance threshold"]
    C --> R
    R -->|"nothing relevant"| X["Refuse"]
    R --> P["Examiner-style system prompt<br/>+ command-term rules"]
    P --> G["LLM (OpenAI-compatible)"]
    G --> O["Check citations,<br/>answer + sources"]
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
- **Command-term rules live in config, not code.** They are in `config.yaml`, so they are easy to check against the subject guide.
- **Refusal happens before generation.** A similarity threshold rejects unrelated questions, which is cheaper and more predictable than trusting the model to refuse. The trade-off is that a threshold set too high also rejects good questions, so it is measured below.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest                      # behaviour of search, citations, refusals and errors
python -m eval eval/smoke.jsonl       # does search find the right note, and refuse unrelated questions?
```

CI runs both on every push. The 16 smoke questions only catch regressions. They were written alongside the sample notes and used to choose the threshold, so their score is not a measure of real-world quality.

## Run locally

```bash
git clone https://github.com/ripasso/ib-rag.git
cd ib-rag
pip install -r requirements.txt

# 1. Index the 30 original sample notes...
python -m ingest sample_data
# ...or your own .txt/.md files in data/<subject>/{mark_schemes,syllabus,examiner_reports}/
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

Run `python -m ingest` again after updating the code or your documents.

Or with Docker, which includes the sample notes: `docker build -t ib-rag . && docker run -p 7860:7860 -e OPENAI_API_KEY=sk-... ib-rag`

IB documents aren't included because they're IB copyright. `data/` is git-ignored so yours stay private. This project is not affiliated with or endorsed by the IB.

## Limitations

- **Plain text only.** The loader reads `.txt` and `.md`, so PDFs have to be converted first.
- **Citations are checked, not proven.** The app guarantees that a cited source was retrieved, not that it supports the sentence. Small local models make more mistakes here.
- **Simple subject detection.** It uses keywords, so everyday phrasing often falls back to searching all three subjects.
- **Simple level detection.** SL or HL is read from file names. Documents with neither, or both, count for both levels.

## Project structure

```
app/          FastAPI app, /api routes, static chat UI
ingest/       loading, chunking, embedding, indexing (python -m ingest)
retrieve/     question analysis and vector search
generate/     prompt construction and LLM client
eval/         retrieval evaluation (python -m eval)
tests/        automated tests
sample_data/  original notes to try the app with
config.yaml   models, chunking, retrieval and IB command-term rules
PRD.md        product requirements
```

## License

[MIT](LICENSE)
