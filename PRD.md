# IB RAG — PRD

## Vision

A retrieval-augmented generation system that helps IB students get answers phrased exactly how IB examiners expect. Feed it IB mark schemes, syllabi, and past paper answers — it retrieves the relevant content and generates responses in precise IB terminology.

Covers all three Group 4 sciences: Physics, Chemistry, Biology.

## Problem

IB students lose marks not because they don't know the answer, but because they don't phrase it the IB way. Mark schemes use specific command terms ("describe", "explain", "evaluate") with rigid expectations. Generic AI gives technically correct but IB-wrong answers. This system bridges that gap.

## How It Works

1. **Ingest** — Mark schemes, examiner reports, subject guides, and model answers are chunked, embedded, and stored in a vector database (ChromaDB).
2. **Retrieve** — When a student asks a question, the system finds the most relevant mark scheme snippets across the requested subject.
3. **Generate** — An LLM synthesizes an answer using only the retrieved IB sources, with strict instructions to match mark scheme phrasing and command-term expectations.
4. **Cite** — Every answer includes inline references to the source mark scheme (paper, year, question number).

## MVP Scope

### Subjects (Phase 1)
- Physics (SL/HL)
- Chemistry (SL/HL)
- Biology (SL/HL)

### Features

| Feature | Description |
|---------|-------------|
| Subject-aware retrieval | Filter by subject before searching. Queries across all three by default unless specified. |
| Command-term handling | Detects command terms in the question (describe, explain, evaluate, etc.) and adjusts answer style accordingly. |
| Mark scheme citations | Every claim in the answer references a specific mark scheme source. |
| SL/HL differentiation | Answers adapt to the level — HL answers include the additional depth expected. |
| Syllabus alignment | Cross-references against the official IB syllabus to flag if a question is outside scope. |
| Simple chat interface | Web UI: pick subject, ask question, get answer with citations. |

### Explicitly Out of Scope (MVP)

- Uploading custom mark schemes / user-provided PDFs
- IB Math, ESS, or other Group 4 subjects (Physics/Chem/Bio only)
- Internal Assessment (IA) grading or feedback
- Multiple LLM backends (start with one: OpenAI-compatible API)
- Mobile app
- Authentication / user accounts
- Multi-language support (English only)

## Technical Architecture

```
ib-rag/
├── ingest/
│   ├── loader.py           # PDF/text chunking, metadata extraction
│   ├── embedder.py         # Embedding model wrapper
│   └── indexer.py          # ChromaDB ingestion pipeline
├── retrieve/
│   ├── query.py            # Query construction + subject filtering
│   └── reranker.py         # Result re-ranking (optional, post-MVP)
├── generate/
│   ├── prompt.py           # Prompt templates with IB-specific instructions
│   └── llm.py              # LLM client (OpenAI-compatible)
├── app/
│   ├── main.py             # FastAPI server
│   ├── routes.py           # API endpoints
│   └── static/             # Minimal chat frontend (HTML + vanilla JS)
├── data/
│   ├── physics/            # Physics mark schemes, syllabus
│   ├── chemistry/          # Chemistry mark schemes, syllabus
│   └── biology/            # Biology mark schemes, syllabus
├── config.yaml             # Model, DB, and subject config
├── requirements.txt
├── README.md
└── PRD.md
```

### Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Vector DB | ChromaDB | Lightweight, embedded, Python-native |
| Embeddings | all-MiniLM-L6-v2 | Fast, local, good enough for mark scheme retrieval |
| LLM | OpenAI-compatible API (configurable) | Swap models easily |
| Backend | FastAPI | Simple, fast, Python |
| Frontend | Single HTML file with vanilla JS | Minimal — just a chat input |
| Ingestion | LangChain text splitters | Semantic chunking for mark schemes |

## Prompt Strategy

The generation prompt enforces:

1. **Command term awareness** — If the question uses "describe", the answer states facts without explanation. If "evaluate", it includes strengths and weaknesses with a conclusion.
2. **Mark scheme vocabulary** — Uses phrases from actual mark schemes ("award [1] for stating that…", "accept…", "do not accept…").
3. **SL/HL distinction** — HL answers add the extra depth required by the syllabus.
4. **Citation format** — `[Physics HL, May 2023 TZ1, Q4]` appended to each claim.
5. **Out-of-scope detection** — If no relevant mark scheme content is found, the system says so instead of hallucinating.

## Data Sources

Initial data to ingest (publicly available IB resources):

- Subject guides (syllabus) for Physics, Chemistry, Biology
- Past paper mark schemes (last 5 years)
- Examiner reports with common mistakes and expected answers
- Command term glossary

## Success Metrics

- 80%+ of generated answers match IB mark scheme phrasing (manual spot-check)
- Retrieval precision: top-5 chunks contain relevant mark scheme content for 90% of test questions
- Response time under 3 seconds end-to-end
- Citations are accurate and traceable to source documents
