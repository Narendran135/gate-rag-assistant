# GATE RAG Study Assistant

Ask questions about your own GATE notes and get answers that are grounded in them, with a
citation for every claim. Runs entirely on your machine — Ollama for the LLM and the
embeddings, ChromaDB for the vectors. No API keys, no cloud, no usage bill.

## Features

- **Fully local.** LLM and embeddings both served by Ollama on `localhost`.
- **Citation-backed.** Every answer ships a Sources block naming source file, page and chunk index.
- **Grounded prompting.** The model is told to answer only from the retrieved passages and to
  say `I don't know based on the provided documents` when they don't cover the question.
- **Idempotent ingestion.** Re-ingesting the same PDF replaces its chunks instead of duplicating them.
- **Hand-rolled RAG loop.** No LangChain, no LlamaIndex — the pipeline is ~250 lines you can read.

## Architecture

```
                 ingestion service                       query service
  PDFs ──▶ loaders ──▶ chunker ──▶ embeddings ──▶ ┌──────────┐ ◀── embeddings ◀── question
                                                  │ ChromaDB │
                                                  └──────────┘
                                                       │ top-k chunks
                                                       ▼
                                              grounded prompt ──▶ llm ──▶ answer + sources
```

The two services are strictly separate. Ingestion only writes; querying only reads. They share
nothing but `config.py` and the vector store.

### Why ChromaDB

- Embedded `PersistentClient` — a folder on disk, no server process to run or babysit.
- Stores documents, vectors and metadata together, so a retrieval hit already carries the
  source/page/chunk_index needed for a citation.
- Cosine similarity and metadata filtering out of the box, which is all this pipeline needs.

## Setup

Requires Python 3.10+ and a running [Ollama](https://ollama.com) instance.

```bash
# 1. models
ollama pull nomic-embed-text
ollama pull gemma3:4b

# 2. environment
python -m venv .venv
.venv\Scripts\activate        # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# 3. config
cp .env.example .env          # then edit if your model names differ
```

Drop your PDFs into `data/documents/`.

### Dependency notes

This project originally targeted `chromadb==0.5.23`, but that release depends on `chroma-hnswlib==0.7.6`, which
publishes no Windows wheel beyond CPython 3.11 — on Python 3.12+ it tries to compile from source
and fails without MSVC build tools. `requirements.txt` therefore uses `chromadb>=1.0,<2.0`, which
ships prebuilt wheels and keeps the identical `PersistentClient` API. Every other dependency is
pinned exactly as specified.

The default LLM is `gemma3:4b`: it is text-only and non-reasoning, so answers come back clean
rather than wrapped in `<think>` blocks. Point `LLM_MODEL` at any chat model you have pulled.

## Usage

```bash
# index everything in data/documents/
python cli.py ingest

# ask a question
python cli.py ask "What is the time complexity of merge sort?"
```

Output:

```
Answer
Merge sort runs in O(n log n) time in the worst case [1].

Sources
  [1] algorithms.pdf - page 4, chunk 12
      Merge sort divides the array in half, sorts each half recursively...
```

Optional flags: `ingest --documents-dir <path>`, `ask --top-k <n>`.

Streamlit UI:

```bash
streamlit run app.py
```

## Configuration

Every value lives in `.env` (see `.env.example`) and is read by `config.py`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_MODEL` | `gemma3:4b` | Ollama chat model used to write answers |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model used for embeddings (768-dim) |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `TOP_K` | `4` | Passages retrieved per question |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks |
| `DOCUMENTS_DIR` | `data/documents` | Where your PDFs live |
| `VECTORSTORE_DIR` | `vectorstore` | Chroma persistence folder |
| `COLLECTION_NAME` | `gate_documents` | Chroma collection name |

## Project Structure

```
config.py              settings, loaded from .env
cli.py                 ingest / ask subcommands
app.py                 Streamlit UI over the same services
src/
  loaders.py           PDF -> per-page text + {source, page}
  chunker.py           overlapping splitter -> chunks + chunk_index
  embeddings.py        Ollama embedding client
  vector_store.py      ChromaDB PersistentClient wrapper
  llm.py               Ollama chat client
  ingest.py            ingestion service: load -> chunk -> embed -> store
  query.py             query service: embed -> retrieve -> prompt -> answer
data/documents/        your PDFs (gitignored)
vectorstore/           Chroma data (gitignored)
```

## How it works

**Ingestion.** `loaders.load_pdf` extracts text page by page with pypdf, keeping the filename and
page number. `chunker.chunk_pages` splits each page into ~1000-character windows with 150
characters of overlap, cutting at whitespace, and stamps a running `chunk_index` per document.
`embeddings.embed_texts` batches those chunks through `nomic-embed-text`.
`vector_store.add` upserts them under the id `<source>::<chunk_index>` — and `ingest_pdf` first
deletes any existing ids for that filename, so re-ingesting a changed file leaves no stale chunks.

**Querying.** The question is embedded with the same model and used for a cosine nearest-neighbour
search over the collection. The top-k hits are rendered as numbered passages, each labelled with
its source, page and chunk index, and handed to the LLM under a system prompt that forbids outside
knowledge and requires `[n]` citations. The service returns the answer plus a `sources` list, so
the CLI and the UI both cite from the same structured data rather than parsing the answer text.

## Limitations

- **Text PDFs only.** No OCR — scanned notes extract as empty pages and are skipped.
- **No table or formula understanding.** Layout is flattened to plain text, so multi-column pages
  and LaTeX-heavy material lose structure.
- **Fixed-size chunking.** The splitter is character-based, not semantic; a definition split across
  a chunk boundary may retrieve poorly.
- **Retrieval is pure dense vector search.** No hybrid/BM25 stage and no reranking, so exact-keyword
  questions can miss.
- **Answer quality is capped by the local model.** A 4B model will paraphrase loosely; check the
  cited passage before trusting an answer in an exam context.
- **Single collection.** No per-subject namespaces yet.

## License

MIT
