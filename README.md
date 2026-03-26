# FOSSology Assistant PoC

Proof-of-concept for a RAG-based AI assistant for [FOSSology](https://github.com/fossology/fossology), proposed as part of [GSoC 2026 Idea #9](https://github.com/fossology/fossology/discussions/3267).

## What This Demonstrates

1. **Wiki Ingestion** — Fetches FOSSology GitHub wiki pages via the GitHub API, chunks by section headers, stores in ChromaDB with source metadata (page name, section, URL).

2. **Code-Aware Comment Extraction via Nirjas** — Uses [Nirjas](https://github.com/fossology/Nirjas) (created by @Kaushl2208) to extract comments from FOSSology's PHP, C, and Python source files. Each comment block is indexed separately with file path and line range metadata.

3. **Local Embedding** — Embeds all chunks using `sentence-transformers/all-MiniLM-L6-v2` (384-dim, runs locally, no API keys needed) and stores them in a persistent ChromaDB vector store.

4. **RAG Query Pipeline** — Retrieves relevant chunks via cosine similarity, reranks, and generates answers using a local LLM via [Ollama](https://ollama.ai). Every answer includes source citations pointing to the exact wiki page or source file.

## Architecture

```
FOSSology Wiki (GitHub API)  ──┐
                                ├──▶  Chunking  ──▶  Embedding  ──▶  ChromaDB
FOSSology Source (Nirjas)    ──┘      (section/     (MiniLM-L6)     (persistent)
                                       comment)
                                                                        │
User Question  ──▶  Embed  ──▶  Vector Search  ──▶  Rerank  ──▶  Ollama LLM
                                                                        │
                                                                   Answer + Sources
```

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running
- Git (for cloning FOSSology source)

### Install

```bash
cd fossology-assistant-poc
pip install -r requirements.txt
```

### Pull an Ollama model

```bash
ollama pull llama3.2
```

### Optional: Set a GitHub token for higher API rate limits

```bash
export GITHUB_TOKEN=ghp_your_token_here
```

## Usage

### 1. Ingest knowledge sources

```bash
# Ingest wiki + code comments (will shallow-clone FOSSology repo)
python -m src ingest

# Wiki only (faster, no clone needed)
python -m src ingest --skip-code

# Use an existing local FOSSology clone
python -m src ingest --repo /path/to/fossology
```

### 2. Ask a question (RAG pipeline)

```bash
python -m src ask "How does the nomos scanner work?"
python -m src ask "What are the steps to install FOSSology from source?"
python -m src ask "Where is the copyright agent source code?"

# Filter by source type
python -m src ask "What license obligations exist for GPL-2.0?" --source wiki
python -m src ask "How does monk compare licenses?" --source code_comment
```

### 3. Raw vector search (no LLM)

```bash
python -m src search "clearing workflow" --top-k 5
python -m src search "nomos regex" --source code_comment
```

### 4. Check stats

```bash
python -m src stats
```

## Example Output

```
$ python -m src ask "How does the nomos scanner work?"

Question: How does the nomos scanner work?

╭─ Answer (model: llama3.2) ───────────────────────────────────────────╮
│ Nomos is a license scanner that uses regular expression matching     │
│ to identify license text in source files [Source 1]. It processes    │
│ files by reading their content and comparing against a database of   │
│ license patterns stored in STRINGS.in [Source 3]. The scanner runs   │
│ as an agent within FOSSology's scheduler framework [Source 2].       │
╰──────────────────────────────────────────────────────────────────────╯

┏━━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ #  ┃ Type           ┃ Location                        ┃ Relevance ┃
┡━━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ 1  │ wiki           │ https://github.com/.../Nomos    │ 94.21%    │
│ 2  │ code_comment   │ src/nomos/agent/nomos.c#L1-L25  │ 87.53%    │
│ 3  │ code_comment   │ src/nomos/agent/parse.c#L40-L60 │ 85.12%    │
└────┴────────────────┴─────────────────────────────────┴───────────┘
```

## Project Structure

```
fossology-assistant-poc/
├── src/
│   ├── __init__.py
│   ├── __main__.py        # Entry point for python -m src
│   ├── cli.py             # Typer CLI (ingest, ask, search, stats)
│   ├── config.py          # Configuration constants
│   ├── ingest_wiki.py     # GitHub wiki fetching and section chunking
│   ├── ingest_code.py     # Nirjas-based code comment extraction
│   ├── vectorstore.py     # ChromaDB + sentence-transformers embedding
│   └── rag.py             # RAG pipeline: retrieve → rerank → generate
├── tests/
│   └── __init__.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Comment extraction | [Nirjas](https://github.com/fossology/Nirjas) | FOSSology ecosystem tool; extracts comments from 26+ languages with line metadata |
| Embedding | sentence-transformers/all-MiniLM-L6-v2 | Fast, 384-dim, runs locally, no API keys |
| Vector store | ChromaDB | Python-native, persistent, no external service needed |
| LLM | Ollama (llama3.2) | Local-first, aligns with open-source philosophy |
| CLI | Typer + Rich | Clean terminal output with progress and formatting |

## Configuration

Environment variables (all optional):

| Variable | Default | Description |
|----------|---------|-------------|
| `GITHUB_TOKEN` | (none) | GitHub API token for higher rate limits |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model to use for generation |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |

## Scope

This PoC validates the core technical approach. The full GSoC implementation will add:

- Ingestion of GitHub issues, OpenAPI spec, license catalog, mailing list archives
- Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) for better retrieval precision
- Agentic tool layer with intent classification
- FastAPI REST API for integration with FOSSology's PHP backend
- Duplicate issue detection
- Docker-based deployment

## Related

- [FOSSology](https://github.com/fossology/fossology) — Open-source license compliance toolkit
- [Nirjas](https://github.com/fossology/Nirjas) — Comment/source code extraction library
- [GSoC 2026 Idea #9](https://github.com/fossology/fossology/discussions/3267) — Autonomous Tool Intelligence Assistant
