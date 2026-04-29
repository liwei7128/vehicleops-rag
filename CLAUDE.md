# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VehicleOps-RAG is a Chinese-language intelligent vehicle maintenance knowledge assistant. It uses a RAG pipeline (LangChain + FAISS + hybrid retrieval) and an AI Agent (LangGraph + ReAct) to answer questions about vehicle repair, fault diagnosis, and maintenance from indexed technical documents.

## Commands

```bash
# Install dependencies (uv required)
uv venv
uv pip install -r requirements.txt

# Run FastAPI dev server (with hot reload)
python -m app.main

# Ingest documents into vector store
python scripts/ingest.py --data-dir ./data/manuals

# Docker
docker-compose up --build
```

## Project Structure

```
app/
├── main.py              # FastAPI entry, CORS, health check
├── config.py            # Settings dataclass loaded from env vars
├── rag/                 # RAG pipeline
│   ├── document_loader.py   # PDF/TXT/MD loading + two-level chunking
│   ├── embedding.py         # FAISS vector store (OpenAI or BGE embeddings)
│   ├── retriever.py         # Hybrid ensemble: FAISS (0.6) + BM25 (0.4)
│   └── chain.py             # LCEL chain: retrieve → prompt → LLM → answer
├── agent/               # LangGraph ReAct agent
│   ├── tools.py             # KnowledgeBase, FaultCode, Diagnosis tools
│   ├── memory.py            # ConversationSummaryMemory
│   └── workflow.py          # create_react_agent + AgentExecutor
└── api/                 # FastAPI routes
    ├── schemas.py           # Pydantic request/response models
    ├── routes_rag.py        # POST /rag/query, POST /rag/ingest
    └── routes_agent.py      # POST /agent/chat, POST /agent/ingest
scripts/
└── ingest.py            # CLI script to load docs and build FAISS index
data/manuals/            # Place .pdf, .txt, .md files here for ingestion
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/rag/query` | RAG question answering |
| POST | `/rag/ingest` | Ingest documents from data dir |
| POST | `/agent/chat` | Agent conversation with tool use |
| POST | `/agent/ingest` | Ingest documents for agent |

## Key Configuration (via .env)

- `OPENAI_API_KEY` — OpenAI API key
- `OPENAI_MODEL_NAME` — Model to use (default: `gpt-4o-mini`)
- `EMBEDDING_PROVIDER` — `openai` (text-embedding-ada-002) or `local` (BAAI/bge-small-zh-v1.5)
- `VECTOR_STORE_PATH` — FAISS index path (default: `./data/vector_store`)
- `HOST` / `PORT` — Server bind (default: `0.0.0.0:8000`)

## Architecture Notes

- **Hybrid retrieval**: FAISS semantic search (weight 0.6) + BM25 keyword search (weight 0.4), returning top-k=4 chunks by default.
- **Document chunking**: Two-level strategy — split by H1-H3 headers, then recursively split at 512 chars with 64 overlap using Chinese-aware separators.
- **Agent tools**: KnowledgeBaseTool (hybrid retriever), FaultCodeTool (built-in DTC database), DiagnosisTool (generates diagnostic steps from symptoms). Agent max_iterations=5.
- **Lazy initialization**: Both RAG chain and Agent are initialized on first request, not at import time.
- **No test infrastructure** exists yet. `chromadb` is an unused dependency.
