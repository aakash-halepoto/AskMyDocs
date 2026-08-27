# AskMyDocs

A multi-document RAG (retrieval-augmented generation) chat app. Create a chat,
upload PDFs into it, and ask questions — answers are grounded in that chat's
documents with inline source citations.

## Concepts

- **Chat** — a conversation that owns its own uploaded documents and message
  history. Chats and messages persist in SQLite; each chat's document vectors
  live in an isolated Chroma collection. Deleting a chat removes all three.
- **Document** — a PDF uploaded into a chat. Can be removed individually.

## Stack

- **Backend** — FastAPI. Ingestion (PDF → text → chunks → embeddings → Chroma)
  and answering (retrieval → prompt → LLM).
- **Frontend** — Streamlit. Chat list, per-chat document panel, chat view. No
  RAG logic client-side.
- **LLM** — Groq (`openai/gpt-oss-20b` by default).
- **Embeddings** — local `sentence-transformers` (no API key, offline).
- **Persistence** — SQLite (`askmydocs.db`) + Chroma (`chroma_db/`).

## Retrieval

- If a question names indexed files ("summarize the *research plan*"), retrieval
  is restricted to those files.
- Otherwise a wide candidate set is pulled and chunks below a cosine relevance
  threshold are dropped.
- The prompt forbids mixing facts across documents and requires inline citation.

## Setup

```bash
uv sync
cp .env.example .env      # add your GROQ_API_KEY  (https://console.groq.com/keys)
```

First run downloads the embedding model (~90 MB).

## Run

```bash
uv run askmydocs                            # backend  → http://127.0.0.1:8000  (/docs)
uv run streamlit run src/askmydocs/app.py   # frontend → http://localhost:8501
```

## API

| Method   | Path                                 | Purpose |
|----------|--------------------------------------|---------|
| `GET`    | `/health`                            | liveness + chat count |
| `POST`   | `/chats`                             | create a chat |
| `GET`    | `/chats`                             | list chats |
| `GET`    | `/chats/{id}`                        | chat + documents + messages + stats |
| `PATCH`  | `/chats/{id}`                        | rename |
| `DELETE` | `/chats/{id}`                        | delete chat, its docs, its vectors |
| `POST`   | `/chats/{id}/upload`                 | index one or more PDFs (multipart `files`) |
| `DELETE` | `/chats/{id}/documents/{doc_id}`     | remove one document |
| `POST`   | `/chats/{id}/chat`                   | ask a question → `{answer, sources}` |

## Configuration

Environment variables (see [`.env.example`](.env.example)). Key ones:

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | — | **required** |
| `CHAT_MODEL` | `openai/gpt-oss-20b` | Groq model id |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | any sentence-transformers model |
| `CHROMA_DIR` | `./chroma_db` | vector store location |
| `ASKMYDOCS_DB` | `./askmydocs.db` | SQLite file |
| `RAG_MIN_SCORE` | `0.25` | cosine relevance floor |
| `BACKEND_URL` | `http://127.0.0.1:8000` | frontend → backend |

> Changing `EMBEDDING_MODEL` requires a re-index: `rm -rf chroma_db askmydocs.db`.

## Layout

```
src/askmydocs/
├── __init__.py     # main() — launches the uvicorn server
├── endpoints.py    # FastAPI routes
├── db.py           # SQLite: chats, documents, messages
├── rag.py          # ingestion + retrieval + answering (per-chat collections)
├── app.py          # Streamlit frontend
└── main.py         # standalone Groq smoke test
```

## Known limitations

- Document-name matching is word-based ("the plan" won't match `Research Plan.pdf`).
- `all-MiniLM-L6-v2` is a light retriever; `BAAI/bge-small-en-v1.5` does better.
- Re-uploading the same PDF into a chat duplicates its chunks.
- Chat history is sent to the LLM but not used to rewrite the retrieval query.
- Single user, no auth.
