# AskMyDocs

Chat with your PDFs. AskMyDocs is a local, multi-document RAG (retrieval-augmented
generation) app: you create a **chat**, upload PDFs into it, and ask questions in
plain language. Answers are generated only from that chat's documents and come
with inline citations pointing back to the source file and page.

Everything runs on your machine. The only external call is to Groq for the chat
model — embeddings, the vector store, and all history are local.

---

## Highlights

- **Chats own their documents.** Each conversation has its own PDFs, its own
  vector index, and its own history. Work stays separated by topic.
- **Grounded answers.** The model is instructed to answer only from retrieved
  context, never mix facts between documents, and cite every claim.
- **Targeted retrieval.** Naming a file in your question ("summarise the
  *research plan*") scopes retrieval to that file; otherwise low-relevance
  chunks are filtered out by a similarity threshold.
- **Persistent.** Chats, messages, and documents survive restarts. Deleting a
  chat cleans up its database rows *and* its vector collection.
- **No embedding API key.** Embeddings run locally via `sentence-transformers`.

---

## How it works

```
          upload                              ask
            │                                  │
      ┌─────▼──────┐                     ┌──────▼───────┐
PDF ─▶│  pypdf     │  text               │  retrieve    │  top chunks
      │  split     │  chunks             │  (scoped +   │──────────────┐
      │  embed     │──▶ Chroma  ◀────────│   threshold) │              │
      └────────────┘   (per chat)        └──────────────┘              ▼
                                                              ┌─────────────────┐
                        history ───────────────────────────▶  │  Groq chat LLM  │
                        (from SQLite)                          └────────┬────────┘
                                                                       ▼
                                                          answer + sources (file, page)
```

- **Ingestion** — extract text per page (`pypdf`), split into overlapping chunks,
  embed locally, store in this chat's Chroma collection with `{source, page}`.
- **Answering** — retrieve relevant chunks (scoped to named files, or wide +
  relevance-filtered), build a context prompt, prepend the chat history, call
  Groq, return `{answer, sources}`. The turn is saved to SQLite.

---

## Requirements

- Python **≥ 3.14**
- [uv](https://docs.astral.sh/uv/)
- A **Groq API key** — free at <https://console.groq.com/keys>

## Setup

```bash
uv sync
cp .env.example .env        # then set GROQ_API_KEY
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`, ~90 MB) and
caches it under `~/.cache/huggingface`.

## Run

Two processes — start the backend first.

```bash
uv run askmydocs                            # backend  → http://127.0.0.1:8000   (docs at /docs)
uv run streamlit run src/askmydocs/app.py   # frontend → http://localhost:8501
```

## Using it

1. Open the Streamlit app.
2. Click **＋ New chat** in the sidebar.
3. Under **Documents**, add one or more PDFs and click **Index documents**.
4. Ask questions in the chat box. Expand **Sources** under any answer to see the
   file, page, and snippet each part came from.
5. Remove a single PDF with the ✕ next to it, or delete the whole chat (and its
   index) with the 🗑 button — a confirm step guards it.

---

## API

The Streamlit app is a thin client over this HTTP API (interactive docs at
`/docs`).

| Method   | Path                              | Purpose |
|----------|-----------------------------------|---------|
| `GET`    | `/health`                         | liveness + chat count |
| `POST`   | `/chats`                          | create a chat — `{title?}` |
| `GET`    | `/chats`                          | list chats with doc / message counts |
| `GET`    | `/chats/{id}`                     | chat + documents + messages + index stats |
| `PATCH`  | `/chats/{id}`                     | rename — `{title}` |
| `DELETE` | `/chats/{id}`                     | delete chat, its documents, its vectors |
| `POST`   | `/chats/{id}/upload`              | index PDFs — multipart, field `files` |
| `DELETE` | `/chats/{id}/documents/{doc_id}`  | remove one document |
| `POST`   | `/chats/{id}/chat`                | ask — `{question}` → `{answer, sources}` |

New chats are auto-titled from their first question.

---

## Configuration

All settings are environment variables with defaults — see [`.env.example`](.env.example).

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | — | **required** — Groq auth |
| `CHAT_MODEL` | `openai/gpt-oss-20b` | Groq model id |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | any sentence-transformers model |
| `CHROMA_DIR` | `./chroma_db` | vector store directory |
| `ASKMYDOCS_DB` | `./askmydocs.db` | SQLite database file |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1000` / `150` | chunking |
| `RAG_TOP_K` | `6` | chunks sent to the LLM (unscoped path) |
| `RAG_FETCH_K` | `24` | candidates pulled before thresholding |
| `RAG_MIN_SCORE` | `0.25` | cosine relevance floor |
| `RAG_PER_DOC_K` | `6` | chunks per document on the scoped path |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | backend bind address |
| `BACKEND_URL` | `http://127.0.0.1:8000` | where the frontend finds the backend |

> Changing `EMBEDDING_MODEL` (or the distance metric) makes the existing index
> incompatible — remove it and re-upload: `rm -rf chroma_db askmydocs.db`.

---

## Project layout

```
src/askmydocs/
├── __init__.py     # main() — launches the uvicorn server (the `askmydocs` script)
├── endpoints.py    # FastAPI routes
├── db.py           # SQLite: chats, documents, messages (cascade on delete)
├── rag.py          # ingestion, retrieval, answering — one Chroma collection per chat
├── app.py          # Streamlit frontend
└── main.py         # standalone Groq smoke test
```

Local data (`chroma_db/`, `askmydocs.db`, `.env`) is git-ignored.

---

## Known limitations

- **Document-name matching is word-based.** "the plan" alone won't match
  `Research Plan.pdf` — it needs the distinctive word ("research"). Descriptive
  filenames help.
- **`all-MiniLM-L6-v2` is a lightweight retriever.** For better recall on
  abstract questions, set `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` (re-index).
- **No dedup.** Re-uploading the same PDF into a chat adds duplicate chunks.
- **History isn't used for retrieval.** It's passed to the LLM but follow-up
  questions ("what about the second one?") don't rewrite the search query.
- **Single user, no authentication.**
