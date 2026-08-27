# AskMyDocs

A multi-document RAG (retrieval-augmented generation) chat app. Upload PDFs, ask
questions in natural language, and get answers grounded in your documents with
inline source citations.

- **Backend** — FastAPI. Handles ingestion (PDF → text → chunks → embeddings →
  vector store) and answering (retrieval → prompt → LLM).
- **Frontend** — Streamlit. A minimal chat UI that talks to the backend over HTTP;
  it holds no RAG logic itself.
- **LLM** — Groq (`openai/gpt-oss-20b` by default).
- **Embeddings** — local, via `sentence-transformers` (no API key, runs offline).
- **Vector store** — Chroma, persisted to `./chroma_db`.

