"""
Core RAG logic for AskMyDocs: PDF ingestion and question answering.

Each chat owns an isolated Chroma collection ("amd_<chat_id>"). Ingestion and
retrieval always operate within one chat; deleting a chat drops its collection.

Ingestion:  bytes -> per-page text (pypdf) -> chunks -> embeddings -> Chroma
Answering:  question -> (doc-scoped) similarity search + threshold -> context -> Groq

Environment variables:
    GROQ_API_KEY          required, used for the chat model
    EMBEDDING_MODEL       default "sentence-transformers/all-MiniLM-L6-v2"
    CHAT_MODEL            default "openai/gpt-oss-20b"
    CHROMA_DIR            default "./chroma_db"
    RAG_CHUNK_SIZE        default 1000
    RAG_CHUNK_OVERLAP     default 150
    RAG_TOP_K             default 6      chunks passed to the LLM (unscoped path)
    RAG_FETCH_K          default 24      candidates pulled before thresholding
    RAG_MIN_SCORE        default 0.25    drop candidates below this relevance
    RAG_PER_DOC_K        default 6      chunks per document on the scoped path
"""

from __future__ import annotations

import io
import os
import re
from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-oss-20b")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("RAG_TOP_K", "6"))
FETCH_K = int(os.getenv("RAG_FETCH_K", "24"))
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.25"))
PER_DOC_K = int(os.getenv("RAG_PER_DOC_K", "6"))

SYSTEM_PROMPT = (
    "You answer questions about the user's documents using ONLY the provided context.\n"
    "The context holds excerpts from one or more DISTINCT documents, each labeled with "
    "its filename and page. Follow these rules strictly:\n"
    "- A fact is supported only by the exact file its excerpt came from. Never attribute "
    "content from one document to another.\n"
    "- If the context does not contain the answer, say so plainly and state what is "
    "missing. Do not guess or draw on general knowledge.\n"
    "- When asked to compare documents, only compare what is actually present in the "
    "excerpts; if a document is not represented in the context, say you cannot see it.\n"
    "- Cite inline as [<filename> p.<page>] for every claim."
)

# Words to ignore when matching document names mentioned in a question.
_STOPWORDS = {
    "the", "a", "an", "my", "our", "your", "and", "or", "of", "for", "to", "in",
    "on", "with", "vs", "versus", "between", "pdf", "document", "doc", "file",
    "letter",  # keep "cover" as the distinguishing token for "cover letter"
}


# --------------------------------------------------------------------------
# Shared singletons
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=CHROMA_DIR)


@lru_cache(maxsize=1)
def _embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    return ChatGroq(model=CHAT_MODEL, temperature=0)


def _collection_name(chat_id: str) -> str:
    return f"amd_{chat_id}"


_stores: dict[str, Chroma] = {}


def get_vectorstore(chat_id: str) -> Chroma:
    """Return this chat's Chroma collection (created on first use, then cached)."""
    store = _stores.get(chat_id)
    if store is None:
        store = Chroma(
            client=_client(),
            collection_name=_collection_name(chat_id),
            embedding_function=_embeddings(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        _stores[chat_id] = store
    return store


def delete_chat_vectors(chat_id: str) -> None:
    """Drop the whole collection for a chat."""
    try:
        _client().delete_collection(_collection_name(chat_id))
    except Exception:  # noqa: BLE001  (collection may not exist yet)
        pass
    _stores.pop(chat_id, None)


def delete_document_vectors(chat_id: str, filename: str) -> int:
    """Remove all chunks of one file from a chat's collection. Returns the count."""
    store = get_vectorstore(chat_id)
    try:
        got = store.get(where={"source": filename})
    except Exception:  # noqa: BLE001
        return 0
    ids = got.get("ids") or []
    if ids:
        store.delete(ids=ids)
    return len(ids)


# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------
def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )


def ingest_pdf(chat_id: str, filename: str, contents: bytes) -> int:
    """Extract, chunk, embed and store one PDF in a chat. Returns chunks added."""
    reader = PdfReader(io.BytesIO(contents))
    splitter = _splitter()

    chunks: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for chunk in splitter.split_text(text):
            chunks.append(
                Document(
                    page_content=chunk,
                    metadata={"source": filename, "page": page_num},
                )
            )

    if chunks:
        get_vectorstore(chat_id).add_documents(chunks)
    return len(chunks)


def get_stats(chat_id: str) -> dict:
    """Return {chunks, files: {name: count}} for one chat's collection."""
    try:
        data = get_vectorstore(chat_id).get(include=["metadatas"])
    except Exception:  # noqa: BLE001
        return {"chunks": 0, "files": {}}

    metadatas = data.get("metadatas") or []
    per_file: dict[str, int] = {}
    for md in metadatas:
        src = (md or {}).get("source", "unknown")
        per_file[src] = per_file.get(src, 0) + 1
    return {"chunks": len(metadatas), "files": per_file}


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
def _name_tokens(text: str) -> list[str]:
    return [
        t for t in re.split(r"[^a-z0-9]+", text.lower())
        if t and t not in _STOPWORDS
    ]


def match_sources(question: str, sources: list[str]) -> list[str]:
    """Indexed filenames whose distinguishing words all appear in the question."""
    q_tokens = set(_name_tokens(question))
    if not q_tokens:
        return []
    matched = []
    for src in sources:
        stem = re.sub(r"\.[^.]+$", "", src)
        tokens = _name_tokens(stem)
        if tokens and all(t in q_tokens for t in tokens):
            matched.append(src)
    return matched


def _retrieve(chat_id: str, question: str) -> tuple[list[Document], list[str]]:
    store = get_vectorstore(chat_id)
    targets = match_sources(question, list(get_stats(chat_id)["files"].keys()))

    if targets:
        docs: list[Document] = []
        for src in targets:
            hits = store.similarity_search_with_relevance_scores(
                question, k=PER_DOC_K, filter={"source": src}
            )
            docs.extend(d for d, _ in hits)
        return docs, targets

    hits = store.similarity_search_with_relevance_scores(question, k=FETCH_K)
    kept = [d for d, score in hits if score >= MIN_SCORE]
    if not kept:
        kept = [d for d, _ in hits]
    return kept[:TOP_K], []


def _format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'unknown')} p.{d.metadata.get('page', '?')}]\n"
        f"{d.page_content}"
        for d in docs
    )


def _history_messages(history: list[dict]) -> list:
    out = []
    for m in history:
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
    return out


def answer_question(
    chat_id: str, question: str, history: list[dict] | None = None
) -> dict:
    """Retrieve within a chat and answer. Returns {"answer", "sources"}."""
    history = history or []
    docs, scoped = _retrieve(chat_id, question)

    if not docs:
        return {
            "answer": "This chat has no indexed documents yet. Upload a PDF first.",
            "sources": [],
        }

    scope_note = ""
    if scoped:
        scope_note = f"\n\n(The context below is drawn only from: {', '.join(scoped)}.)"

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *_history_messages(history),
        HumanMessage(
            content=(
                f"Context from the documents:{scope_note}\n\n"
                f"{_format_context(docs)}\n\nQuestion: {question}"
            )
        ),
    ]
    response = get_llm().invoke(messages)

    seen: set[tuple] = set()
    sources = []
    for d in docs:
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page"),
                "snippet": d.page_content[:300],
            }
        )
    return {"answer": response.content, "sources": sources}
