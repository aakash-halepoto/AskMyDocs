"""
Core RAG logic for AskMyDocs: PDF ingestion and question answering.

Ingestion:  bytes -> per-page text (pypdf) -> chunks -> embeddings -> Chroma
Answering:  question -> (scoped) similarity search + threshold -> context -> Groq

Environment variables:
    GROQ_API_KEY          required, used for the chat model
    EMBEDDING_MODEL       default "sentence-transformers/all-MiniLM-L6-v2"
    CHAT_MODEL            default "openai/gpt-oss-20b"
    CHROMA_DIR            default "./chroma_db"
    RAG_COLLECTION        default "askmydocs"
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
RAG_COLLECTION = os.getenv("RAG_COLLECTION", "askmydocs")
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


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return a persistent Chroma vector store (created lazily, once)."""
    return Chroma(
        collection_name=RAG_COLLECTION,
        embedding_function=HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        ),
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    return ChatGroq(model=CHAT_MODEL, temperature=0)


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )


def ingest_pdf(filename: str, contents: bytes) -> int:
    """Extract, chunk, embed and store one PDF. Returns the number of chunks added."""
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
        get_vectorstore().add_documents(chunks)
    return len(chunks)


def get_stats() -> dict:
    """Return index stats: total chunks and per-file chunk counts."""
    store = get_vectorstore()
    try:
        data = store.get(include=["metadatas"])
    except Exception:  # noqa: BLE001
        return {"chunks": 0, "files": {}}

    metadatas = data.get("metadatas") or []
    per_file: dict[str, int] = {}
    for md in metadatas:
        src = (md or {}).get("source", "unknown")
        per_file[src] = per_file.get(src, 0) + 1
    return {"chunks": len(metadatas), "files": per_file}


def _name_tokens(text: str) -> list[str]:
    return [
        t for t in re.split(r"[^a-z0-9]+", text.lower())
        if t and t not in _STOPWORDS
    ]


def match_sources(question: str, sources: list[str]) -> list[str]:
    """Indexed filenames whose distinguishing words all appear in the question.

    e.g. question "gaps between my cover letter and research plan" with sources
    ["Cover Letter.pdf", "Research Plan.pdf", "FastAPI.pdf"] -> the first two.
    """
    q_tokens = set(_name_tokens(question))
    if not q_tokens:
        return []
    matched = []
    for src in sources:
        stem = re.sub(r"\.[^.]+$", "", src)  # drop extension
        tokens = _name_tokens(stem)
        if tokens and all(t in q_tokens for t in tokens):
            matched.append(src)
    return matched


def _retrieve(question: str) -> tuple[list[Document], list[str]]:
    """Return (chunks, scoped_filenames). scoped_filenames is empty on the
    global path."""
    store = get_vectorstore()
    targets = match_sources(question, list(get_stats()["files"].keys()))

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
    if not kept:  # nothing cleared the bar — fall back to the best few
        kept = [d for d, _ in hits]
    return kept[:TOP_K], []


def _format_context(docs: list[Document]) -> str:
    blocks = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        blocks.append(f"[{src} p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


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


def answer_question(question: str, history: list[dict] | None = None) -> dict:
    """Retrieve relevant chunks and answer. Returns {"answer": str, "sources": [...]}"""
    history = history or []
    docs, scoped = _retrieve(question)

    if not docs:
        return {
            "answer": "I don't have any indexed documents to answer that from. "
            "Upload some PDFs first.",
            "sources": [],
        }

    scope_note = ""
    if scoped:
        scope_note = (
            "\n\n(The context below is drawn only from: "
            + ", ".join(scoped)
            + ".)"
        )

    context = _format_context(docs)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *_history_messages(history),
        HumanMessage(
            content=(
                f"Context from the documents:{scope_note}\n\n{context}\n\n"
                f"Question: {question}"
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
