"""
Streamlit frontend for AskMyDocs — a multi-document RAG chat system.

Conversations live on the backend. Each chat owns its own uploaded documents and
its message history; deleting a chat removes both. All RAG logic is server-side.

Backend endpoints used:
    GET    /health
    GET    /chats                         -> [chat summaries]
    POST   /chats            {title?}      -> chat
    GET    /chats/{id}                     -> chat + documents + messages + stats
    DELETE /chats/{id}
    POST   /chats/{id}/upload   (multipart "files")
    DELETE /chats/{id}/documents/{doc_id}
    POST   /chats/{id}/chat    {question}  -> {answer, sources}

Run with:  streamlit run src/askmydocs/app.py
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
CHAT_TIMEOUT = 180
UPLOAD_TIMEOUT = 300
DEFAULT_TIMEOUT = 10

st.set_page_config(
    page_title="AskMyDocs",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.5rem; max-width: 820px; }
      #MainMenu, footer, header { visibility: hidden; }
      .amd-title { font-size: 1.5rem; font-weight: 650; letter-spacing: -0.01em; margin: 0; }
      .amd-pill  { display: inline-flex; align-items: center; gap: .4rem; font-size: .8rem;
                   padding: .2rem .6rem; border-radius: 999px;
                   border: 1px solid rgba(128,128,128,.25); }
      .amd-dot   { width: .5rem; height: .5rem; border-radius: 999px; display: inline-block; }
      .amd-ok { background: #16a34a; } .amd-bad { background: #dc2626; } .amd-warn { background: #d97706; }
      .amd-src   { font-size: .82rem; line-height: 1.4; padding: .5rem .7rem;
                   border-left: 2px solid rgba(128,128,128,.35); margin: .35rem 0;
                   background: rgba(128,128,128,.06); border-radius: 4px; }
      section[data-testid="stSidebar"] .stButton button { text-align: left; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
@st.cache_resource
def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=(502, 503, 504),
        allowed_methods=frozenset(["GET", "POST", "DELETE", "PATCH"]),
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


class ApiError(Exception):
    pass


def api(method: str, path: str, **kw) -> Any:
    kw.setdefault("timeout", DEFAULT_TIMEOUT)
    try:
        r = _session().request(method, f"{BACKEND_URL}{path}", **kw)
        r.raise_for_status()
        return r.json() if r.content else None
    except requests.exceptions.ConnectionError as e:
        raise ApiError(f"Cannot reach the backend at {BACKEND_URL}.") from e
    except requests.exceptions.Timeout as e:
        raise ApiError("The backend took too long to respond.") from e
    except requests.exceptions.HTTPError as e:
        detail = str(e)
        if e.response is not None:
            try:
                detail = e.response.json().get("detail", e.response.text)
            except Exception:  # noqa: BLE001
                detail = e.response.text[:300]
        raise ApiError(f"Backend error: {detail}") from e


def backend_up() -> bool:
    try:
        api("GET", "/health", timeout=4)
        return True
    except ApiError:
        return False


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
if "chat_id" not in st.session_state:
    st.session_state.chat_id = None
if "pending" not in st.session_state:
    st.session_state.pending = None
if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = None

up = backend_up()


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources · {len(sources)}"):
        for i, s in enumerate(sources, 1):
            name = s.get("source", "unknown")
            page = s.get("page")
            loc = f" · p.{page}" if page is not None else ""
            snippet = (s.get("snippet") or "").strip().replace("\n", " ")
            st.markdown(
                f'<div class="amd-src"><b>{i}. {name}</b>{loc}<br>{snippet}</div>',
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------
# Sidebar — chat list & documents
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Chats")

    if not up:
        st.error("Backend offline.")
        st.caption(f"`{BACKEND_URL}`")
        if st.button("↻ Retry", use_container_width=True):
            st.rerun()
        st.stop()

    if st.button("＋  New chat", use_container_width=True, type="primary"):
        chat = api("POST", "/chats", json={})
        st.session_state.chat_id = chat["id"]
        st.session_state.pending = None
        st.rerun()

    chats = api("GET", "/chats") or []
    if st.session_state.chat_id not in {c["id"] for c in chats}:
        st.session_state.chat_id = chats[0]["id"] if chats else None

    for c in chats:
        active = c["id"] == st.session_state.chat_id
        row, delcol = st.columns([0.82, 0.18])
        label = ("● " if active else "") + (c["title"] or "New chat")
        if row.button(label, key=f"sel_{c['id']}", use_container_width=True):
            st.session_state.chat_id = c["id"]
            st.session_state.pending = None
            st.session_state.confirm_delete = None
            st.rerun()
        if delcol.button("🗑", key=f"del_{c['id']}", help="Delete this chat"):
            st.session_state.confirm_delete = c["id"]
            st.rerun()
        row.caption(f"{c['document_count']} docs · {c['message_count']} msgs")

    if st.session_state.confirm_delete:
        cid = st.session_state.confirm_delete
        st.warning("Delete this chat and all its documents?")
        yes, no = st.columns(2)
        if yes.button("Delete", key="confirm_yes", use_container_width=True):
            api("DELETE", f"/chats/{cid}")
            if st.session_state.chat_id == cid:
                st.session_state.chat_id = None
            st.session_state.confirm_delete = None
            st.toast("Chat deleted.", icon="🗑")
            st.rerun()
        if no.button("Cancel", key="confirm_no", use_container_width=True):
            st.session_state.confirm_delete = None
            st.rerun()

    # -- documents for the active chat --
    chat = None
    if st.session_state.chat_id:
        try:
            chat = api("GET", f"/chats/{st.session_state.chat_id}")
        except ApiError:
            st.session_state.chat_id = None

    if chat:
        st.divider()
        st.markdown("### Documents")
        uploaded = st.file_uploader(
            "Add PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"upl_{chat['id']}",
        )
        if st.button(
            "Index documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded,
        ):
            with st.spinner("Uploading and indexing…"):
                try:
                    multipart = [
                        ("files", (f.name, f.getvalue(), f.type or "application/pdf"))
                        for f in uploaded
                    ]
                    res = api(
                        "POST",
                        f"/chats/{chat['id']}/upload",
                        files=multipart,
                        timeout=UPLOAD_TIMEOUT,
                    )
                    st.toast(f"Indexed {res['indexed']} chunk(s).", icon="✅")
                    st.rerun()
                except ApiError as e:
                    st.error(str(e))

        for d in chat["documents"]:
            fcol, xcol = st.columns([0.82, 0.18])
            fcol.markdown(f"- {d['filename']}  ·  `{d['chunks']}`")
            if xcol.button("✕", key=f"docdel_{d['id']}", help="Remove document"):
                api("DELETE", f"/chats/{chat['id']}/documents/{d['id']}")
                st.toast("Document removed.", icon="🗑")
                st.rerun()
        if not chat["documents"]:
            st.caption("No documents in this chat yet.")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
st.markdown('<p class="amd-title">📄 AskMyDocs</p>', unsafe_allow_html=True)

if not st.session_state.chat_id or chat is None:
    st.markdown(
        '<span class="amd-pill"><span class="amd-dot amd-ok"></span>Connected</span>',
        unsafe_allow_html=True,
    )
    st.info("Create a chat from the sidebar to get started.", icon="💬")
    st.stop()

n_docs = len(chat["documents"])
n_chunks = chat.get("stats", {}).get("chunks", 0)
st.markdown(
    f'<span class="amd-pill"><span class="amd-dot '
    f'{"amd-ok" if n_docs else "amd-warn"}"></span>'
    f'{chat["title"]} · {n_docs} doc{"s" if n_docs != 1 else ""} · {n_chunks} chunks'
    "</span>",
    unsafe_allow_html=True,
)
st.write("")

if n_docs == 0:
    st.info("Upload a PDF into this chat from the sidebar to start asking questions.", icon="📎")

for m in chat["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources") or [])

# pending question
if st.session_state.pending:
    question = st.session_state.pending
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        started = time.time()
        with st.spinner("Thinking…"):
            try:
                data = api(
                    "POST",
                    f"/chats/{chat['id']}/chat",
                    json={"question": question},
                    timeout=CHAT_TIMEOUT,
                )
                answer = data.get("answer") or "_No answer returned._"
                sources = data.get("sources") or []
                err = False
            except ApiError as e:
                answer, sources, err = f"⚠️ {e}", [], True
        st.markdown(answer)
        render_sources(sources)
        if not err:
            st.caption(f"{time.time() - started:.1f}s")
    st.session_state.pending = None
    st.rerun()

disabled = n_docs == 0 or bool(st.session_state.pending)
placeholder = (
    "Add a document to this chat first"
    if n_docs == 0
    else "Ask a question about this chat's documents…"
)
if prompt := st.chat_input(placeholder, disabled=disabled):
    st.session_state.pending = prompt
    st.rerun()
