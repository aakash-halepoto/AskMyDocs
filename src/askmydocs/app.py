"""
Streamlit frontend for AskMyDocs — a multi-document RAG chat system.

All RAG logic lives in the FastAPI backend. This client only talks to it over
HTTP. Expected endpoints:

    GET  {BACKEND_URL}/health  -> {"status": "ok", "chunks": int, "files": {name: count}}
    POST {BACKEND_URL}/upload  -> {"status": "ok", "indexed": int, "files": [...]}
    POST {BACKEND_URL}/chat    -> {"answer": str, "sources": [{source, page, snippet}]}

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

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
HEALTH_ENDPOINT = f"{BACKEND_URL}/health"
UPLOAD_ENDPOINT = f"{BACKEND_URL}/upload"
CHAT_ENDPOINT = f"{BACKEND_URL}/chat"
CHAT_TIMEOUT = 180  # seconds — LLM calls can be slow
UPLOAD_TIMEOUT = 300
HEALTH_TIMEOUT = 4

st.set_page_config(
    page_title="AskMyDocs",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling — minimal, restrained
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.5rem; max-width: 820px; }
      #MainMenu, footer, header { visibility: hidden; }
      .amd-title { font-size: 1.5rem; font-weight: 650; letter-spacing: -0.01em; margin: 0; }
      .amd-sub   { color: var(--text-color-secondary, #6b7280); font-size: 0.9rem; margin-top: .15rem; }
      .amd-pill  { display: inline-flex; align-items: center; gap: .4rem;
                   font-size: .8rem; padding: .2rem .6rem; border-radius: 999px;
                   border: 1px solid rgba(128,128,128,.25); }
      .amd-dot   { width: .5rem; height: .5rem; border-radius: 999px; display: inline-block; }
      .amd-ok    { background: #16a34a; }
      .amd-bad   { background: #dc2626; }
      .amd-warn  { background: #d97706; }
      .amd-src   { font-size: .82rem; line-height: 1.4; padding: .5rem .7rem;
                   border-left: 2px solid rgba(128,128,128,.35); margin: .35rem 0;
                   background: rgba(128,128,128,.06); border-radius: 4px; }
      .amd-src b { font-weight: 600; }
      .stChatInput { border-radius: 10px; }
      div[data-testid="stFileUploaderDropzone"] { padding: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# HTTP session with retries
# --------------------------------------------------------------------------
@st.cache_resource
def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=(502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"]),
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


def check_health() -> dict[str, Any]:
    """Return {'up': bool, 'chunks': int, 'files': dict, 'error': str|None}."""
    try:
        r = _session().get(HEALTH_ENDPOINT, timeout=HEALTH_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return {
            "up": True,
            "chunks": int(data.get("chunks", 0)),
            "files": dict(data.get("files", {})),
            "error": None,
        }
    except requests.exceptions.RequestException as e:
        return {"up": False, "chunks": 0, "files": {}, "error": str(e)}


def upload_files(files) -> dict:
    multipart = [
        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
        for f in files
    ]
    r = _session().post(UPLOAD_ENDPOINT, files=multipart, timeout=UPLOAD_TIMEOUT)
    r.raise_for_status()
    return r.json()


def ask_question(question: str, history: list[dict]) -> dict:
    payload = {
        "question": question,
        "history": [{"role": m["role"], "content": m["content"]} for m in history],
    }
    r = _session().post(CHAT_ENDPOINT, json=payload, timeout=CHAT_TIMEOUT)
    r.raise_for_status()
    return r.json()


def _http_error_message(e: requests.exceptions.HTTPError) -> str:
    resp = e.response
    if resp is None:
        return str(e)
    detail = resp.text
    try:
        detail = resp.json().get("detail", detail)
    except Exception:  # noqa: BLE001
        pass
    return f"Backend error {resp.status_code}: {str(detail)[:300]}"


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # {role, content, sources}
if "pending" not in st.session_state:
    st.session_state.pending = None  # question awaiting an answer
if "health" not in st.session_state:
    st.session_state.health = check_health()

health = st.session_state.health


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    seen: set[tuple] = set()
    unique = []
    for s in sources:
        key = (s.get("source"), s.get("page"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(s)
    with st.expander(f"Sources · {len(unique)}"):
        for i, s in enumerate(unique, 1):
            name = s.get("source", "unknown")
            page = s.get("page")
            loc = f" · p.{page}" if page is not None else ""
            snippet = (s.get("snippet") or "").strip().replace("\n", " ")
            st.markdown(
                f'<div class="amd-src"><b>{i}. {name}</b>{loc}<br>{snippet}</div>',
                unsafe_allow_html=True,
            )


def status_pill(h: dict) -> str:
    if not h["up"]:
        return '<span class="amd-pill"><span class="amd-dot amd-bad"></span>Backend offline</span>'
    if h["chunks"] == 0:
        return '<span class="amd-pill"><span class="amd-dot amd-warn"></span>Connected · no documents</span>'
    n = len(h["files"])
    return (
        f'<span class="amd-pill"><span class="amd-dot amd-ok"></span>'
        f'Connected · {n} doc{"s" if n != 1 else ""} · {h["chunks"]} chunks</span>'
    )


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Documents")

    if st.button("↻ Refresh status", use_container_width=True):
        st.session_state.health = check_health()
        st.rerun()

    uploaded = st.file_uploader(
        "Add PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button(
        "Index documents",
        type="primary",
        use_container_width=True,
        disabled=not uploaded or not health["up"],
    ):
        with st.spinner("Uploading and indexing…"):
            try:
                result = upload_files(uploaded)
                st.session_state.health = check_health()
                st.toast(
                    f"Indexed {result.get('indexed', '?')} chunk(s) "
                    f"from {len(uploaded)} file(s).",
                    icon="✅",
                )
                st.rerun()
            except requests.exceptions.ConnectionError:
                st.error("Could not reach the backend. Is it running?")
            except requests.exceptions.Timeout:
                st.error("Upload timed out. Try fewer or smaller files.")
            except requests.exceptions.HTTPError as e:
                st.error(_http_error_message(e))
            except Exception as e:  # noqa: BLE001
                st.error(f"Something went wrong: {e}")

    if health["files"]:
        st.markdown("###### Indexed")
        for name, count in sorted(health["files"].items()):
            st.markdown(f"- {name}  ·  `{count}`")
    elif health["up"]:
        st.caption("No documents indexed yet.")

    st.divider()
    if st.button("Clear chat", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.session_state.pending = None
        st.rerun()

    st.caption(f"Backend: `{BACKEND_URL}`")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<p class="amd-title">📄 AskMyDocs</p>', unsafe_allow_html=True)
st.markdown(status_pill(health), unsafe_allow_html=True)
st.write("")

# --------------------------------------------------------------------------
# Guidance banners
# --------------------------------------------------------------------------
if not health["up"]:
    st.error(
        f"**Backend offline.** Can't reach `{BACKEND_URL}`.\n\n"
        "Start it with `uv run askmydocs`, then hit **Refresh status**.",
        icon="🔌",
    )
elif health["chunks"] == 0:
    st.info("Upload one or more PDFs from the sidebar to start asking questions.", icon="📎")

# --------------------------------------------------------------------------
# Chat history
# --------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources") or [])

# --------------------------------------------------------------------------
# Handle a pending question (rendered on the rerun after submit)
# --------------------------------------------------------------------------
if st.session_state.pending:
    question = st.session_state.pending
    with st.chat_message("assistant"):
        placeholder = st.empty()
        started = time.time()
        with placeholder.container():
            st.markdown("_Thinking…_")
        try:
            data = ask_question(question, st.session_state.messages[:-1])
            answer = data.get("answer") or "_No answer returned._"
            sources = data.get("sources") or []
        except requests.exceptions.ConnectionError:
            answer, sources = "⚠️ Lost connection to the backend.", []
            st.session_state.health = check_health()
        except requests.exceptions.Timeout:
            answer, sources = (
                f"⚠️ The request timed out after {CHAT_TIMEOUT}s.",
                [],
            )
        except requests.exceptions.HTTPError as e:
            answer, sources = f"⚠️ {_http_error_message(e)}", []
        except Exception as e:  # noqa: BLE001
            answer, sources = f"⚠️ Something went wrong: {e}", []

        elapsed = time.time() - started
        placeholder.markdown(answer)
        render_sources(sources)
        if not answer.startswith("⚠️"):
            st.caption(f"{elapsed:.1f}s")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.session_state.pending = None
    st.rerun()

# --------------------------------------------------------------------------
# Chat input
# --------------------------------------------------------------------------
disabled = not health["up"] or health["chunks"] == 0 or bool(st.session_state.pending)
placeholder_text = (
    "Start the backend to chat"
    if not health["up"]
    else "Index a document to chat"
    if health["chunks"] == 0
    else "Ask a question about your documents…"
)

if prompt := st.chat_input(placeholder_text, disabled=disabled):
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": None})
    st.session_state.pending = prompt
    st.rerun()
