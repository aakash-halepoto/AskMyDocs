"""
SQLite persistence for chats, their documents, and their message history.

One file (default ./askmydocs.db, override with ASKMYDOCS_DB). Deleting a chat
cascades to its documents and messages; the caller is responsible for dropping
the matching Chroma collection (see rag.delete_chat_vectors).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = os.getenv("ASKMYDOCS_DB", "./askmydocs.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,
    chat_id    TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    filename   TEXT NOT NULL,
    chunks     INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    sources    TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_chat ON documents(chat_id);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _conn() as c:
        c.executescript(_SCHEMA)


# --------------------------------------------------------------------------
# Chats
# --------------------------------------------------------------------------
def create_chat(title: str = "New chat") -> dict:
    cid = _new_id()
    now = _now()
    with _conn() as c:
        c.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (cid, title or "New chat", now, now),
        )
    return get_chat(cid)  # type: ignore[return-value]


def list_chats() -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            """
            SELECT ch.*,
              (SELECT COUNT(*) FROM documents d WHERE d.chat_id = ch.id) AS document_count,
              (SELECT COUNT(*) FROM messages  m WHERE m.chat_id = ch.id) AS message_count
            FROM chats ch
            ORDER BY ch.updated_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_chat(chat_id: str) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if row is None:
            return None
        chat = dict(row)
        chat["documents"] = [
            dict(r)
            for r in c.execute(
                "SELECT * FROM documents WHERE chat_id = ? ORDER BY created_at, filename",
                (chat_id,),
            )
        ]
        chat["messages"] = [
            _message(r)
            for r in c.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)
            )
        ]
    return chat


def rename_chat(chat_id: str, title: str) -> None:
    with _conn() as c:
        c.execute(
            "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
            (title or "New chat", _now(), chat_id),
        )


def touch_chat(chat_id: str) -> None:
    with _conn() as c:
        c.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (_now(), chat_id))


def delete_chat(chat_id: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------
def add_document(chat_id: str, filename: str, chunks: int) -> dict:
    did = _new_id()
    now = _now()
    with _conn() as c:
        c.execute(
            "INSERT INTO documents (id, chat_id, filename, chunks, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (did, chat_id, filename, chunks, now),
        )
        row = c.execute("SELECT * FROM documents WHERE id = ?", (did,)).fetchone()
    return dict(row)


def get_document(doc_id: str) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def delete_document(doc_id: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------
def _message(row: sqlite3.Row) -> dict:
    m = dict(row)
    m["sources"] = json.loads(m["sources"]) if m["sources"] else []
    return m


def add_message(
    chat_id: str, role: str, content: str, sources: list | None = None
) -> dict:
    now = _now()
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO messages (chat_id, role, content, sources, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (chat_id, role, content, json.dumps(sources) if sources else None, now),
        )
        row = c.execute(
            "SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
    return _message(row)


def get_messages(chat_id: str) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)
        ).fetchall()
    return [_message(r) for r in rows]
