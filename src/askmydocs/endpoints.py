from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from askmydocs import db
from askmydocs.rag import (
    answer_question,
    delete_chat_vectors,
    delete_document_vectors,
    get_stats,
    ingest_pdf,
)

load_dotenv()
db.init_db()

app = FastAPI(title="AskMyDocs")


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class NewChat(BaseModel):
    title: str | None = None


class RenameChat(BaseModel):
    title: str


class ChatTurn(BaseModel):
    question: str


def _require_chat(chat_id: str) -> dict:
    chat = db.get_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "chats": len(db.list_chats())}


# --------------------------------------------------------------------------
# Chats
# --------------------------------------------------------------------------
@app.post("/chats")
async def create_chat(body: NewChat):
    return db.create_chat((body.title or "New chat").strip())


@app.get("/chats")
async def list_chats():
    return db.list_chats()


@app.get("/chats/{chat_id}")
async def get_chat(chat_id: str):
    chat = _require_chat(chat_id)
    chat["stats"] = get_stats(chat_id)
    return chat


@app.patch("/chats/{chat_id}")
async def rename_chat(chat_id: str, body: RenameChat):
    _require_chat(chat_id)
    db.rename_chat(chat_id, body.title.strip() or "New chat")
    return _require_chat(chat_id)


@app.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str):
    _require_chat(chat_id)
    delete_chat_vectors(chat_id)
    db.delete_chat(chat_id)
    return {"status": "deleted", "id": chat_id}


# --------------------------------------------------------------------------
# Documents (scoped to a chat)
# --------------------------------------------------------------------------
@app.post("/chats/{chat_id}/upload")
async def upload_docs(chat_id: str, files: list[UploadFile] = File(...)):
    _require_chat(chat_id)
    documents = []
    total_chunks = 0
    for file in files:
        contents = await file.read()
        name = file.filename or "unknown.pdf"
        try:
            chunks = ingest_pdf(chat_id, name, contents)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                status_code=422, detail=f"Failed to ingest {name!r}: {e}"
            ) from e
        total_chunks += chunks
        documents.append(db.add_document(chat_id, name, chunks))
    db.touch_chat(chat_id)
    return {"status": "ok", "indexed": total_chunks, "documents": documents}


@app.delete("/chats/{chat_id}/documents/{doc_id}")
async def delete_document(chat_id: str, doc_id: str):
    _require_chat(chat_id)
    doc = db.get_document(doc_id)
    if doc is None or doc["chat_id"] != chat_id:
        raise HTTPException(status_code=404, detail="Document not found")
    delete_document_vectors(chat_id, doc["filename"])
    db.delete_document(doc_id)
    db.touch_chat(chat_id)
    return {"status": "deleted", "id": doc_id}


# --------------------------------------------------------------------------
# Chat turn
# --------------------------------------------------------------------------
@app.post("/chats/{chat_id}/chat")
async def chat_turn(chat_id: str, body: ChatTurn):
    chat = _require_chat(chat_id)
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question is empty")

    history = [
        {"role": m["role"], "content": m["content"]} for m in chat["messages"]
    ]
    first_turn = not chat["messages"]

    try:
        result = answer_question(chat_id, question, history)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}") from e

    db.add_message(chat_id, "user", question)
    db.add_message(chat_id, "assistant", result["answer"], result.get("sources"))

    if first_turn and chat["title"] == "New chat":
        db.rename_chat(chat_id, question[:60])
    db.touch_chat(chat_id)
    return result
