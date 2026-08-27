from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from askmydocs.rag import answer_question, get_stats, ingest_pdf

load_dotenv()

app = FastAPI(title="AskMyDocs")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[ChatMessage] = []


@app.get("/health")
async def health():
    stats = get_stats()
    return {
        "status": "ok",
        "chunks": stats["chunks"],
        "files": stats["files"],
    }


@app.post("/upload")
async def upload_docs(files: list[UploadFile] = File(...)):
    results = []
    total_chunks = 0
    for file in files:
        contents = await file.read()
        try:
            chunks = ingest_pdf(file.filename or "unknown.pdf", contents)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                status_code=422,
                detail=f"Failed to ingest {file.filename!r}: {e}",
            ) from e
        total_chunks += chunks
        results.append({"file": file.filename, "chunks": chunks})

    return {
        "status": "ok",
        "indexed": total_chunks,
        "files": [f.filename for f in files],
        "details": results,
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        return answer_question(
            req.question,
            [m.model_dump() for m in req.history],
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}") from e
