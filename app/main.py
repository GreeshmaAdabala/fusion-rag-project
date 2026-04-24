from __future__ import annotations

import csv
import html
import io
import sys
import threading
import uuid
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from app.rag import config
from app.rag.fusion import FusionRAGEngine


config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
BASE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Fusion RAG Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

engine = FusionRAGEngine()
session_lock = threading.Lock()
sessions: dict[str, list[dict]] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", **engine.stats()}


@app.post("/api/session")
def create_session() -> dict:
    session_id = str(uuid.uuid4())
    with session_lock:
        sessions[session_id] = []
    return {"session_id": session_id}


@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)) -> JSONResponse:
    uploaded = []
    failed = []
    for upload in files:
        suffix = Path(upload.filename or "").suffix.lower()
        if not upload.filename:
            failed.append({"file": "unknown", "error": "Missing filename"})
            continue
        if suffix == "":
            failed.append({"file": upload.filename, "error": "Unknown file extension"})
            continue
        content = await upload.read()
        max_bytes = config.MAX_FILE_SIZE_MB * 1024 * 1024
        if len(content) > max_bytes:
            failed.append({"file": upload.filename, "error": f"File exceeds {config.MAX_FILE_SIZE_MB} MB"})
            continue
        target = config.UPLOAD_DIR / upload.filename
        target.write_bytes(content)
        try:
            record = engine.add_file(target)
            uploaded.append(record)
        except Exception as exc:
            failed.append({"file": upload.filename, "error": str(exc)})
    return JSONResponse({"uploaded": uploaded, "failed": failed, **engine.stats()})


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict:
    with session_lock:
        history = sessions.setdefault(payload.session_id, [])
        history.append({"role": "user", "content": payload.message})
        prior_history = history[:-1]

    if not engine.chunks:
        reply = {
            "answer": "Upload at least one document before starting the chat.",
            "citations": [],
            "queries": [payload.message],
            "confidence": "low",
            "grounded": False,
        }
    else:
        generated, chunks, queries = engine.answer(payload.message, prior_history)
        reply = {
            "answer": generated.answer,
            "citations": [
                {
                    "file_name": chunk.file_name,
                    "chunk_index": chunk.chunk_index,
                    "score": round(chunk.score, 4),
                    "relevance": round(chunk.relevance, 4),
                    "excerpt": chunk.text[:260],
                }
                for chunk in chunks
            ],
            "queries": queries,
            "confidence": generated.confidence,
            "grounded": generated.grounded,
        }

    with session_lock:
        sessions[payload.session_id].append(
            {
                "role": "assistant",
                "content": reply["answer"],
                "citations": reply["citations"],
                "confidence": reply["confidence"],
                "grounded": reply["grounded"],
            }
        )
    return reply


@app.get("/api/session/{session_id}")
def get_session(session_id: str) -> dict:
    with session_lock:
        messages = sessions.get(session_id)
        if messages is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"session_id": session_id, "messages": messages}


@app.get("/api/export/{session_id}.csv")
def export_csv(session_id: str) -> StreamingResponse:
    with session_lock:
        messages = sessions.get(session_id)
        if messages is None:
            raise HTTPException(status_code=404, detail="Session not found")
        rows = list(messages)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["role", "content", "confidence", "grounded"])
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "role": row.get("role", ""),
                "content": row.get("content", ""),
                "confidence": row.get("confidence", ""),
                "grounded": row.get("grounded", ""),
            }
        )
    return StreamingResponse(
        iter([buffer.getvalue().encode("utf-8")]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{session_id}.csv"'},
    )


@app.get("/api/export/{session_id}.pdf")
def export_pdf(session_id: str) -> StreamingResponse:
    with session_lock:
        messages = sessions.get(session_id)
        if messages is None:
            raise HTTPException(status_code=404, detail="Session not found")
        rows = list(messages)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="Fusion RAG Chat Export")
    styles = getSampleStyleSheet()
    story = [Paragraph("Fusion RAG Chat Export", styles["Title"]), Spacer(1, 12)]
    for message in rows:
        role = message.get("role", "assistant").title()
        confidence = message.get("confidence", "")
        story.append(Paragraph(f"<b>{role}</b> {confidence}", styles["Heading4"]))
        safe_content = html.escape(message.get("content", "")).replace("\n", "<br/>")
        story.append(Paragraph(safe_content, styles["BodyText"]))
        story.append(Spacer(1, 10))
    doc.build(story)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{session_id}.pdf"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
