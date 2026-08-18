from __future__ import annotations

import os
import shutil
from collections import defaultdict
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import auth
from agent import AgentLoop
from agent.logging import AgentLogger
from ingest.embed_store import ChromaIngestor
from providers import create_provider, _OPENAI_COMPATIBLE_BACKENDS

load_dotenv()

app = FastAPI(title="LegalLLMs Web Assistant", version="1.0.0")

# The frontend is served same-origin from this app, so CORS isn't needed for it.
# Only set ALLOWED_ORIGINS if a separate dev frontend origin needs access.
_allowed_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path(os.getenv("DATA_FOLDER", "./data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

ingestor = ChromaIngestor(persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))

# Per-(owner, day) chat quota to protect the shared (often free-tier) LLM budget
# from one runaway or leaked-token user. Resets on process restart, which is
# acceptable for pilot scope.
DAILY_CHAT_LIMIT = int(os.getenv("DAILY_CHAT_LIMIT", "50"))
_chat_counts: dict[tuple[str, str], int] = defaultdict(int)
_chat_counts_lock = Lock()


def _check_and_increment_quota(owner: str) -> None:
    key = (owner, date.today().isoformat())
    with _chat_counts_lock:
        if _chat_counts[key] >= DAILY_CHAT_LIMIT:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Daily question limit reached. Please try again tomorrow.",
            )
        _chat_counts[key] += 1


class SignupRequest(BaseModel):
    email: str = Field(..., min_length=1)
    password: str = Field(..., min_length=8)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class AuthResponse(BaseModel):
    user_id: str
    token: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question about contracts")
    provider: Optional[str] = Field(None, description="LLM provider name")
    model: Optional[str] = Field(None, description="Model identifier override")
    top_k: int = Field(5, ge=1, le=20, description="Number of initial chunks to retrieve")


class CitationItem(BaseModel):
    chunk_id: str
    parent_section: str
    text: Optional[str] = None
    source: Optional[str] = None


class ToolTraceItem(BaseModel):
    iteration: int
    tool_name: str
    arguments: dict[str, Any]


class ChatResponse(BaseModel):
    answer: str
    citations: List[CitationItem]
    incomplete: bool
    iterations: int
    tool_trace: List[ToolTraceItem]
    provider: str
    model: str


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "LegalLLMs Assistant API"}


@app.post("/api/signup", response_model=AuthResponse)
def signup(req: SignupRequest) -> AuthResponse:
    try:
        user_id, token = auth.create_user(req.email, req.password)
    except auth.AuthError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return AuthResponse(user_id=user_id, token=token)


@app.post("/api/login", response_model=AuthResponse)
def login(req: LoginRequest) -> AuthResponse:
    try:
        user_id, token = auth.authenticate(req.email, req.password)
    except auth.AuthError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))
    return AuthResponse(user_id=user_id, token=token)


@app.get("/api/providers")
def list_providers() -> dict[str, Any]:
    current_default = os.getenv("MODEL_PROVIDER", "groq").lower()
    providers = []

    # Free and Online APIs
    for key, cfg in _OPENAI_COMPATIBLE_BACKENDS.items():
        providers.append({
            "id": key,
            "name": cfg.get("label", key.title()),
            "configured": bool(os.getenv(cfg["api_key_env"])),
            "default_model": os.getenv(cfg["model_env"], cfg["default_model"]),
            "is_free": cfg.get("is_free", False),
        })

    # Anthropic
    providers.append({
        "id": "anthropic",
        "name": "Anthropic Claude (Paid API)",
        "configured": bool(os.getenv("ANTHROPIC_API_KEY")),
        "default_model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        "is_free": False,
    })

    # Local Ollama (optional offline dev fallback)
    providers.append({
        "id": "ollama",
        "name": "Local Ollama (Offline Dev)",
        "configured": True,
        "default_model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "is_free": True,
    })

    return {"current_default": current_default, "providers": providers}


@app.get("/api/documents")
def list_documents(owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    docs = ingestor.list_indexed_documents(owner)
    return {"documents": docs, "total_chunks": sum(d["chunk_count"] for d in docs)}


@app.get("/api/documents/{filename}")
def get_document_full_text(filename: str, owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    doc_info = ingestor.get_document_full_text(filename, owner=owner)
    if not doc_info:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found in index")
    return doc_info


@app.get("/api/documents/{filename}/file")
def get_document_raw_file(filename: str, owner: str = Depends(auth.get_current_user)) -> FileResponse:
    safe_name = Path(filename).name
    file_path = DATA_DIR / owner / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")
    return FileResponse(str(file_path), filename=safe_name)


@app.get("/api/chunk/{chunk_id}")
def get_chunk_details(chunk_id: str, owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    chunk = ingestor.get_chunk(chunk_id, owner=owner)
    if not chunk:
        raise HTTPException(status_code=404, detail=f"Chunk {chunk_id} not found")

    parent_section = chunk["metadata"].get("parent_section", "")
    source = chunk["metadata"].get("source", "")
    siblings = ingestor.get_by_parent_section(parent_section, owner=owner) if parent_section else [chunk]

    return {
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "metadata": chunk["metadata"],
        "source": source,
        "parent_section": parent_section,
        "sibling_count": len(siblings),
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...), owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    allowed_extensions = {".pdf", ".docx", ".doc", ".txt"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(allowed_extensions)}",
        )

    user_dir = DATA_DIR / owner
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / Path(file.filename).name
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        chunks_count = ingestor.ingest_file(dest_path, owner=owner, force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {exc}")

    return {
        "filename": file.filename,
        "indexed_chunks": chunks_count,
        "documents": ingestor.list_indexed_documents(owner),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest, owner: str = Depends(auth.get_current_user)) -> ChatResponse:
    _check_and_increment_quota(owner)
    provider_name = (req.provider or os.getenv("MODEL_PROVIDER") or "anthropic").lower()

    try:
        provider = create_provider(provider_name)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not initialize provider '{provider_name}': {exc}",
        )

    model_name = req.model or getattr(provider, "model", "unknown")
    logger = AgentLogger(verbose=True)
    agent = AgentLoop(
        provider=provider,
        ingestor=ingestor,
        owner=owner,
        provider_name=provider_name,
        model_name=model_name,
        logger=logger,
    )

    try:
        result = agent.ask(req.question, initial_top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent loop error: {exc}")

    citations_hydrated: List[CitationItem] = []
    for c in result.citations:
        chunk = ingestor.get_chunk(c.chunk_id, owner=owner)
        citations_hydrated.append(CitationItem(
            chunk_id=c.chunk_id,
            parent_section=c.parent_section,
            text=chunk["text"] if chunk else None,
            source=chunk["metadata"].get("source") if chunk else None,
        ))

    trace_items = [
        ToolTraceItem(iteration=t.iteration, tool_name=t.tool_name, arguments=t.arguments)
        for t in result.tool_trace
    ]

    return ChatResponse(
        answer=result.answer,
        citations=citations_hydrated,
        incomplete=result.incomplete,
        iterations=result.iterations,
        tool_trace=trace_items,
        provider=provider_name,
        model=model_name,
    )


# Serve static web frontend files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def read_root():
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "LegalLLMs Server Running. Please place index.html in static/"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
