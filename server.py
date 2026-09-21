from __future__ import annotations

import logging
import os
import shutil
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("legalllms")

app = FastAPI(title="LegalLLMs Web Assistant", version="1.0.0")

# When true, only providers flagged is_free in _OPENAI_COMPATIBLE_BACKENDS are
# selectable — used to keep a public pilot deployment from ever touching a
# paid provider that has no cost-control guardrails (see AnthropicProvider).
PUBLIC_PROVIDERS_ONLY = os.getenv("PUBLIC_PROVIDERS_ONLY", "false").strip().lower() in {"1", "true", "yes"}


def _free_provider_ids() -> set[str]:
    return {key for key, cfg in _OPENAI_COMPATIBLE_BACKENDS.items() if cfg.get("is_free")}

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


MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Per-(bucket, IP) sliding-window counter to slow down credential-stuffing /
# mass-account-creation once the app has a public URL. Same in-memory
# dict-plus-lock shape as the chat quota above — no new dependency needed.
LOGIN_ATTEMPT_LIMIT = int(os.getenv("LOGIN_ATTEMPT_LIMIT", "10"))
SIGNUP_ATTEMPT_LIMIT = int(os.getenv("SIGNUP_ATTEMPT_LIMIT", "5"))
AUTH_ATTEMPT_WINDOW_SECONDS = int(os.getenv("AUTH_ATTEMPT_WINDOW_SECONDS", "900"))
_auth_attempts: dict[str, list[float]] = defaultdict(list)
_auth_attempts_lock = Lock()


def _check_auth_rate_limit(request: Request, bucket: str, limit: int) -> None:
    ip = request.client.host if request.client else "unknown"
    key = f"{bucket}:{ip}"
    now = time.monotonic()
    with _auth_attempts_lock:
        attempts = _auth_attempts[key]
        attempts[:] = [t for t in attempts if now - t < AUTH_ATTEMPT_WINDOW_SECONDS]
        if len(attempts) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many attempts. Please try again later.",
            )
        attempts.append(now)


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
def signup(req: SignupRequest, request: Request) -> AuthResponse:
    _check_auth_rate_limit(request, "signup", SIGNUP_ATTEMPT_LIMIT)
    try:
        user_id, token = auth.create_user(req.email, req.password)
    except auth.AuthError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return AuthResponse(user_id=user_id, token=token)


@app.post("/api/login", response_model=AuthResponse)
def login(req: LoginRequest, request: Request) -> AuthResponse:
    _check_auth_rate_limit(request, "login", LOGIN_ATTEMPT_LIMIT)
    try:
        user_id, token = auth.authenticate(req.email, req.password)
    except auth.AuthError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))
    return AuthResponse(user_id=user_id, token=token)


@app.post("/api/logout")
def logout(authorization: str | None = Header(None)) -> dict[str, str]:
    # Idempotent by design: an already-expired or garbage token still results
    # in a successful client-side logout rather than a 401.
    if authorization and authorization.startswith("Bearer "):
        auth.delete_session(authorization.removeprefix("Bearer ").strip())
    return {"status": "ok"}


@app.get("/api/providers")
def list_providers() -> dict[str, Any]:
    current_default = os.getenv("MODEL_PROVIDER", "groq").lower()
    providers = []

    # Free and Online APIs
    for key, cfg in _OPENAI_COMPATIBLE_BACKENDS.items():
        if PUBLIC_PROVIDERS_ONLY and not cfg.get("is_free"):
            continue
        providers.append({
            "id": key,
            "name": cfg.get("label", key.title()),
            "configured": bool(os.getenv(cfg["api_key_env"])),
            "default_model": os.getenv(cfg["model_env"], cfg["default_model"]),
            "is_free": cfg.get("is_free", False),
        })

    if not PUBLIC_PROVIDERS_ONLY:
        # Anthropic (paid, no cost-control guardrails yet — gated off publicly)
        providers.append({
            "id": "anthropic",
            "name": "Anthropic Claude (Paid API)",
            "configured": bool(os.getenv("ANTHROPIC_API_KEY")),
            "default_model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            "is_free": False,
        })

        # Local Ollama (offline dev fallback only — would just error out on a
        # hosted deployment with no local Ollama daemon)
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


ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _write_upload_within_limit(file: UploadFile, dest_path: Path) -> None:
    """Streams the upload to disk, aborting once MAX_UPLOAD_BYTES is exceeded.

    Content-Length can be absent or spoofed, so the cap is enforced against
    bytes actually written, not the declared header.
    """
    written = 0
    with dest_path.open("wb") as buffer:
        while chunk := file.file.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                buffer.close()
                dest_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds the {MAX_UPLOAD_MB}MB upload limit.",
                )
            buffer.write(chunk)


@app.post("/api/upload")
def upload_document(file: UploadFile = File(...), owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}",
        )

    user_dir = DATA_DIR / owner
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / Path(file.filename).name
    _write_upload_within_limit(file, dest_path)

    try:
        chunks_count = ingestor.ingest_file(dest_path, owner=owner, force=True)
    except Exception:
        logger.exception("Failed to ingest upload owner=%s filename=%s", owner, file.filename)
        raise HTTPException(status_code=500, detail="Failed to process this document. Please try again.")

    return {
        "filename": file.filename,
        "indexed_chunks": chunks_count,
        "documents": ingestor.list_indexed_documents(owner),
    }


SAMPLE_CONTRACT_PATH = Path(__file__).parent / "data" / "service_agreement.txt"


@app.post("/api/sample-contract")
def ingest_sample_contract(owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    """Lets a first-time visitor with no contract of their own see real
    results immediately, by indexing a bundled sample into their own
    workspace (fully opt-in, owner-scoped like any other upload)."""
    user_dir = DATA_DIR / owner
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / SAMPLE_CONTRACT_PATH.name
    shutil.copyfile(SAMPLE_CONTRACT_PATH, dest_path)

    try:
        chunks_count = ingestor.ingest_file(dest_path, owner=owner, force=True)
    except Exception:
        logger.exception("Failed to ingest sample contract owner=%s", owner)
        raise HTTPException(status_code=500, detail="Failed to load the sample contract. Please try again.")

    return {
        "filename": SAMPLE_CONTRACT_PATH.name,
        "indexed_chunks": chunks_count,
        "documents": ingestor.list_indexed_documents(owner),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest, owner: str = Depends(auth.get_current_user)) -> ChatResponse:
    provider_name = (req.provider or os.getenv("MODEL_PROVIDER") or "anthropic").lower()

    if PUBLIC_PROVIDERS_ONLY and provider_name not in _free_provider_ids():
        # Checked before the quota increment so a rejected request doesn't
        # burn the user's daily allowance.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This provider isn't available in the public pilot. Please pick a free-tier provider.",
        )

    _check_and_increment_quota(owner)

    try:
        provider = create_provider(provider_name)
    except Exception:
        logger.exception("Failed to initialize provider=%s owner=%s", provider_name, owner)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not initialize provider '{provider_name}'.",
        )

    model_name = req.model or getattr(provider, "model", "unknown")
    agent_logger = AgentLogger(verbose=True)
    agent = AgentLoop(
        provider=provider,
        ingestor=ingestor,
        owner=owner,
        provider_name=provider_name,
        model_name=model_name,
        logger=agent_logger,
    )

    try:
        result = agent.ask(req.question, initial_top_k=req.top_k)
    except Exception:
        logger.exception("Agent loop error owner=%s provider=%s", owner, provider_name)
        raise HTTPException(status_code=500, detail="Something went wrong answering your question. Please try again.")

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
    # The container is only reachable through Render's own edge proxy (never
    # directly from the internet), so trusting X-Forwarded-For from any peer
    # is safe here and is required for the per-IP auth rate limiter above to
    # see real client IPs instead of Render's internal proxy IP.
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False, forwarded_allow_ips="*")
