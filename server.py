from __future__ import annotations

import asyncio
import logging
import math
import mimetypes
import os
import shutil
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import auth
from agent import AgentLoop
from agent.logging import AgentLogger
from agent.loop import DEFAULT_DEADLINE_SECONDS, MAX_TOOL_ITERATIONS, EmptyAnswerError
from ingest.embed_store import ChromaIngestor, EmbedderUnavailable
from ingest.parse_documents import read_text_from_path
from providers import (
    SPECS,
    DataClass,
    NoProviderAvailable,
    PolicyViolation,
    ProviderRegistry,
    ProviderRouter,
    ProviderUnavailable,
    UsageMeter,
    load_routing_config,
)
from usage import AtCapacity, BudgetExceeded, UsageLimiter

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("legalllms")


def _resolve_env_mode(value: str | None) -> str:
    """Fails safe: only ENV=development (exact match) turns on developer-only surface
    area (the tool trace in /api/chat, /docs). Missing, blank or anything else is
    production, so a typo on the deployed service can't expose it."""
    return "development" if value == "development" else "production"


IS_PRODUCTION = _resolve_env_mode(os.getenv("ENV")) == "production"

# --- Providers, routing policy and cost controls -------------------------------------
#
# User-uploaded documents may only go to the paid PRIMARY_PROVIDER /
# FALLBACK_PROVIDER; Groq/NVIDIA may only see the bundled sample contract. The
# policy lives in providers/registry.py and is re-asserted on every provider call.
routing_config = load_routing_config()
registry = ProviderRegistry(routing_config)
router = ProviderRouter(registry)
usage_limiter = UsageLimiter.from_env()

# Per-request ceiling: once one question has spent this many tokens across its
# model calls, the agent stops searching and answers with what it has.
REQUEST_TOKEN_CEILING = int(os.getenv("REQUEST_TOKEN_CEILING", "60000"))


def _log_startup_config() -> None:
    """One INFO line with the EFFECTIVE non-secret configuration (after .env and
    defaults), so every deploy's log shows which routing and spend limits are live.
    Values only: this function never reads an API key."""
    paid = [pid for pid in (routing_config.primary, routing_config.fallback) if pid]
    referenced = list(dict.fromkeys([*paid, *routing_config.sample]))
    models = ", ".join(f"{pid}={os.getenv(pid.upper() + '_MODEL') or '-'}" for pid in referenced)
    prices = ", ".join(
        f"{pid}={os.getenv(pid.upper() + '_PRICE_INPUT_PER_MTOK') or '?'}/{os.getenv(pid.upper() + '_PRICE_OUTPUT_PER_MTOK') or '?'}"
        for pid in paid
    )
    logger.info(
        "startup config: env=%s csp=%s trust_proxy=%s primary=%s fallback=%s sample_providers=%s models=[%s] paid_prices_usd_per_mtok_in/out=[%s] "
        "global_daily_spend_cap_usd=%s user_daily_token_budget=%s request_token_ceiling=%s max_output_tokens=%s "
        "agent_max_iterations=%s agent_deadline_seconds=%s max_question_chars=%s",
        "production" if IS_PRODUCTION else "development",
        "report-only" if CSP_REPORT_ONLY else "enforced",
        "on" if TRUST_PROXY else "off",
        routing_config.primary or "-", routing_config.fallback or "-", ",".join(routing_config.sample) or "-",
        models or "-", prices or "-",
        usage_limiter.global_daily_spend_cap_usd, usage_limiter.user_daily_token_budget,
        REQUEST_TOKEN_CEILING, os.getenv("MAX_OUTPUT_TOKENS", "2048"),
        MAX_TOOL_ITERATIONS, DEFAULT_DEADLINE_SECONDS, MAX_QUESTION_CHARS,
    )
    if usage_limiter.spend_cap_is_fallback:
        logger.warning(
            "GLOBAL_DAILY_SPEND_CAP_USD is missing or invalid: using the fallback cap of $%.2f/day. "
            "Set it explicitly to match your budget.",
            usage_limiter.global_daily_spend_cap_usd,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _log_startup_config()
    # Validate every configured provider: its model must be listed AND a 1-token probe
    # must succeed (blocking network calls, so off the event loop). Afterwards the only
    # background activity is re-probing providers that failed TRANSIENTLY, on a
    # 1m -> 5m -> 15m -> 1h backoff. Healthy providers are never polled.
    await asyncio.to_thread(registry.validate_all)
    registry.start_background_reprobing()
    yield
    registry.stop_background_reprobing()


app = FastAPI(title="LegalLLMs Web Assistant", version="1.0.0", lifespan=lifespan)


class ApiError(Exception):
    """A user-facing failure with a machine-readable `code`, so the UI can tell
    "busy, retry" from "error" from "you're out of budget"."""

    def __init__(self, status_code: int, code: str, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retry_after = retry_after


@app.exception_handler(ApiError)
async def _api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "code": exc.code}, headers=headers)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # The default body is a list of dicts, which the UI would render as "[object Object]".
    message = "That request wasn't valid."
    for error in exc.errors():
        location = error.get("loc", ())
        if "question" in location and error.get("type") == "string_too_long":
            message = f"Your question is too long (the limit is {MAX_QUESTION_CHARS} characters)."
            break
        if "question" in location:
            message = "Please type a question."
            break
        if "top_k" in location:
            message = f"top_k must be between 1 and {MAX_TOP_K}."
            break
    return JSONResponse(status_code=422, content={"detail": message, "code": "invalid_request"})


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

# The API docs exist only with ENV=development. Gated per request (rather than by
# passing docs_url=None to FastAPI) so the tests can exercise both modes.
DEV_ONLY_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


@app.middleware("http")
async def _hide_api_docs_outside_development(request: Request, call_next):
    if IS_PRODUCTION and request.url.path in DEV_ONLY_PATHS:
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    return await call_next(request)


# Everything the page loads is served from this origin (static/vendor holds pdf.js and
# the fonts), so the policy is 'self' only: no 'unsafe-inline', no 'unsafe-eval'.
# (With ENV=development, /docs loads Swagger UI from a CDN, so it renders blank unless
# CSP_REPORT_ONLY=true.)
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data: blob:; worker-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


def _csp_report_only(value: str | None) -> bool:
    """CSP_REPORT_ONLY=true sends the policy as Content-Security-Policy-Report-Only
    (violations only show in the browser console). Missing or anything else enforces it."""
    return (value or "").strip().lower() == "true"


CSP_REPORT_ONLY = _csp_report_only(os.getenv("CSP_REPORT_ONLY"))


def _apply_security_headers(response):
    csp_header = "Content-Security-Policy-Report-Only" if CSP_REPORT_ONLY else "Content-Security-Policy"
    response.headers[csp_header] = CONTENT_SECURITY_POLICY
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


# Registered after the docs gate, so it wraps it: every response gets these headers,
# including static files, API errors and that 404.
@app.middleware("http")
async def _security_headers(request: Request, call_next):
    return _apply_security_headers(await call_next(request))


# Unhandled exceptions are answered by Starlette's outermost ServerErrorMiddleware,
# outside the middleware above, so this handler adds the headers itself. Starlette
# re-raises afterwards, so uvicorn still logs the traceback.
@app.exception_handler(Exception)
async def _unhandled_error_handler(request: Request, _exc: Exception) -> JSONResponse:
    logger.error("unhandled error on %s %s", request.method, request.url.path)
    return _apply_security_headers(JSONResponse(
        status_code=500, content={"detail": "Something went wrong. Please try again.", "code": "error"},
    ))


DATA_DIR = Path(os.getenv("DATA_FOLDER", "./data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

ingestor = ChromaIngestor(persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))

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


def _env_flag(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


# Set TRUST_PROXY=1 only behind exactly one trusted reverse proxy that appends the
# connecting client's IP to X-Forwarded-For (Render's edge does). Off by default.
TRUST_PROXY = _env_flag(os.getenv("TRUST_PROXY"))


def _client_ip(request: Request) -> str:
    """The IP the per-IP limits key on.

    TRUST_PROXY off: the TCP peer; X-Forwarded-For is ignored, since any client can send it.
    TRUST_PROXY on: the LAST X-Forwarded-For entry, the address the trusted proxy saw and
    appended. Earlier entries are whatever the client sent, so they are never used.
    (uvicorn's own proxy handling stays off: with forwarded_allow_ips="*", which Render's
    changing proxy IPs would require, it takes the FIRST entry, which the client controls.)"""
    if TRUST_PROXY:
        hops = [h.strip() for h in ",".join(request.headers.getlist("x-forwarded-for")).split(",") if h.strip()]
        if hops:
            return hops[-1]
    return request.client.host if request.client else "unknown"


def _check_auth_rate_limit(request: Request, bucket: str, limit: int) -> None:
    key = f"{bucket}:{_client_ip(request)}"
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


MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "10"))


class ChatRequest(BaseModel):
    # Provider and model are chosen by the server (routing policy), never by the
    # client: any `provider`/`model` a client still sends is ignored.
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS, description="Question about contracts")
    top_k: int = Field(5, ge=1, le=MAX_TOP_K, description="Number of initial chunks to retrieve")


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
    # The model's tool calls with their arguments verbatim: model output, which
    # contract text can steer. Returned only with ENV=development; otherwise the
    # key is omitted (the JSONL log still records tool names).
    tool_trace: Optional[List[ToolTraceItem]] = Field(default=None, exclude_if=lambda v: v is None)
    provider: str
    model: str
    abstained: bool = False
    code: Optional[str] = None


def _check(name: str, probe) -> str:
    try:
        return "ok" if probe() else "fail"
    except Exception:  # noqa: BLE001 - any failure of a dependency means "unhealthy"
        logger.warning("health check failed: %s", name, exc_info=True)
        return "fail"


def _check_db() -> bool:
    from contextlib import closing

    with closing(auth._connect()) as conn:
        conn.execute("SELECT 1 FROM users LIMIT 1").fetchall()
        conn.execute("SELECT 1 FROM sessions LIMIT 1").fetchall()
    usage_limiter.check_db()
    return True


def _local_checks() -> dict[str, str]:
    """Dependencies inside this container: a restart can fix these."""
    return {
        "database": _check("database", _check_db),
        "chroma": _check("chroma", lambda: ingestor.collection.count() >= 0),
        "embedder": _check("embedder", lambda: ingestor.embedder_healthy()),
    }


def _provider_checks() -> dict[str, str]:
    """Upstream LLM providers: a restart can't fix these."""
    return {
        "sample_provider": _check("sample_provider", lambda: registry.valid_sample_count() >= 1),
        "paid_provider": _check("paid_provider", lambda: registry.valid_paid_count() >= 1),
    }


def _overall_status(local: dict[str, str], providers: dict[str, str]) -> str:
    if any(v != "ok" for v in local.values()):
        return "unhealthy"
    if any(v != "ok" for v in providers.values()):
        return "degraded"
    return "ok"


@app.get("/api/health")
def health_check() -> JSONResponse:
    """PUBLIC liveness check (the platform's healthCheckPath).

    Non-200 ONLY when a local dependency is broken — the database, Chroma or the
    embedding model — i.e. something a restart can fix. When no sample provider or
    no paid provider validates, the service is "degraded" but still 200: restarting
    the container can't fix a provider outage, and a red check would block deploys
    and bounce the service while uploads (or the sample) may still work.

    Says nothing about providers — no names, states or reasons. That's
    /api/health/detail, which requires auth."""
    local = _local_checks()
    overall = _overall_status(local, _provider_checks())
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE if overall == "unhealthy" else status.HTTP_200_OK,
        content={"status": overall, "checks": local},
    )


@app.get("/api/health/detail")
def health_detail(_owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    """AUTHENTICATED: every check plus each configured provider's state and public
    reason. Never includes upstream error bodies, model ids or anything from the
    environment; the full diagnostic detail is in the server log only."""
    local = _local_checks()
    provider_checks = _provider_checks()
    try:
        providers = registry.snapshot()
    except Exception:  # noqa: BLE001 - never let reporting break the health check itself
        logger.warning("could not build provider snapshot for /api/health/detail", exc_info=True)
        providers = []
    return {
        "status": _overall_status(local, provider_checks),
        "checks": {**local, **provider_checks},
        "providers": providers,
    }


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


CHAT_TIMEOUT_MARGIN_SECONDS = 5


def _chat_timeout_seconds() -> int:
    """How long the browser should wait for /api/chat before giving up. The agent
    deadline is soft: it stops starting new tool rounds, then makes one final answer
    call, which can take up to a provider's call timeout. So: deadline + the slowest
    configured call timeout + a small margin. (Retries and failover can still run
    longer; the client then shows a retryable timeout.)"""
    return math.ceil(DEFAULT_DEADLINE_SECONDS + registry.max_call_timeout_seconds() + CHAT_TIMEOUT_MARGIN_SECONDS)


@app.get("/api/config")
def client_config(_owner: str = Depends(auth.get_current_user)) -> dict[str, int]:
    """Server-side limits the web client mirrors, so it never has to guess them."""
    return {"chat_timeout_seconds": _chat_timeout_seconds(), "max_question_chars": MAX_QUESTION_CHARS}


@app.get("/api/providers")
def list_providers(_owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    """The providers that serve uploaded documents (primary, then fallback). The
    server picks between them; this is informational, not a selector. Requires a
    login because it names providers and model ids; the web UI doesn't call it."""
    providers = []
    for role, pid in (("primary", routing_config.primary), ("fallback", routing_config.fallback)):
        if not pid:
            continue
        spec = SPECS[pid]
        state = registry.status(pid).state
        providers.append({
            "id": pid,
            "name": spec.label,
            "role": role,
            "configured": state == "ok",
            "default_model": os.getenv(f"{pid.upper()}_MODEL", ""),
            "is_free": False,
        })
    return {"current_default": routing_config.primary or "", "providers": providers}


def _is_sample_only(owner: str) -> bool:
    """True when everything this user has indexed is the bundled sample. This is the
    same rule that routes their questions to the free-tier providers, so the UI's
    "don't enter confidential information" notice is shown exactly when it applies."""
    total_chunks, bundled_chunks = ingestor.owner_summary(owner)
    return total_chunks > 0 and bundled_chunks == total_chunks


@app.get("/api/documents")
def list_documents(owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    docs = ingestor.list_indexed_documents(owner)
    return {
        "documents": docs,
        "total_chunks": sum(d["chunk_count"] for d in docs),
        "sample_only": _is_sample_only(owner),
    }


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


EMBEDDER_UNAVAILABLE_MESSAGE = "Document search is temporarily unavailable. Please try again in a few minutes."


def _embedder_unavailable_error() -> ApiError:
    return ApiError(503, "embedder_unavailable", EMBEDDER_UNAVAILABLE_MESSAGE, retry_after=60)


def _require_embedder() -> None:
    """Refuse before writing anything when the local embedding model isn't loaded
    (the failure itself is logged loudly by the ingestor)."""
    if ingestor.embedder is None:
        raise _embedder_unavailable_error()


ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".txt"}
NO_TEXT_MESSAGE = "No readable text found. Scanned PDFs aren't supported yet."
UNREADABLE_FILE_MESSAGE = (
    "We couldn't read this file. It may be damaged or password-protected, "
    "or a text file that isn't saved as UTF-8."
)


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
    _require_embedder()

    user_dir = DATA_DIR / owner
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / Path(file.filename).name
    is_new_file = not dest_path.exists()
    # Staged next to its destination and moved into place only once it has readable
    # text: a scanned PDF must leave nothing behind, and must not overwrite an earlier
    # document with the same name. (Any readable text yields at least one chunk.)
    staging_path = user_dir / f".incoming-{uuid.uuid4().hex}{suffix}"
    try:
        _write_upload_within_limit(file, staging_path)
        try:
            has_text = bool(read_text_from_path(staging_path).strip())
        except Exception as exc:  # noqa: BLE001 - each parser fails differently (pypdf, python-docx, UTF-8)
            # The user's file, not a server fault: damaged, password-protected, or a .txt
            # that isn't UTF-8. The exception type is logged so real parser bugs stay visible.
            logger.warning("upload rejected, unreadable file owner=%s error=%s", owner, type(exc).__name__)
            raise ApiError(422, "unreadable_file", UNREADABLE_FILE_MESSAGE)
        if not has_text:
            logger.info("upload rejected, no readable text owner=%s", owner)
            raise ApiError(422, "no_text", NO_TEXT_MESSAGE)
        staging_path.replace(dest_path)
    finally:
        staging_path.unlink(missing_ok=True)

    try:
        chunks_count = ingestor.ingest_file(dest_path, owner=owner, force=True)
    except EmbedderUnavailable:
        if is_new_file:
            dest_path.unlink(missing_ok=True)  # don't leave a file with no chunks behind
        raise _embedder_unavailable_error()
    except Exception:
        logger.exception("Failed to ingest upload owner=%s filename=%s", owner, file.filename)
        raise HTTPException(status_code=500, detail="Failed to process this document. Please try again.")

    return {
        "filename": file.filename,
        "indexed_chunks": chunks_count,
        "documents": ingestor.list_indexed_documents(owner),
        "sample_only": _is_sample_only(owner),
    }


SAMPLE_CONTRACT_PATH = Path(__file__).parent / "data" / "service_agreement.txt"


@app.post("/api/sample-contract")
def ingest_sample_contract(owner: str = Depends(auth.get_current_user)) -> dict[str, Any]:
    """Lets a first-time visitor with no contract of their own see real
    results immediately, by indexing a bundled sample into their own
    workspace (fully opt-in, owner-scoped like any other upload)."""
    _require_embedder()
    user_dir = DATA_DIR / owner
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / SAMPLE_CONTRACT_PATH.name
    shutil.copyfile(SAMPLE_CONTRACT_PATH, dest_path)

    try:
        chunks_count = ingestor.ingest_file(dest_path, owner=owner, force=True, bundled=True)
    except EmbedderUnavailable:
        raise _embedder_unavailable_error()
    except Exception:
        logger.exception("Failed to ingest sample contract owner=%s", owner)
        raise HTTPException(status_code=500, detail="Failed to load the sample contract. Please try again.")

    return {
        "filename": SAMPLE_CONTRACT_PATH.name,
        "indexed_chunks": chunks_count,
        "documents": ingestor.list_indexed_documents(owner),
        "sample_only": _is_sample_only(owner),
    }


SAMPLE_UNAVAILABLE_MESSAGE = "The sample contract is temporarily unavailable. Please try again later."

NO_DOCUMENTS_MESSAGE = (
    "You haven't uploaded a contract yet. Upload a contract first (or try the sample contract), "
    "then ask your question."
)


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest, owner: str = Depends(auth.get_current_user)) -> ChatResponse:
    started = time.monotonic()

    # 1. Nothing indexed -> no model call, no budget spent.
    total_chunks, bundled_chunks = ingestor.owner_summary(owner)
    if total_chunks == 0:
        return ChatResponse(
            answer=NO_DOCUMENTS_MESSAGE, citations=[], incomplete=False, iterations=0,
            tool_trace=None if IS_PRODUCTION else [], provider="", model="", code="no_documents",
        )

    # 2. Routing class: free-tier providers may see the request ONLY when everything
    #    this user has indexed is the bundled sample. Anything else is customer data.
    data_class = DataClass.SAMPLE if bundled_chunks == total_chunks else DataClass.USER

    # 3. Cost controls (DB-backed): per-user daily token budget, global daily spend cap.
    try:
        reservation = usage_limiter.reserve(owner, counts_against_spend=data_class is DataClass.USER)
    except BudgetExceeded:
        raise ApiError(429, "daily_budget", "You've reached today's usage limit. It resets at midnight UTC.")
    except AtCapacity:
        logger.error("GLOBAL DAILY SPEND CAP REACHED; refusing new requests until the UTC day rolls over")
        raise ApiError(503, "at_capacity", "We're at capacity right now. Please try again later.", retry_after=300)

    meter = UsageMeter()
    agent_logger = AgentLogger(verbose=True)
    outcome = "error"
    result = None
    provider_id = model_id = ""
    try:
        provider = router.provider_for(data_class, meter)
        provider_id, model_id = provider.provider_id, provider.model
        agent = AgentLoop(
            provider=provider,
            ingestor=ingestor,
            owner=owner,
            provider_name=provider_id,
            model_name=model_id,
            should_stop=lambda: meter.total_tokens >= REQUEST_TOKEN_CEILING,
            logger=agent_logger,
        )
        result = agent.ask(req.question, initial_top_k=req.top_k)
        outcome = "ok"
    except NoProviderAvailable:
        logger.error("no provider available for data_class=%s owner=%s", data_class.value, owner)
        if data_class is DataClass.SAMPLE:
            # Deliberately NOT retried on the paid providers: the demo must never spend the paid budget.
            outcome = "sample_unavailable"
            raise ApiError(503, "sample_unavailable", SAMPLE_UNAVAILABLE_MESSAGE, retry_after=60)
        outcome = "unavailable"
        raise ApiError(503, "unavailable", "The assistant is temporarily unavailable. Please try again later.", retry_after=60)
    except ProviderUnavailable as exc:
        request_was_rejected = exc.last_error is not None and exc.last_error.kind == "bad_request"
        if data_class is DataClass.SAMPLE and not request_was_rejected:
            # Every free provider failed (busy, out of credit, bad key): the sample is simply unavailable.
            outcome = "sample_unavailable"
            raise ApiError(503, "sample_unavailable", SAMPLE_UNAVAILABLE_MESSAGE, retry_after=60)
        if exc.busy:
            outcome = "busy"
            raise ApiError(503, "busy", "The assistant is busy right now. Please try again in a moment.", retry_after=5)
        outcome = "error"
        raise ApiError(500, "error", "Something went wrong answering your question. Please try again.")
    except EmbedderUnavailable:
        outcome = "embedder_unavailable"
        raise _embedder_unavailable_error()
    except EmptyAnswerError:
        outcome = "error"
        logger.error("empty answer after retry owner=%s provider=%s model=%s", owner, meter.last_provider, meter.last_model)
        raise ApiError(500, "error", "The assistant couldn't produce an answer. Please try again.")
    except PolicyViolation:
        outcome = "policy_violation"
        logger.critical("ROUTING POLICY VIOLATION blocked a provider call owner=%s data_class=%s", owner, data_class.value, exc_info=True)
        raise ApiError(500, "error", "Something went wrong answering your question. Please try again.")
    except Exception:
        outcome = "error"
        logger.exception("Agent loop error owner=%s data_class=%s", owner, data_class.value)
        raise ApiError(500, "error", "Something went wrong answering your question. Please try again.")
    finally:
        try:
            usage_limiter.settle(reservation, meter.records)
        except Exception:  # noqa: BLE001 - never mask the real outcome with a bookkeeping error
            logger.exception("failed to record usage owner=%s", owner)
        agent_logger.log_request(
            owner=owner,
            status=outcome,
            data_class=data_class.value,
            provider=meter.last_provider or provider_id,
            model=meter.last_model or model_id,
            input_tokens=meter.input_tokens,
            output_tokens=meter.output_tokens,
            est_cost_usd=meter.cost_usd,
            latency_ms=int((time.monotonic() - started) * 1000),
            calls=len(meter.records),
            failover=meter.failover_used,
            iterations=result.iterations if result else None,
            abstained=result.abstained if result else False,
        )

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
        tool_trace=None if IS_PRODUCTION else trace_items,
        provider=meter.last_provider,
        model=meter.last_model,
        abstained=result.abstained,
    )


# Serve static web frontend files. StaticFiles takes Content-Type from `mimetypes`,
# which varies by platform (this Python has no .woff2; the Windows registry can map .js
# to text/plain), and with X-Content-Type-Options: nosniff a wrong type blocks the
# script. Pin the types the page needs.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("font/woff2", ".woff2")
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
    # uvicorn never rewrites the client address from X-Forwarded-For. Behind Render the
    # proxy IPs aren't fixed, so forwarded_allow_ips would have to be "*", and then
    # uvicorn takes the FIRST X-Forwarded-For entry, which any client can forge.
    # TRUST_PROXY instead makes _client_ip() use the LAST entry (the one Render appends).
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False, proxy_headers=False)
