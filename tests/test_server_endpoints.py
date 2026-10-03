from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path

# server.py reads DATA_FOLDER/CHROMA_PERSIST_DIR/AUTH_DB_PATH once, at import
# time, to build its module-level `ingestor`/`DATA_DIR`/`usage_limiter` globals — so
# these must point at a throwaway directory *before* `import server` runs, rather
# than via a per-test monkeypatch fixture. load_dotenv() (also called at
# server.py import time) never overrides variables already present in
# os.environ, so setting these first also keeps the real local .env's values
# from leaking into the test process (and its provider keys out of it).
_TEST_DIR = Path(tempfile.mkdtemp(prefix="legalllms_server_test_"))
os.environ["DATA_FOLDER"] = str(_TEST_DIR / "data")
os.environ["CHROMA_PERSIST_DIR"] = str(_TEST_DIR / "chroma_db")
os.environ["AUTH_DB_PATH"] = str(_TEST_DIR / "auth.db")
os.environ["AGENT_LOG_PATH"] = str(_TEST_DIR / "agent_trace.jsonl")
# The fail-safe defaults, pinned so a developer's .env can't change them. Tests that need
# other behavior monkeypatch `server.IS_PRODUCTION` / `server.CSP_REPORT_ONLY`.
os.environ["ENV"] = "production"
os.environ["CSP_REPORT_ONLY"] = "false"

import pytest
from fastapi.testclient import TestClient

import auth
import server
from ingest.embed_store import ChromaIngestor
from providers.base import LLMResponse, Usage
from providers.resilient import ProviderRouter, RetryConfig
from tests._stubs import BASE_ENV, answer, busy, failure, hash_embedding, make_registry, make_stubs
from usage import UsageLimiter

# auth.py only runs init_db() once, at its own first import anywhere in the
# test session — which may have already happened (with a different
# AUTH_DB_PATH) before this file's env vars took effect. Explicitly
# (re-)initialize the schema against *this* AUTH_DB_PATH so the tables
# actually exist in the tmp DB file these tests point at.
auth.init_db()

LOG_PATH = Path(os.environ["AGENT_LOG_PATH"])
SECRET_QUESTION = "Does the Acme Falcon NDA let us terminate early?"


@pytest.fixture(autouse=True)
def _isolated_server_state(monkeypatch):
    """Every test starts with clean rate-limit state, a fast network-free embedder,
    stub providers (never the network), and a fresh generous usage limiter."""
    server._auth_attempts.clear()
    monkeypatch.setattr(server.ingestor, "_embed_texts", lambda texts: [hash_embedding(t) for t in texts])
    _install(monkeypatch, make_stubs())
    LOG_PATH.unlink(missing_ok=True)


def _real_embed_path(monkeypatch, embedder) -> None:
    """Undo the fixture's stub: the ingestor's real _embed_texts, with `embedder` as the
    model (None = not loaded; an object whose encode() raises = failing)."""
    monkeypatch.setattr(server.ingestor, "_embed_texts", ChromaIngestor._embed_texts.__get__(server.ingestor))
    monkeypatch.setattr(server.ingestor, "embedder", embedder)


def _install(monkeypatch, stubs, *, limiter=None, retry=None):
    """Point the server at a stub-backed registry/router (and optionally a limiter)."""
    registry = make_registry(stubs)
    monkeypatch.setattr(server, "registry", registry)
    monkeypatch.setattr(server, "routing_config", registry.config)
    monkeypatch.setattr(server, "router", ProviderRouter(registry, retry or RetryConfig(max_retries=1, backoff_base_seconds=0.0, backoff_max_seconds=0.0)))
    monkeypatch.setattr(
        server, "usage_limiter",
        limiter or UsageLimiter(10**9, 10**6, db_path=_TEST_DIR / "auth.db"),
    )
    return registry


@pytest.fixture
def client():
    return TestClient(server.app)


def _signup(client: TestClient, email: str, password: str = "hunter22") -> str:
    res = client.post("/api/signup", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _user_with_sample(client: TestClient, email: str) -> str:
    token = _signup(client, email)
    assert client.post("/api/sample-contract", headers=_auth(token)).status_code == 200
    return token


def _user_with_upload(client: TestClient, email: str, text: str = "Section 1 Term\nThe term is one year.\nSection 2 Fees\nFees are due in 30 days.") -> str:
    token = _signup(client, email)
    res = client.post("/api/upload", headers=_auth(token), files={"file": ("my_contract.txt", text.encode(), "text/plain")})
    assert res.status_code == 200, res.text
    return token


def _chat(client: TestClient, token: str, question: str = "What is the term?", **extra):
    return client.post("/api/chat", headers=_auth(token), json={"question": question, **extra})


def _log_records() -> list[dict]:
    return [json.loads(line) for line in LOG_PATH.read_text().splitlines()] if LOG_PATH.exists() else []


# --- accounts, auth limits (unchanged) ---------------------------------------------------

def test_signup_login_logout_flow(client: TestClient) -> None:
    _signup(client, "flow@example.com")

    res = client.post("/api/login", json={"email": "flow@example.com", "password": "hunter22"})
    assert res.status_code == 200
    token = res.json()["token"]

    res = client.get("/api/documents", headers=_auth(token))
    assert res.status_code == 200

    res = client.post("/api/logout", headers=_auth(token))
    assert res.status_code == 200

    # The token was deleted server-side by /api/logout, so it's now invalid.
    res = client.get("/api/documents", headers=_auth(token))
    assert res.status_code == 401


def test_logout_with_no_or_garbage_token_is_a_harmless_no_op(client: TestClient) -> None:
    assert client.post("/api/logout").status_code == 200
    assert client.post("/api/logout", headers={"Authorization": "Bearer garbage"}).status_code == 200


def test_login_rate_limit_blocks_after_threshold(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(server, "LOGIN_ATTEMPT_LIMIT", 3)
    _signup(client, "ratelimited@example.com")

    for _ in range(3):
        res = client.post("/api/login", json={"email": "ratelimited@example.com", "password": "wrong-password"})
        assert res.status_code == 401

    res = client.post("/api/login", json={"email": "ratelimited@example.com", "password": "wrong-password"})
    assert res.status_code == 429


def test_signup_rate_limit_blocks_after_threshold(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(server, "SIGNUP_ATTEMPT_LIMIT", 2)

    assert client.post("/api/signup", json={"email": "a@example.com", "password": "hunter22"}).status_code == 200
    assert client.post("/api/signup", json={"email": "b@example.com", "password": "hunter22"}).status_code == 200

    res = client.post("/api/signup", json={"email": "c@example.com", "password": "hunter22"})
    assert res.status_code == 429


def test_sample_contract_ingests_into_the_caller_owner_only(client: TestClient) -> None:
    alice_token = _signup(client, "alice-sample@example.com")
    bob_token = _signup(client, "bob-sample@example.com")

    res = client.post("/api/sample-contract", headers=_auth(alice_token))
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["filename"] == "service_agreement.txt"
    assert data["indexed_chunks"] > 0

    alice_docs = client.get("/api/documents", headers=_auth(alice_token)).json()
    assert any(d["source"] == "service_agreement.txt" for d in alice_docs["documents"])

    # Fully opt-in and owner-scoped: Bob doesn't get Alice's sample contract
    # just because she loaded it.
    bob_docs = client.get("/api/documents", headers=_auth(bob_token)).json()
    assert bob_docs["documents"] == []


# --- empty index -----------------------------------------------------------------------------

def test_no_indexed_documents_says_upload_first_without_calling_a_model_or_spending_budget(client, monkeypatch) -> None:
    stubs = make_stubs()
    limiter = UsageLimiter(1000, 10.0, db_path=_TEST_DIR / "auth.db")
    _install(monkeypatch, stubs, limiter=limiter)
    token = _signup(client, "empty-index@example.com")

    res = _chat(client, token)

    assert res.status_code == 200
    body = res.json()
    assert body["code"] == "no_documents"
    assert "upload a contract first" in body["answer"].lower()
    assert body["provider"] == "" and body["citations"] == [] and body["iterations"] == 0
    assert all(not stub.calls for stub in stubs.values())  # no model was called
    user_id = client.post("/api/login", json={"email": "empty-index@example.com", "password": "hunter22"}).json()["user_id"]
    assert limiter.snapshot(user_id)["user_tokens_used"] == 0  # no usage recorded...
    assert not _log_records() or all(r["event"] != "request" for r in _log_records())  # ...and no request logged


# --- routing: the policy, end to end -------------------------------------------------------------

def test_a_user_with_only_the_sample_is_served_by_a_free_provider(client, monkeypatch) -> None:
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _user_with_sample(client, "sample-only@example.com")

    res = _chat(client, token)

    assert res.status_code == 200, res.text
    assert res.json()["provider"] == "groq"
    assert stubs["groq"].calls and not stubs["anthropic"].calls and not stubs["openai"].calls


def _disable_free(stubs, *names):
    for name in names:
        stubs[name].served = set()  # model "retired": startup validation disables the provider


def test_the_sample_is_unavailable_when_every_free_provider_is_unusable_and_never_uses_paid(client, monkeypatch) -> None:
    stubs = make_stubs()
    _disable_free(stubs, "groq", "nvidia", "cerebras")
    _install(monkeypatch, stubs)
    token = _user_with_sample(client, "sample-down@example.com")

    res = _chat(client, token)

    assert res.status_code == 503
    assert res.json()["code"] == "sample_unavailable"
    assert res.json()["detail"] == "The sample contract is temporarily unavailable. Please try again later."
    assert all(not stub.calls for stub in stubs.values())  # in particular: the healthy PAID providers were not used


def test_the_sample_is_unavailable_when_all_three_free_providers_fail_at_request_time(client, monkeypatch) -> None:
    stubs = make_stubs(groq=[busy()] * 9, nvidia=[busy(429)] * 9, cerebras=[busy(500)] * 9)
    _install(monkeypatch, stubs)
    token = _user_with_sample(client, "sample-flaky@example.com")

    res = _chat(client, token)

    assert res.status_code == 503 and res.json()["code"] == "sample_unavailable"
    assert not stubs["anthropic"].calls and not stubs["openai"].calls
    assert len(stubs["cerebras"].calls) == 2  # the whole chain was tried (1 retry each)


def test_the_sample_fails_over_groq_to_nvidia_to_cerebras(client, monkeypatch) -> None:
    stubs = make_stubs(groq=[busy()] * 9, nvidia=[busy()] * 9)
    _install(monkeypatch, stubs)
    token = _user_with_sample(client, "sample-chain@example.com")

    res = _chat(client, token)

    assert res.status_code == 200 and res.json()["provider"] == "cerebras"
    assert not stubs["anthropic"].calls and not stubs["openai"].calls
    assert _log_records()[-1]["failover"] is True


def test_upload_questions_are_still_paid_only_when_the_sample_chain_is_down(client, monkeypatch) -> None:
    stubs = make_stubs()
    _disable_free(stubs, "groq", "nvidia", "cerebras")
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "uploads-fine@example.com")

    res = _chat(client, token)

    assert res.status_code == 200 and res.json()["provider"] == "anthropic"


def test_a_user_with_an_uploaded_document_is_served_only_by_paid_providers(client, monkeypatch) -> None:
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "uploader@example.com")

    res = _chat(client, token)

    assert res.status_code == 200, res.text
    assert res.json()["provider"] == "anthropic" and res.json()["model"] == "claude-test"
    assert stubs["anthropic"].calls
    assert not stubs["groq"].calls and not stubs["nvidia"].calls


def test_uploading_any_document_moves_a_sample_user_off_the_free_tier(client, monkeypatch) -> None:
    """Sample + a real upload = customer data in the index, so the request is USER class."""
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _user_with_sample(client, "mixed@example.com")
    client.post("/api/upload", headers=_auth(token), files={"file": ("nda.txt", b"Section 1 Secret\nConfidential terms.", "text/plain")})

    res = _chat(client, token)

    assert res.json()["provider"] == "anthropic"
    assert not stubs["groq"].calls and not stubs["nvidia"].calls


def test_a_user_file_named_like_the_sample_is_not_treated_as_the_sample(client, monkeypatch) -> None:
    """The routing class comes from a server-set flag on the chunks, never from a filename."""
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _signup(client, "spoofname@example.com")
    client.post("/api/upload", headers=_auth(token), files={"file": ("service_agreement.txt", b"Section 1 Mine\nMy confidential deal.", "text/plain")})

    res = _chat(client, token)

    assert res.json()["provider"] == "anthropic"
    assert not stubs["groq"].calls and not stubs["nvidia"].calls


def test_the_client_cannot_pick_the_provider_or_model(client, monkeypatch) -> None:
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "picker@example.com")

    res = _chat(client, token, provider="groq", model="gpt-fake-9000")

    assert res.status_code == 200
    assert res.json()["provider"] == "anthropic" and res.json()["model"] == "claude-test"
    assert not stubs["groq"].calls


def test_uploaded_documents_are_never_sent_to_free_tiers_even_when_both_paid_providers_are_down(client, monkeypatch) -> None:
    stubs = make_stubs(anthropic=[busy()] * 9, openai=[busy()] * 9)
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "outage@example.com")

    res = _chat(client, token)

    assert res.status_code == 503 and res.json()["code"] == "busy"
    assert not stubs["groq"].calls and not stubs["nvidia"].calls and not stubs["cerebras"].calls  # the whole point


def test_the_paid_fallback_takes_over_when_the_primary_fails(client, monkeypatch) -> None:
    stubs = make_stubs(anthropic=[busy()] * 9)
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "failover@example.com")

    res = _chat(client, token)

    assert res.status_code == 200 and res.json()["provider"] == "openai"
    assert _log_records()[-1]["failover"] is True


# --- user-visible failure modes -------------------------------------------------------------------

def test_a_busy_provider_is_reported_as_busy_with_a_retry_hint(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs(anthropic=[busy(429)] * 9, openai=[busy(503)] * 9))
    token = _user_with_upload(client, "busy@example.com")

    res = _chat(client, token)

    assert res.status_code == 503
    assert res.json()["code"] == "busy" and "try again" in res.json()["detail"].lower()
    assert res.headers["Retry-After"] == "5"


def test_a_real_failure_is_reported_as_an_error_not_busy(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs(anthropic=[failure("bad_request", 400, "prompt too long")]))
    token = _user_with_upload(client, "error@example.com")

    res = _chat(client, token)

    assert res.status_code == 500 and res.json()["code"] == "error"
    assert "prompt too long" not in res.text  # upstream detail is logged, not shown to users


def test_an_empty_answer_is_retried_transparently(client, monkeypatch) -> None:
    stubs = make_stubs(anthropic=[LLMResponse("", usage=Usage(50, 0))])  # then the default answer
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "emptyretry@example.com")

    res = _chat(client, token)

    assert res.status_code == 200 and res.json()["answer"].startswith("The term")
    assert len(stubs["anthropic"].calls) == 2


def test_an_answer_that_stays_empty_is_an_error_not_a_blank_bubble(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs(anthropic=[LLMResponse(""), LLMResponse("")]))
    token = _user_with_upload(client, "emptyfail@example.com")

    res = _chat(client, token)

    assert res.status_code == 500 and res.json()["code"] == "error"


def test_no_valid_provider_is_reported_as_unavailable(client, monkeypatch) -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = set()
    stubs["openai"].served = set()
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "unavailable@example.com")

    res = _chat(client, token)

    assert res.status_code == 503 and res.json()["code"] == "unavailable"
    assert not stubs["groq"].calls


def test_an_abstention_is_flagged_and_carries_no_citations(client, monkeypatch) -> None:
    reply = LLMResponse("NOT IN CONTRACT\nNo non-compete clause.\nCITATIONS: whatever:1", usage=Usage(80, 15))
    _install(monkeypatch, make_stubs(anthropic=[reply]))
    token = _user_with_upload(client, "abstain@example.com")

    body = _chat(client, token, "What is the non-compete period?").json()

    assert body["abstained"] is True and body["citations"] == []
    assert body["answer"] == "No non-compete clause."


# --- cost controls -----------------------------------------------------------------------------------

def test_a_user_over_their_daily_token_budget_gets_a_budget_message_not_a_model_call(client, monkeypatch) -> None:
    stubs = make_stubs()
    limiter = UsageLimiter(100, 1000.0, db_path=_TEST_DIR / "auth.db")
    _install(monkeypatch, stubs, limiter=limiter)
    token = _user_with_upload(client, "overbudget@example.com")

    first = _chat(client, token)  # the stub answer uses 120 tokens, exceeding the 100 budget
    assert first.status_code == 200
    second = _chat(client, token)

    assert second.status_code == 429 and second.json()["code"] == "daily_budget"
    assert "usage limit" in second.json()["detail"]
    assert len(stubs["anthropic"].calls) == 1  # the second question never reached a model


def test_at_the_global_spend_cap_paid_requests_get_at_capacity(client, monkeypatch) -> None:
    stubs = make_stubs()
    limiter = UsageLimiter(10**9, 0.0, db_path=_TEST_DIR / "auth.db")  # cap already reached
    _install(monkeypatch, stubs, limiter=limiter)
    token = _user_with_upload(client, "capacity@example.com")

    res = _chat(client, token)

    assert res.status_code == 503 and res.json()["code"] == "at_capacity"
    assert res.headers["Retry-After"] == "300"
    assert all(not stub.calls for stub in stubs.values())


def test_the_global_spend_cap_does_not_block_free_sample_questions(client, monkeypatch) -> None:
    stubs = make_stubs()
    limiter = UsageLimiter(10**9, 0.0, db_path=_TEST_DIR / "auth.db")
    _install(monkeypatch, stubs, limiter=limiter)
    token = _user_with_sample(client, "capacity-sample@example.com")

    res = _chat(client, token)

    assert res.status_code == 200 and res.json()["provider"] == "groq"


def test_a_failed_request_does_not_burn_the_users_budget(client, monkeypatch) -> None:
    limiter = UsageLimiter(1000, 1000.0, db_path=_TEST_DIR / "auth.db")
    _install(monkeypatch, make_stubs(anthropic=[busy()] * 9, openai=[busy()] * 9), limiter=limiter)
    token = _user_with_upload(client, "noburn@example.com")
    user_id = client.post("/api/login", json={"email": "noburn@example.com", "password": "hunter22"}).json()["user_id"]

    for _ in range(3):
        assert _chat(client, token).status_code == 503

    assert limiter.snapshot(user_id)["user_tokens_used"] == 0


def test_successful_usage_is_recorded_in_the_database(client, monkeypatch) -> None:
    limiter = UsageLimiter(10**9, 1000.0, db_path=_TEST_DIR / "auth.db")
    _install(monkeypatch, make_stubs(), limiter=limiter)
    token = _user_with_upload(client, "recorded@example.com")
    user_id = client.post("/api/login", json={"email": "recorded@example.com", "password": "hunter22"}).json()["user_id"]

    spend_before = limiter.snapshot(user_id)["global_spend_usd"]  # other tests share this DB and its daily total

    _chat(client, token)

    snap = limiter.snapshot(user_id)
    assert snap["user_tokens_used"] == 120  # the default stub answer: 100 in + 20 out
    assert snap["global_spend_usd"] - spend_before == pytest.approx(100 / 1e6 * 3 + 20 / 1e6 * 15)  # anthropic test prices


# --- bounds ------------------------------------------------------------------------------------------

def test_an_overlong_question_is_rejected_with_a_readable_message(client, monkeypatch) -> None:
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _user_with_upload(client, "longq@example.com")

    res = _chat(client, token, "x" * (server.MAX_QUESTION_CHARS + 1))

    assert res.status_code == 422
    assert res.json()["code"] == "invalid_request"
    assert isinstance(res.json()["detail"], str) and "too long" in res.json()["detail"]  # not "[object Object]"
    assert all(not stub.calls for stub in stubs.values())


@pytest.mark.parametrize("top_k", [0, -1, 11, 10_000])
def test_top_k_outside_the_allowed_range_is_rejected(client, monkeypatch, top_k: int) -> None:
    _install(monkeypatch, make_stubs())
    token = _user_with_upload(client, f"topk{top_k}@example.com")

    res = _chat(client, token, top_k=top_k)

    assert res.status_code == 422 and res.json()["code"] == "invalid_request"


def test_the_maximum_allowed_question_and_top_k_are_accepted(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs())
    token = _user_with_upload(client, "maxok@example.com")

    res = _chat(client, token, "q" * server.MAX_QUESTION_CHARS, top_k=server.MAX_TOP_K)

    assert res.status_code == 200


def test_an_empty_question_is_rejected_readably(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs())
    token = _user_with_upload(client, "emptyq@example.com")

    res = _chat(client, token, "")

    assert res.status_code == 422 and isinstance(res.json()["detail"], str)


def test_a_model_that_hallucinates_a_tool_or_bad_arguments_does_not_500_the_request(client, monkeypatch) -> None:
    from providers.base import ToolCall

    bad_calls = LLMResponse("", [
        ToolCall("t1", "delete_everything", {}),
        ToolCall("t2", "search_again_with_different_query", {"query": "term", "top_k": "many"}),
        ToolCall("t3", "fetch_parent_section", {"chunk_id": None}),
    ], stop_reason="tool_use", usage=Usage(50, 10))
    _install(monkeypatch, make_stubs(anthropic=[bad_calls]))
    monkeypatch.setattr(server, "IS_PRODUCTION", False)  # the trace is only returned in development
    token = _user_with_upload(client, "badtool@example.com")

    res = _chat(client, token)

    assert res.status_code == 200, res.text
    assert [t["tool_name"] for t in res.json()["tool_trace"]] == ["delete_everything", "search_again_with_different_query", "fetch_parent_section"]


# --- ENV mode and the developer-only tool trace ------------------------------------------------------

@pytest.mark.parametrize("value, mode", [
    (None, "production"),            # missing
    ("", "production"),              # blank
    ("   ", "production"),
    ("prod", "production"),          # unknown
    ("staging", "production"),
    ("Development", "production"),   # exact match only
    ("development ", "production"),
    ("production", "production"),
    ("development", "development"),
])
def test_env_fails_safe_to_production_unless_exactly_development(value, mode) -> None:
    assert server._resolve_env_mode(value) == mode


def test_the_suite_runs_in_the_fail_safe_production_mode() -> None:
    assert server.IS_PRODUCTION is True


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_docs_are_404_in_production(client, path) -> None:
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_docs_are_served_in_development(client, monkeypatch, path) -> None:
    monkeypatch.setattr(server, "IS_PRODUCTION", False)

    assert client.get(path).status_code == 200


# --- uploads with no readable text (scanned PDFs) ----------------------------------------------------

def _blank_pdf() -> bytes:
    """A valid one-page PDF with no text layer: what text extraction sees in a scan."""
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _owner_files(token: str) -> list[str]:
    folder = server.DATA_DIR / auth.get_user_id_for_token(token)
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


@pytest.mark.parametrize("filename, content", [
    ("scan.pdf", _blank_pdf()),
    ("blank.txt", b"   \n\n\t  \n"),
])
def test_an_upload_with_no_readable_text_is_rejected_and_leaves_nothing_behind(client, filename, content) -> None:
    token = _signup(client, f"notext-{filename}@example.com")

    res = client.post("/api/upload", headers=_auth(token), files={"file": (filename, content, "application/octet-stream")})

    assert res.status_code == 422
    assert res.json() == {"detail": "No readable text found. Scanned PDFs aren't supported yet.", "code": "no_text"}
    assert _owner_files(token) == []  # neither the file nor a staging copy
    docs = client.get("/api/documents", headers=_auth(token)).json()
    assert docs["documents"] == [] and docs["total_chunks"] == 0


def _password_protected_pdf() -> bytes:
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("filename, content", [
    ("truncated.pdf", b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog"),
    ("locked.pdf", _password_protected_pdf()),
    ("fake.docx", b"this is not a zip archive"),
    ("latin1.txt", "Café contract terms".encode("latin-1")),
])
def test_an_unreadable_upload_is_a_422_that_leaves_nothing_behind(client, filename, content) -> None:
    token = _signup(client, f"unreadable-{filename}@example.com")

    res = client.post("/api/upload", headers=_auth(token), files={"file": (filename, content, "application/octet-stream")})

    assert res.status_code == 422
    assert res.json() == {"detail": server.UNREADABLE_FILE_MESSAGE, "code": "unreadable_file"}
    assert _owner_files(token) == []
    assert client.get("/api/documents", headers=_auth(token)).json()["documents"] == []


def test_an_unreadable_reupload_does_not_replace_the_readable_document_of_the_same_name(client) -> None:
    token = _signup(client, "unreadable-reupload@example.com")
    original = b"Section 1 Term\nThe term is one year."
    assert client.post("/api/upload", headers=_auth(token), files={"file": ("terms.txt", original, "text/plain")}).status_code == 200

    res = client.post("/api/upload", headers=_auth(token), files={"file": ("terms.txt", "Café".encode("latin-1"), "text/plain")})

    assert res.status_code == 422 and res.json()["code"] == "unreadable_file"
    assert (server.DATA_DIR / auth.get_user_id_for_token(token) / "terms.txt").read_bytes() == original
    assert [d["source"] for d in client.get("/api/documents", headers=_auth(token)).json()["documents"]] == ["terms.txt"]


def test_a_scanned_reupload_does_not_replace_the_readable_document_of_the_same_name(client) -> None:
    token = _signup(client, "notext-reupload@example.com")
    original = b"Section 1 Term\nThe term is one year."
    assert client.post("/api/upload", headers=_auth(token), files={"file": ("lease.txt", original, "text/plain")}).status_code == 200

    res = client.post("/api/upload", headers=_auth(token), files={"file": ("lease.txt", b"  \n ", "text/plain")})

    assert res.status_code == 422 and res.json()["code"] == "no_text"
    assert _owner_files(token) == ["lease.txt"]
    assert (server.DATA_DIR / auth.get_user_id_for_token(token) / "lease.txt").read_bytes() == original
    docs = client.get("/api/documents", headers=_auth(token)).json()["documents"]
    assert [d["source"] for d in docs] == ["lease.txt"]


# --- unhandled errors ---------------------------------------------------------------------------------

def test_an_unhandled_error_is_a_json_500_with_the_security_headers(monkeypatch) -> None:
    token = _signup(TestClient(server.app), "boom@example.com")

    def explode(_owner):
        raise RuntimeError("internal detail that must not leak")

    monkeypatch.setattr(server.ingestor, "list_indexed_documents", explode)
    res = TestClient(server.app, raise_server_exceptions=False).get("/api/documents", headers=_auth(token))

    assert res.status_code == 500
    assert res.json() == {"detail": "Something went wrong. Please try again.", "code": "error"}
    assert "internal detail" not in res.text
    assert res.headers.get("content-security-policy") == server.CONTENT_SECURITY_POLICY
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("referrer-policy") == "no-referrer"


# --- client config ------------------------------------------------------------------------------------

def test_client_config_requires_auth(client) -> None:
    assert client.get("/api/config").status_code == 401


def test_the_chat_timeout_is_the_deadline_plus_the_slowest_provider_call_plus_a_margin(client, monkeypatch) -> None:
    registry = make_registry(make_stubs(), env={**BASE_ENV, "PROVIDER_TIMEOUT_SECONDS": "20", "OPENAI_TIMEOUT_SECONDS": "41.5"})
    monkeypatch.setattr(server, "registry", registry)
    token = _signup(client, "config@example.com")

    body = client.get("/api/config", headers=_auth(token)).json()

    assert registry.max_call_timeout_seconds() == 41.5
    expected = math.ceil(server.DEFAULT_DEADLINE_SECONDS + 41.5 + server.CHAT_TIMEOUT_MARGIN_SECONDS)
    assert body == {"chat_timeout_seconds": expected, "max_question_chars": server.MAX_QUESTION_CHARS}


# --- security headers and the CSP -------------------------------------------------------------------

EXPECTED_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data: blob:; worker-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


def _responses_of_every_kind(client, email: str) -> dict:
    token = _signup(client, email)
    return {
        "html page": client.get("/"),
        "static js": client.get("/static/app.js"),
        "vendored pdf.js": client.get("/static/vendor/pdfjs/pdf.min.js"),
        "font": client.get("/static/vendor/fonts/inter-latin-400-normal.woff2"),
        "api json": client.get("/api/documents", headers=_auth(token)),
        "public health": client.get("/api/health"),
        "api 401": client.get("/api/documents"),
        "api 422": _chat(client, token, ""),
        "missing static 404": client.get("/static/nope.js"),
        "hidden docs 404": client.get("/docs"),
    }


def test_every_response_carries_the_enforced_csp_and_security_headers(client) -> None:
    for kind, res in _responses_of_every_kind(client, "headers@example.com").items():
        assert res.headers.get("content-security-policy") == EXPECTED_CSP, kind
        assert "content-security-policy-report-only" not in res.headers, kind
        assert res.headers.get("x-content-type-options") == "nosniff", kind
        assert res.headers.get("referrer-policy") == "no-referrer", kind


@pytest.mark.parametrize("path, content_type", [
    ("/static/app.js", "text/javascript"),
    ("/static/vendor/pdfjs/pdf.min.js", "text/javascript"),
    ("/static/vendor/pdfjs/pdf.worker.min.js", "text/javascript"),
    ("/static/style.css", "text/css"),
    ("/static/vendor/fonts/inter-latin-400-normal.woff2", "font/woff2"),
    ("/static/vendor/fonts/fira-code-latin-ext-600-normal.woff2", "font/woff2"),
])
def test_static_assets_are_served_with_types_that_survive_nosniff(client, path, content_type) -> None:
    res = client.get(path)

    assert res.status_code == 200
    assert res.headers["content-type"].split(";")[0] == content_type


def test_the_csp_never_allows_inline_code_eval_or_other_origins() -> None:
    assert server.CONTENT_SECURITY_POLICY == EXPECTED_CSP
    for loosening in ("unsafe-inline", "unsafe-eval", "unsafe-hashes", "http:", "https:", "*"):
        assert loosening not in server.CONTENT_SECURITY_POLICY, loosening


def test_report_only_mode_sends_the_same_policy_under_the_report_only_header(client, monkeypatch) -> None:
    monkeypatch.setattr(server, "CSP_REPORT_ONLY", True)

    for kind, res in _responses_of_every_kind(client, "headers-ro@example.com").items():
        assert res.headers.get("content-security-policy-report-only") == EXPECTED_CSP, kind
        assert "content-security-policy" not in res.headers, kind
        assert res.headers.get("x-content-type-options") == "nosniff", kind


@pytest.mark.parametrize("value, report_only", [
    (None, False), ("", False), ("false", False), ("no", False), ("1", False),  # fail toward enforcing
    ("true", True), ("TRUE", True), (" true ", True),
])
def test_csp_report_only_is_opt_in(value, report_only) -> None:
    assert server._csp_report_only(value) is report_only


def test_the_suite_runs_with_the_csp_enforced() -> None:
    assert server.CSP_REPORT_ONLY is False


HOSTILE_ARGUMENT = '<img src=x onerror="alert(1)">'


def _one_tool_call_then_answer() -> dict:
    from providers.base import ToolCall

    call = LLMResponse("", [ToolCall("t1", "search_again_with_different_query", {"query": HOSTILE_ARGUMENT})],
                       stop_reason="tool_use", usage=Usage(50, 10))
    return make_stubs(anthropic=[call])


def test_the_tool_trace_is_returned_outside_production(client, monkeypatch) -> None:
    monkeypatch.setattr(server, "IS_PRODUCTION", False)
    _install(monkeypatch, _one_tool_call_then_answer())
    token = _user_with_upload(client, "trace-dev@example.com")

    res = _chat(client, token)

    assert res.status_code == 200, res.text
    assert [t["tool_name"] for t in res.json()["tool_trace"]] == ["search_again_with_different_query"]


def test_production_omits_the_tool_trace_but_the_log_still_records_the_tool_calls(client, monkeypatch) -> None:
    monkeypatch.setattr(server, "IS_PRODUCTION", True)
    _install(monkeypatch, _one_tool_call_then_answer())
    token = _user_with_upload(client, "trace-prod@example.com")

    res = _chat(client, token)

    assert res.status_code == 200, res.text
    body = res.json()
    assert "tool_trace" not in body
    assert body["answer"] == "The term is one year." and body["iterations"] == 2
    assert "onerror" not in res.text  # model-chosen tool arguments never reach the browser
    decisions = [r for r in _log_records() if r["event"] == "decision"]
    assert decisions[0]["tool_names"] == ["search_again_with_different_query"]


def test_production_omits_the_tool_trace_when_nothing_is_indexed(client, monkeypatch) -> None:
    monkeypatch.setattr(server, "IS_PRODUCTION", True)
    token = _signup(client, "trace-empty@example.com")

    body = _chat(client, token).json()

    assert body["code"] == "no_documents" and "tool_trace" not in body


# --- logging ----------------------------------------------------------------------------------------

def test_the_request_log_has_owner_provider_model_tokens_cost_and_latency_but_no_question(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs())
    token = _user_with_upload(client, "logged@example.com")
    user_id = client.post("/api/login", json={"email": "logged@example.com", "password": "hunter22"}).json()["user_id"]

    res = _chat(client, token, SECRET_QUESTION)

    assert res.status_code == 200
    raw = LOG_PATH.read_text()
    assert "Acme" not in raw and "Falcon" not in raw and SECRET_QUESTION not in raw
    record = [r for r in _log_records() if r["event"] == "request"][-1]
    assert record["owner"] == user_id and record["status"] == "ok" and record["data_class"] == "user"
    assert (record["provider"], record["model"]) == ("anthropic", "claude-test")
    assert (record["input_tokens"], record["output_tokens"]) == (100, 20)
    assert record["est_cost_usd"] == pytest.approx(100 / 1e6 * 3 + 20 / 1e6 * 15)
    assert record["latency_ms"] >= 0 and record["provider_calls"] == 1 and record["failover"] is False


def test_failed_requests_are_logged_with_their_outcome(client, monkeypatch) -> None:
    _install(monkeypatch, make_stubs(anthropic=[busy()] * 9, openai=[busy()] * 9))
    token = _user_with_upload(client, "logfail@example.com")

    _chat(client, token)

    record = [r for r in _log_records() if r["event"] == "request"][-1]
    assert record["status"] == "busy" and record["provider_calls"] == 0


# --- health: public liveness vs authenticated detail -------------------------------------------------

PROVIDER_IDS = ("anthropic", "openai", "groq", "nvidia", "cerebras")
MODEL_IDS = ("claude-test", "gpt-test", "groq-test", "nvidia-test", "cerebras-test")
KEYS = ("k-anthropic", "k-openai", "k-groq", "k-nvidia", "k-cerebras")


def _all_free_down(stubs) -> None:
    stubs["groq"].probe_error = failure("billing", 402, "Payment required")
    stubs["nvidia"].served = set()
    stubs["cerebras"].probe_error = busy(503, "Service temporarily overloaded")


def test_public_health_is_ok_and_minimal_when_everything_works(client) -> None:
    res = client.get("/api/health")

    assert res.status_code == 200
    assert res.json() == {"status": "ok", "checks": {"database": "ok", "chroma": "ok", "embedder": "ok"}}


def test_public_health_stays_200_degraded_when_all_free_providers_are_down(client, monkeypatch) -> None:
    stubs = make_stubs()
    _all_free_down(stubs)
    _install(monkeypatch, stubs)

    res = client.get("/api/health")

    assert res.status_code == 200
    assert res.json()["status"] == "degraded"


def test_public_health_stays_200_degraded_when_no_paid_provider_validates(client, monkeypatch) -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = set()
    stubs["openai"].served = set()  # the free providers are fine, but uploads can't be served
    _install(monkeypatch, stubs)

    res = client.get("/api/health")

    assert res.status_code == 200 and res.json()["status"] == "degraded"


def test_public_health_is_ok_with_one_valid_paid_provider(client, monkeypatch) -> None:
    stubs = make_stubs()
    stubs["openai"].served = set()  # only the fallback is broken
    _install(monkeypatch, stubs)

    res = client.get("/api/health")

    assert res.status_code == 200 and res.json()["status"] == "ok"


@pytest.mark.parametrize("scenario", ["all_ok", "failures_with_upstream_bodies", "everything_down"])
def test_public_health_never_leaks_provider_names_reasons_models_or_keys(client, monkeypatch, scenario) -> None:
    stubs = make_stubs()
    if scenario != "all_ok":
        stubs["openai"].list_error = failure("auth", 401, "Incorrect API key provided: sk-proj-abcdef123456 UPSTREAM-BODY-MARKER")
        stubs["cerebras"].probe_error = failure("billing", 402, "UPSTREAM-BODY-MARKER payment required")
    if scenario == "everything_down":
        _all_free_down(stubs)
        stubs["anthropic"].served = set()
    _install(monkeypatch, stubs)

    res = client.get("/api/health")
    text = res.text.lower()

    assert set(res.json()) == {"status", "checks"}
    assert set(res.json()["checks"]) == {"database", "chroma", "embedder"}
    for word in (*PROVIDER_IDS, *MODEL_IDS, *KEYS, "provider", "reason", "billing", "upstream-body-marker", "sk-proj"):
        assert word not in text, word


@pytest.mark.parametrize("break_it,check", [
    ("embedder", "embedder"),
    ("chroma", "chroma"),
    ("database", "database"),
])
def test_public_health_is_503_only_when_a_local_dependency_is_broken(client, monkeypatch, break_it, check) -> None:
    if break_it == "embedder":
        _real_embed_path(monkeypatch, None)
    elif break_it == "chroma":
        class BrokenCollection:
            def count(self):
                raise RuntimeError("chroma is down")
        monkeypatch.setattr(server.ingestor, "collection", BrokenCollection())
    else:
        def broken():
            raise RuntimeError("db is down")
        monkeypatch.setattr(server.auth, "_connect", broken)

    res = client.get("/api/health")

    assert res.status_code == 503
    assert res.json()["status"] == "unhealthy" and res.json()["checks"][check] == "fail"


def test_a_broken_local_dependency_wins_over_provider_trouble(client, monkeypatch) -> None:
    stubs = make_stubs()
    _all_free_down(stubs)
    _install(monkeypatch, stubs)
    _real_embed_path(monkeypatch, None)

    res = client.get("/api/health")

    assert res.status_code == 503 and res.json()["status"] == "unhealthy"


def test_health_detail_requires_auth(client) -> None:
    assert client.get("/api/health/detail").status_code == 401
    assert client.get("/api/health/detail", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_health_detail_shows_every_check_and_each_providers_state_and_reason(client, monkeypatch) -> None:
    stubs = make_stubs()
    stubs["cerebras"].probe_error = failure("billing", 402, '{"message":"Payment required to access this resource. Visit your billing tab."}')
    stubs["nvidia"].probe_error = busy(503, "Service temporarily overloaded")
    stubs["openai"].list_error = failure("auth", 401, "Incorrect API key provided: sk-proj-abcdef123456")
    _install(monkeypatch, stubs)
    token = _signup(client, "detail@example.com")

    res = client.get("/api/health/detail", headers=_auth(token))

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"  # groq still serves the sample and anthropic serves uploads
    assert body["checks"] == {
        "database": "ok", "chroma": "ok", "embedder": "ok", "sample_provider": "ok", "paid_provider": "ok",
    }
    providers = {p["id"]: p for p in body["providers"]}
    assert (providers["anthropic"]["role"], providers["anthropic"]["tier"], providers["anthropic"]["state"]) == ("primary", "paid", "ok")
    assert providers["cerebras"]["state"] == "disabled"
    assert providers["cerebras"]["reason"] == "billing / payment required (HTTP 402) during probe; disabled until restart"
    assert providers["nvidia"]["state"] == "retrying"
    assert providers["nvidia"]["reason"].startswith("temporarily unavailable (HTTP 503) during probe; next probe in ")
    assert providers["openai"]["state"] == "disabled" and "authentication rejected (HTTP 401)" in providers["openai"]["reason"]


def test_health_detail_reports_degraded_with_the_failing_provider_check(client, monkeypatch) -> None:
    stubs = make_stubs()
    _all_free_down(stubs)
    _install(monkeypatch, stubs)
    token = _signup(client, "detail-degraded@example.com")

    body = client.get("/api/health/detail", headers=_auth(token)).json()

    assert body["status"] == "degraded"
    assert body["checks"]["sample_provider"] == "fail" and body["checks"]["paid_provider"] == "ok"


def test_health_detail_never_exposes_upstream_bodies_model_ids_or_keys(client, monkeypatch) -> None:
    stubs = make_stubs()
    stubs["openai"].list_error = failure("auth", 401, "Incorrect API key provided: sk-proj-abcdef123456. UPSTREAM-BODY-MARKER")
    stubs["cerebras"].probe_error = failure("billing", 402, "UPSTREAM-BODY-MARKER payment required")
    _install(monkeypatch, stubs)
    token = _signup(client, "detail-secrets@example.com")

    text = client.get("/api/health/detail", headers=_auth(token)).text

    assert "UPSTREAM-BODY-MARKER" not in text and "sk-proj" not in text
    for secret in (*MODEL_IDS, *KEYS):
        assert secret not in text


# --- startup logging -----------------------------------------------------------------------------------

def test_startup_config_is_logged_with_the_effective_values_and_no_keys(monkeypatch, caplog) -> None:
    from providers.registry import load_routing_config

    env = {**BASE_ENV, "FALLBACK_PROVIDER": "", "GLOBAL_DAILY_SPEND_CAP_USD": "0.65", "USER_DAILY_TOKEN_BUDGET": "100000"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(server, "routing_config", load_routing_config(env))
    monkeypatch.setattr(server, "usage_limiter", UsageLimiter.from_env(env))

    with caplog.at_level(logging.INFO, logger="legalllms"):
        server._log_startup_config()

    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("startup config:")]
    for expected in ("env=production", "csp=enforced", "primary=anthropic", "fallback=-", "sample_providers=groq,nvidia,cerebras",
                     "anthropic=claude-test", "anthropic=3/15", "global_daily_spend_cap_usd=0.65",
                     "user_daily_token_budget=100000"):
        assert expected in line, expected
    for key in KEYS:
        assert key not in line


def test_startup_config_logs_development_mode_when_enabled(monkeypatch, caplog) -> None:
    monkeypatch.setattr(server, "IS_PRODUCTION", False)

    with caplog.at_level(logging.INFO, logger="legalllms"):
        server._log_startup_config()

    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("startup config:")]
    assert line.startswith("startup config: env=development ")


def test_uploads_unavailable_is_logged_once_at_startup_when_no_paid_provider_validates(caplog) -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = set()
    stubs["openai"].list_error = failure("auth", 401, "bad key")

    with caplog.at_level(logging.WARNING, logger="legalllms.providers"):
        make_registry(stubs)

    lines = [r for r in caplog.records if "UPLOADS UNAVAILABLE" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in lines] == [(logging.ERROR, "UPLOADS UNAVAILABLE: no paid provider")]


def test_uploads_unavailable_is_not_logged_when_a_paid_provider_validates(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="legalllms.providers"):
        make_registry(make_stubs())

    assert not [r for r in caplog.records if "UPLOADS UNAVAILABLE" in r.getMessage()]


def test_providers_endpoint_requires_auth(client) -> None:
    assert client.get("/api/providers").status_code == 401
    assert client.get("/api/providers", headers=_auth("garbage")).status_code == 401


def test_providers_endpoint_lists_only_the_paid_routes(client) -> None:
    token = _signup(client, "providers@example.com")

    res = client.get("/api/providers", headers=_auth(token))

    assert res.status_code == 200
    ids = {p["id"]: p["role"] for p in res.json()["providers"]}
    assert ids == {"anthropic": "primary", "openai": "fallback"}
    assert "groq" not in ids and "nvidia" not in ids


# --- sample-only flag + the confidentiality notice ---------------------------------------------------

def test_the_documents_endpoints_report_whether_the_user_is_sample_only(client) -> None:
    token = _signup(client, "flag@example.com")
    assert client.get("/api/documents", headers=_auth(token)).json()["sample_only"] is False  # nothing indexed

    sample = client.post("/api/sample-contract", headers=_auth(token)).json()
    assert sample["sample_only"] is True
    assert client.get("/api/documents", headers=_auth(token)).json()["sample_only"] is True

    upload = client.post("/api/upload", headers=_auth(token), files={"file": ("nda.txt", b"Section 1 Secret\nConfidential.", "text/plain")})
    assert upload.json()["sample_only"] is False  # a real document is indexed now
    assert client.get("/api/documents", headers=_auth(token)).json()["sample_only"] is False


def test_a_user_file_named_like_the_sample_is_not_reported_as_sample_only(client) -> None:
    token = _signup(client, "flag-spoof@example.com")

    upload = client.post("/api/upload", headers=_auth(token), files={"file": ("service_agreement.txt", b"Section 1 Mine\nMy deal.", "text/plain")})

    assert upload.json()["sample_only"] is False  # decided by the server-set flag, not the filename


def test_the_sample_only_flag_matches_the_routing_class(client, monkeypatch) -> None:
    """The notice ("free third-party providers") must show exactly when questions go to free providers."""
    stubs = make_stubs()
    _install(monkeypatch, stubs)
    token = _user_with_sample(client, "flag-routing@example.com")
    assert client.get("/api/documents", headers=_auth(token)).json()["sample_only"] is True
    assert _chat(client, token).json()["provider"] == "groq"

    client.post("/api/upload", headers=_auth(token), files={"file": ("nda.txt", b"Section 1 Secret\nConfidential.", "text/plain")})
    assert client.get("/api/documents", headers=_auth(token)).json()["sample_only"] is False
    assert _chat(client, token).json()["provider"] == "anthropic"


STATIC = Path(server.__file__).parent / "static"


def test_the_sample_notice_is_in_the_page_above_the_chat_input_and_hidden_by_default() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    start = html.index('id="sampleNotice"')
    tag_start = html.rfind("<", 0, start)
    tag = html[tag_start: html.index(">", start)]
    assert "hidden" in tag  # not shown until the server says the user is sample-only
    assert "free third-party AI providers" in html and "don't enter confidential information" in html
    assert html.index('id="sampleNotice"') < html.index('id="chatForm"')  # above the input


def test_the_frontend_drives_the_notice_from_the_servers_sample_only_flag() -> None:
    js = (STATIC / "app.js").read_text(encoding="utf-8")

    assert "sampleNotice.hidden = !sampleOnly" in js
    # On load, and after an upload or loading the sample.
    assert len(re.findall(r"setSampleNotice\((res\.)?data\.sample_only\)", js)) == 2


def test_startup_warns_when_the_spend_cap_fallback_is_in_use(monkeypatch, caplog) -> None:
    monkeypatch.setattr(server, "usage_limiter", UsageLimiter.from_env({}))  # GLOBAL_DAILY_SPEND_CAP_USD missing

    with caplog.at_level(logging.INFO, logger="legalllms"):
        server._log_startup_config()

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "GLOBAL_DAILY_SPEND_CAP_USD is missing or invalid" in warnings[0].getMessage()
    assert "$1.00/day" in warnings[0].getMessage()


def test_startup_does_not_warn_when_the_spend_cap_is_set(monkeypatch, caplog) -> None:
    monkeypatch.setattr(server, "usage_limiter", UsageLimiter.from_env({"GLOBAL_DAILY_SPEND_CAP_USD": "0.65"}))

    with caplog.at_level(logging.INFO, logger="legalllms"):
        server._log_startup_config()

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --- client IP behind a proxy (TRUST_PROXY) ------------------------------------------------------------

def _signup_from(client, n: int, xff: str):
    return client.post("/api/signup", headers={"X-Forwarded-For": xff},
                       json={"email": f"xff-{n}-{abs(hash(xff))}@example.com", "password": "hunter22"})


def test_without_trust_proxy_a_spoofed_x_forwarded_for_is_ignored(client, monkeypatch) -> None:
    monkeypatch.setattr(server, "TRUST_PROXY", False)
    monkeypatch.setattr(server, "SIGNUP_ATTEMPT_LIMIT", 3)

    codes = [_signup_from(client, n, f"203.0.113.{n}").status_code for n in range(4)]

    assert codes == [200, 200, 200, 429]  # one bucket (the TCP peer) whatever the header says


def test_with_trust_proxy_each_client_ip_gets_its_own_bucket(client, monkeypatch) -> None:
    monkeypatch.setattr(server, "TRUST_PROXY", True)
    monkeypatch.setattr(server, "SIGNUP_ATTEMPT_LIMIT", 2)

    first = [_signup_from(client, n, "198.51.100.7").status_code for n in range(3)]
    second = [_signup_from(client, n + 10, "198.51.100.8").status_code for n in range(2)]

    assert first == [200, 200, 429] and second == [200, 200]


def test_with_trust_proxy_only_the_hop_the_proxy_appended_counts(client, monkeypatch) -> None:
    """Render appends the connecting IP; whatever the client put before it is forgeable."""
    monkeypatch.setattr(server, "TRUST_PROXY", True)
    monkeypatch.setattr(server, "SIGNUP_ATTEMPT_LIMIT", 2)

    codes = [_signup_from(client, n, f"10.0.0.{n}, 192.0.2.44").status_code for n in range(3)]

    assert codes == [200, 200, 429]


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("0", False), ("false", False),
                                       ("1", True), ("true", True), ("yes", True)])
def test_trust_proxy_is_off_unless_explicitly_set(value, on) -> None:
    assert server._env_flag(value) is on


# --- the local embedder is the only embedder -----------------------------------------------------------

class _FailingEmbedder:
    def encode(self, texts, convert_to_numpy=True):
        raise RuntimeError("model crashed (simulated)")


@pytest.fixture
def no_network(monkeypatch):
    """Fails on any outbound HTTP request or socket connect, with cloud-embedding keys
    present, so a fallback (had one survived) would have tried."""
    import socket

    import requests

    attempts = []
    real_connect = socket.socket.connect

    def refuse(*args, **kwargs):
        attempts.append(args[:2])
        raise AssertionError("network call attempted")

    def connect_loopback_only(sock, address):
        # asyncio's self-pipe on Windows (used by TestClient) connects over loopback.
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1", "localhost"):
            return real_connect(sock, address)
        return refuse(sock, address)

    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setattr(socket.socket, "connect", connect_loopback_only)
    for name in ("HF_TOKEN", "HF_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "test-key-not-real")
    return attempts


def _assert_embedder_unavailable(res) -> None:
    assert res.status_code == 503, res.text
    assert res.json() == {"detail": server.EMBEDDER_UNAVAILABLE_MESSAGE, "code": "embedder_unavailable"}
    assert res.headers.get("retry-after") == "60"


@pytest.mark.parametrize("embedder", [None, _FailingEmbedder()], ids=["not loaded", "encode fails"])
def test_upload_is_503_embedder_unavailable_and_leaves_no_file(client, no_network, monkeypatch, embedder) -> None:
    token = _signup(client, f"embed-up-{embedder is None}@example.com")
    _real_embed_path(monkeypatch, embedder)

    res = client.post("/api/upload", headers=_auth(token), files={"file": ("new.txt", b"Section 1 Term\nOne year.", "text/plain")})

    _assert_embedder_unavailable(res)
    assert _owner_files(token) == []
    assert no_network == []


def test_chat_is_503_embedder_unavailable_with_no_network_call(client, no_network, monkeypatch) -> None:
    token = _user_with_upload(client, "embed-chat@example.com")  # indexed while the embedder worked
    _real_embed_path(monkeypatch, _FailingEmbedder())

    res = _chat(client, token)

    _assert_embedder_unavailable(res)
    assert no_network == []
    record = [r for r in _log_records() if r["event"] == "request"][-1]
    assert record["status"] == "embedder_unavailable"


def test_the_sample_contract_is_503_embedder_unavailable(client, no_network, monkeypatch) -> None:
    token = _signup(client, "embed-sample@example.com")
    _real_embed_path(monkeypatch, _FailingEmbedder())

    _assert_embedder_unavailable(client.post("/api/sample-contract", headers=_auth(token)))
    assert no_network == []


def test_health_reports_an_embedder_that_loads_but_cannot_embed(client, no_network, monkeypatch) -> None:
    _real_embed_path(monkeypatch, _FailingEmbedder())

    res = client.get("/api/health")

    assert res.status_code == 503 and res.json()["checks"]["embedder"] == "fail"
    assert no_network == []
