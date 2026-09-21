from __future__ import annotations

import os
import tempfile
from pathlib import Path

# server.py reads DATA_FOLDER/CHROMA_PERSIST_DIR/AUTH_DB_PATH once, at import
# time, to build its module-level `ingestor`/`DATA_DIR` globals — so these
# must point at a throwaway directory *before* `import server` runs, rather
# than via a per-test monkeypatch fixture. load_dotenv() (also called at
# server.py import time) never overrides variables already present in
# os.environ, so setting these first also keeps the real local .env's values
# from leaking into the test process.
_TEST_DIR = Path(tempfile.mkdtemp(prefix="legalllms_server_test_"))
os.environ["DATA_FOLDER"] = str(_TEST_DIR / "data")
os.environ["CHROMA_PERSIST_DIR"] = str(_TEST_DIR / "chroma_db")
os.environ["AUTH_DB_PATH"] = str(_TEST_DIR / "auth.db")
os.environ["PUBLIC_PROVIDERS_ONLY"] = "true"

import pytest
from fastapi.testclient import TestClient

import auth
import server

# auth.py only runs init_db() once, at its own first import anywhere in the
# test session — which may have already happened (with a different
# AUTH_DB_PATH) before this file's env vars took effect. Explicitly
# (re-)initialize the schema against *this* AUTH_DB_PATH so the tables
# actually exist in the tmp DB file these tests point at.
auth.init_db()


@pytest.fixture(autouse=True)
def _isolated_server_state(monkeypatch):
    """Every test starts with a clean rate-limit/quota state and a fast,
    network-free embedder (mirrors the pattern already used in
    tests/test_embed_store.py's owner-isolation test)."""
    server._auth_attempts.clear()
    server._chat_counts.clear()
    monkeypatch.setattr(
        server.ingestor, "_embed_texts", lambda texts: [server.ingestor._hash_embedding(t) for t in texts]
    )


@pytest.fixture
def client():
    return TestClient(server.app)


def _signup(client: TestClient, email: str, password: str = "hunter22") -> str:
    res = client.post("/api/signup", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["token"]


def test_signup_login_logout_flow(client: TestClient) -> None:
    _signup(client, "flow@example.com")

    res = client.post("/api/login", json={"email": "flow@example.com", "password": "hunter22"})
    assert res.status_code == 200
    token = res.json()["token"]

    res = client.get("/api/documents", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200

    res = client.post("/api/logout", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200

    # The token was deleted server-side by /api/logout, so it's now invalid.
    res = client.get("/api/documents", headers={"Authorization": f"Bearer {token}"})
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


def test_public_providers_only_hides_paid_and_local_only_providers(client: TestClient) -> None:
    res = client.get("/api/providers")
    assert res.status_code == 200
    provider_ids = {p["id"] for p in res.json()["providers"]}
    assert "anthropic" not in provider_ids
    assert "ollama" not in provider_ids
    assert "groq" in provider_ids


def test_chat_rejects_a_non_free_provider_when_gated(client: TestClient) -> None:
    token = _signup(client, "gated@example.com")

    res = client.post(
        "/api/chat",
        json={"question": "What is the payment term?", "provider": "anthropic"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert res.status_code == 400
    assert "public pilot" in res.json()["detail"]


def test_sample_contract_ingests_into_the_caller_owner_only(client: TestClient) -> None:
    alice_token = _signup(client, "alice-sample@example.com")
    bob_token = _signup(client, "bob-sample@example.com")

    res = client.post("/api/sample-contract", headers={"Authorization": f"Bearer {alice_token}"})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["filename"] == "service_agreement.txt"
    assert data["indexed_chunks"] > 0

    alice_docs = client.get("/api/documents", headers={"Authorization": f"Bearer {alice_token}"}).json()
    assert any(d["source"] == "service_agreement.txt" for d in alice_docs["documents"])

    # Fully opt-in and owner-scoped: Bob doesn't get Alice's sample contract
    # just because she loaded it.
    bob_docs = client.get("/api/documents", headers={"Authorization": f"Bearer {bob_token}"}).json()
    assert bob_docs["documents"] == []
