from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

import auth


@pytest.fixture(autouse=True)
def _isolated_auth_db(tmp_path, monkeypatch):
    """Every test gets its own throwaway SQLite file instead of touching the
    real ./auth.db, and starts from a clean, freshly-migrated schema."""
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth_test.db"))
    auth.init_db()


def test_signup_creates_a_user_and_a_working_token() -> None:
    user_id, token = auth.create_user("alice@example.com", "hunter22")

    assert user_id
    assert token
    assert auth.get_user_id_for_token(token) == user_id


def test_signup_with_duplicate_email_fails() -> None:
    auth.create_user("alice@example.com", "hunter22")

    with pytest.raises(auth.AuthError):
        auth.create_user("alice@example.com", "different-password")


def test_signup_rejects_a_short_password() -> None:
    with pytest.raises(auth.AuthError):
        auth.create_user("alice@example.com", "short")


def test_signup_rejects_an_invalid_email() -> None:
    with pytest.raises(auth.AuthError):
        auth.create_user("not-an-email", "hunter22")


def test_login_with_correct_credentials_resolves_to_the_same_user() -> None:
    user_id, _ = auth.create_user("alice@example.com", "hunter22")

    logged_in_user_id, token = auth.authenticate("alice@example.com", "hunter22")

    assert logged_in_user_id == user_id
    assert auth.get_user_id_for_token(token) == user_id


def test_login_with_wrong_password_fails() -> None:
    auth.create_user("alice@example.com", "hunter22")

    with pytest.raises(auth.AuthError):
        auth.authenticate("alice@example.com", "wrong-password")


def test_login_with_unknown_email_fails() -> None:
    with pytest.raises(auth.AuthError):
        auth.authenticate("nobody@example.com", "hunter22")


def test_get_current_user_rejects_a_missing_authorization_header() -> None:
    with pytest.raises(HTTPException) as exc_info:
        auth.get_current_user(authorization=None)
    assert exc_info.value.status_code == 401


def test_get_current_user_rejects_a_malformed_header() -> None:
    with pytest.raises(HTTPException) as exc_info:
        auth.get_current_user(authorization="not-a-bearer-token")
    assert exc_info.value.status_code == 401


def test_get_current_user_rejects_an_unknown_token() -> None:
    with pytest.raises(HTTPException) as exc_info:
        auth.get_current_user(authorization="Bearer garbage-token-value")
    assert exc_info.value.status_code == 401


def test_get_current_user_accepts_a_valid_token() -> None:
    user_id, token = auth.create_user("alice@example.com", "hunter22")

    resolved = auth.get_current_user(authorization=f"Bearer {token}")

    assert resolved == user_id


def test_session_older_than_ttl_is_rejected_and_deleted() -> None:
    user_id, token = auth.create_user("alice@example.com", "hunter22")

    expired_created_at = (datetime.now(timezone.utc) - timedelta(days=auth.SESSION_TTL_DAYS + 1)).isoformat()
    with closing(auth._connect()) as conn:
        conn.execute("UPDATE sessions SET created_at = ? WHERE token = ?", (expired_created_at, token))
        conn.commit()

    assert auth.get_user_id_for_token(token) is None

    # Delete-on-read: an expired session's row is removed, not just ignored.
    with closing(auth._connect()) as conn:
        row = conn.execute("SELECT 1 FROM sessions WHERE token = ?", (token,)).fetchone()
    assert row is None


def test_session_within_ttl_is_still_accepted() -> None:
    user_id, token = auth.create_user("bob@example.com", "hunter22")

    assert auth.get_user_id_for_token(token) == user_id


def test_delete_session_invalidates_the_token() -> None:
    user_id, token = auth.create_user("carol@example.com", "hunter22")
    assert auth.get_user_id_for_token(token) == user_id

    auth.delete_session(token)

    assert auth.get_user_id_for_token(token) is None
