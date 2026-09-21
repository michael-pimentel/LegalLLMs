from __future__ import annotations

import os
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bcrypt
from fastapi import Header, HTTPException, status

# How long a bearer token stays valid after it's issued. Checked lazily on
# read (delete-on-read) rather than via a background sweep — no cron job
# needed for pilot scale.
SESSION_TTL_DAYS = int(os.getenv("SESSION_TTL_DAYS", "30"))


class AuthError(Exception):
    pass


def _db_path() -> Path:
    return Path(os.getenv("AUTH_DB_PATH", "./auth.db"))


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with closing(_connect()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(user_id),
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_user(email: str, password: str) -> tuple[str, str]:
    """Create a user and an initial session. Returns (user_id, token)."""
    email = email.strip().lower()
    if not email or "@" not in email:
        raise AuthError("A valid email is required")
    if not password or len(password) < 8:
        raise AuthError("Password must be at least 8 characters")

    user_id = uuid.uuid4().hex
    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

    with closing(_connect()) as conn:
        try:
            conn.execute(
                "INSERT INTO users (user_id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user_id, email, password_hash, _now()),
            )
        except sqlite3.IntegrityError:
            raise AuthError("An account with that email already exists") from None

        token = _create_session(conn, user_id)
        conn.commit()

    return user_id, token


def authenticate(email: str, password: str) -> tuple[str, str]:
    """Verify credentials and start a new session. Returns (user_id, token)."""
    email = email.strip().lower()

    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT user_id, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
        if row is None:
            raise AuthError("Invalid email or password")

        user_id, password_hash = row
        if not bcrypt.checkpw(password.encode("utf-8"), password_hash):
            raise AuthError("Invalid email or password")

        token = _create_session(conn, user_id)
        conn.commit()

    return user_id, token


def _create_session(conn: sqlite3.Connection, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
        (token, user_id, _now()),
    )
    return token


def get_user_id_for_token(token: str) -> str | None:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT user_id, created_at FROM sessions WHERE token = ?", (token,)
        ).fetchone()
        if row is None:
            return None

        user_id, created_at = row
        created = datetime.fromisoformat(created_at)
        if datetime.now(timezone.utc) - created > timedelta(days=SESSION_TTL_DAYS):
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
            return None

        return user_id


def delete_session(token: str) -> None:
    with closing(_connect()) as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()


def get_current_user(authorization: str | None = Header(None)) -> str:
    """FastAPI dependency: resolves the bearer token in `Authorization` to a
    user_id, used as the `owner` that scopes every document a request can see."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing or invalid Authorization header")

    token = authorization.removeprefix("Bearer ").strip()
    user_id = get_user_id_for_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session")

    return user_id


init_db()
