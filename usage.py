"""Cost controls that survive restarts: a per-user daily token budget and a
global daily spend cap, both stored in SQLite (the same file as the auth DB, so
there is one thing to back up).

How it works
------------
* Actual usage is persisted per (UTC day, user) in `usage_daily`.
* Before a request runs, `reserve()` checks the user's remaining budget and the
  remaining global spend, and holds a small in-memory reservation so concurrent
  requests can't all slip through on the same headroom. Reservations are
  deliberately NOT persisted: a crashed request must not leave a phantom charge.
* After the request — success OR failure — `settle()` records what the provider
  calls actually used and releases the reservation. A request that failed before
  reaching a model costs nothing; one that failed on its 3rd call is charged
  for the 2 that succeeded.
* The check is "is there any headroom left", not "will this request fit": a
  single request can overshoot by at most its own bounded cost (max output
  tokens x the iteration cap, plus the input it carries). That overshoot, not
  concurrency, is the limit's accuracy.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping

logger = logging.getLogger("legalllms.usage")


class BudgetExceeded(Exception):
    """This user has used up today's token budget."""


class AtCapacity(Exception):
    """Global spend for today has reached the cap."""


@dataclass
class Reservation:
    owner: str
    day: str
    tokens: int
    cost_usd: float
    counts_against_spend: bool


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _micro_usd(amount: float) -> int:
    """Dollars -> whole micro-dollars. The cap is compared in integers because a
    running float total can land a hair UNDER the cap (e.g. 1300 x $0.0005 sums to
    0.64999999999998), which would let one extra call through."""
    return round(amount * 1_000_000)


# Used when GLOBAL_DAILY_SPEND_CAP_USD is missing or invalid. Deliberately small: a
# forgotten or mistyped variable must fail toward a tiny bill, never a large one. The
# server logs a WARNING at startup whenever this fallback is in effect.
DEFAULT_GLOBAL_DAILY_SPEND_CAP_USD = 1.0


class UsageLimiter:
    def __init__(
        self,
        user_daily_token_budget: int,
        global_daily_spend_cap_usd: float,
        *,
        reserve_tokens: int = 8000,
        reserve_cost_usd: float = 0.05,
        db_path: str | Path | None = None,
        today: Callable[[], str] = _utc_today,
        spend_cap_is_fallback: bool = False,
    ) -> None:
        self.user_daily_token_budget = user_daily_token_budget
        self.global_daily_spend_cap_usd = global_daily_spend_cap_usd
        # True when the cap above is DEFAULT_GLOBAL_DAILY_SPEND_CAP_USD because the env
        # var was missing or invalid (reported at startup).
        self.spend_cap_is_fallback = spend_cap_is_fallback
        self.reserve_tokens = reserve_tokens
        self.reserve_cost_usd = reserve_cost_usd
        self._db_path = db_path
        self._today = today
        self._lock = threading.Lock()
        self._inflight_tokens: dict[str, int] = {}
        self._inflight_cost = 0.0
        self.init_db()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "UsageLimiter":
        env = os.environ if env is None else env

        def num(name: str, default, cast):
            """(value, used_default). Missing, blank, unparseable and non-finite
            (nan/inf) values all fall back to `default`."""
            raw = env.get(name)
            if raw is None or str(raw).strip() == "":
                return default, True
            try:
                value = cast(raw)
            except ValueError:
                logger.error("%s=%r is not a number; using default %s", name, raw, default)
                return default, True
            if not math.isfinite(value):  # nan/inf would break the micro-dollar comparison
                logger.error("%s=%r is not a finite number; using default %s", name, raw, default)
                return default, True
            return value, False

        budget, _ = num("USER_DAILY_TOKEN_BUDGET", 300_000, int)
        cap, cap_is_fallback = num("GLOBAL_DAILY_SPEND_CAP_USD", DEFAULT_GLOBAL_DAILY_SPEND_CAP_USD, float)
        return cls(
            user_daily_token_budget=budget,
            global_daily_spend_cap_usd=cap,
            spend_cap_is_fallback=cap_is_fallback,
        )

    # -- storage

    def _connect(self) -> sqlite3.Connection:
        path = Path(self._db_path or os.getenv("AUTH_DB_PATH", "./auth.db"))
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=10)
        return conn

    def init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage_daily (
                    day TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0,
                    requests INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, owner)
                )
                """
            )
            conn.commit()

    def check_db(self) -> None:
        """Raises if the usage table isn't reachable (used by /api/health)."""
        with closing(self._connect()) as conn:
            conn.execute("SELECT 1 FROM usage_daily LIMIT 1").fetchall()

    def _user_tokens(self, conn: sqlite3.Connection, day: str, owner: str) -> int:
        row = conn.execute(
            "SELECT input_tokens + output_tokens FROM usage_daily WHERE day = ? AND owner = ?", (day, owner)
        ).fetchone()
        return int(row[0]) if row else 0

    def _global_spend(self, conn: sqlite3.Connection, day: str) -> float:
        row = conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM usage_daily WHERE day = ?", (day,)).fetchone()
        return float(row[0])

    # -- API

    def reserve(self, owner: str, *, counts_against_spend: bool = True) -> Reservation:
        """Raise BudgetExceeded / AtCapacity, or hold headroom for one request.

        `counts_against_spend=False` is for requests that can only touch free
        providers: they still consume the user's token budget but are not
        blocked by (nor charged to) the global spend cap.
        """
        day = self._today()
        with self._lock, closing(self._connect()) as conn:
            user_used = self._user_tokens(conn, day, owner) + self._inflight_tokens.get(owner, 0)
            if user_used >= self.user_daily_token_budget:
                raise BudgetExceeded(owner)

            reserve_cost = 0.0
            if counts_against_spend:
                spent = self._global_spend(conn, day) + self._inflight_cost
                if _micro_usd(spent) >= _micro_usd(self.global_daily_spend_cap_usd):
                    raise AtCapacity()
                reserve_cost = min(self.reserve_cost_usd, self.global_daily_spend_cap_usd - spent)

            tokens = min(self.reserve_tokens, self.user_daily_token_budget - user_used)
            self._inflight_tokens[owner] = self._inflight_tokens.get(owner, 0) + tokens
            self._inflight_cost += reserve_cost
            return Reservation(owner, day, tokens, reserve_cost, counts_against_spend)

    def settle(self, reservation: Reservation, records: Iterable) -> tuple[int, int, float]:
        """Record what the request really used and release its reservation.

        `records` are CallRecord-like objects (input_tokens, output_tokens,
        cost_usd). Always call this — in a `finally` — so a failed request
        releases its hold.
        """
        records = list(records)
        input_tokens = sum(r.input_tokens for r in records)
        output_tokens = sum(r.output_tokens for r in records)
        cost = sum(r.cost_usd for r in records)
        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO usage_daily (day, owner, input_tokens, output_tokens, cost_usd, requests)
                    VALUES (?, ?, ?, ?, ?, 1)
                    ON CONFLICT(day, owner) DO UPDATE SET
                        input_tokens = input_tokens + excluded.input_tokens,
                        output_tokens = output_tokens + excluded.output_tokens,
                        cost_usd = cost_usd + excluded.cost_usd,
                        requests = requests + 1
                    """,
                    (reservation.day, reservation.owner, input_tokens, output_tokens, cost),
                )
                conn.commit()
        finally:
            with self._lock:
                remaining = self._inflight_tokens.get(reservation.owner, 0) - reservation.tokens
                if remaining > 0:
                    self._inflight_tokens[reservation.owner] = remaining
                else:
                    self._inflight_tokens.pop(reservation.owner, None)
                self._inflight_cost = max(0.0, self._inflight_cost - reservation.cost_usd)
        return input_tokens, output_tokens, cost

    def snapshot(self, owner: str) -> dict:
        day = self._today()
        with closing(self._connect()) as conn:
            return {
                "day": day,
                "user_tokens_used": self._user_tokens(conn, day, owner),
                "user_token_budget": self.user_daily_token_budget,
                "global_spend_usd": round(self._global_spend(conn, day), 6),
                "global_spend_cap_usd": self.global_daily_spend_cap_usd,
            }
