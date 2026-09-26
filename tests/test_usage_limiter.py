"""DB-backed cost controls: per-user daily token budget and global daily spend cap."""

from __future__ import annotations

import threading

import pytest

from providers.resilient import CallRecord
from usage import AtCapacity, BudgetExceeded, UsageLimiter


def record(input_tokens: int = 100, output_tokens: int = 50, cost: float = 0.01) -> CallRecord:
    return CallRecord("anthropic", "m", "paid", input_tokens, output_tokens, cost, 10)


@pytest.fixture
def db(tmp_path):
    return tmp_path / "auth.db"


def limiter(db, *, budget=1000, cap=10.0, day="2026-01-01", **kw) -> UsageLimiter:
    return UsageLimiter(budget, cap, db_path=db, today=lambda: day, **kw)


def test_a_request_within_budget_is_allowed_and_its_usage_is_recorded(db) -> None:
    lim = limiter(db)

    reservation = lim.reserve("alice")
    totals = lim.settle(reservation, [record(200, 100, 0.05)])

    assert totals == (200, 100, 0.05)
    snap = lim.snapshot("alice")
    assert snap["user_tokens_used"] == 300
    assert snap["global_spend_usd"] == pytest.approx(0.05)


def test_usage_survives_a_restart_because_it_lives_in_the_database_not_memory(db) -> None:
    first = limiter(db, budget=500)
    first.settle(first.reserve("alice"), [record(300, 200)])  # uses the whole 500

    after_restart = limiter(db, budget=500)  # a brand-new process/instance

    with pytest.raises(BudgetExceeded):
        after_restart.reserve("alice")


def test_the_budget_is_per_user(db) -> None:
    lim = limiter(db, budget=500)
    lim.settle(lim.reserve("alice"), [record(300, 200)])

    lim.reserve("bob")  # untouched; must not raise
    with pytest.raises(BudgetExceeded):
        lim.reserve("alice")


def test_the_budget_resets_on_a_new_utc_day(db) -> None:
    yesterday = limiter(db, budget=500, day="2026-01-01")
    yesterday.settle(yesterday.reserve("alice"), [record(300, 200)])

    today = limiter(db, budget=500, day="2026-01-02")

    today.reserve("alice")  # new day, fresh budget


def test_the_global_spend_cap_returns_at_capacity_for_everyone(db) -> None:
    lim = limiter(db, cap=1.00)
    lim.settle(lim.reserve("alice"), [record(cost=1.00)])

    with pytest.raises(AtCapacity):
        lim.reserve("bob")


def test_free_provider_requests_are_not_blocked_by_the_global_spend_cap(db) -> None:
    lim = limiter(db, cap=1.00)
    lim.settle(lim.reserve("alice"), [record(cost=1.00)])

    reservation = lim.reserve("bob", counts_against_spend=False)  # sample-only user

    assert reservation.cost_usd == 0.0
    lim.settle(reservation, [])


def test_a_request_that_failed_before_any_model_call_costs_nothing(db) -> None:
    lim = limiter(db)

    lim.settle(lim.reserve("alice"), [])  # provider was down; no successful calls

    snap = lim.snapshot("alice")
    assert snap["user_tokens_used"] == 0
    assert snap["global_spend_usd"] == 0


def test_a_request_that_failed_midway_is_charged_only_for_the_calls_that_succeeded(db) -> None:
    lim = limiter(db)

    lim.settle(lim.reserve("alice"), [record(100, 20, 0.02), record(150, 30, 0.03)])  # 3rd call failed

    assert lim.snapshot("alice")["user_tokens_used"] == 300
    assert lim.snapshot("alice")["global_spend_usd"] == pytest.approx(0.05)


def test_settling_releases_the_reservation(db) -> None:
    lim = limiter(db, budget=1000, reserve_tokens=800)
    first = lim.reserve("alice")
    lim.settle(first, [record(10, 10)])

    second = lim.reserve("alice")  # would not fit if `first` were still held

    assert second.tokens == 800


def test_concurrent_requests_cannot_all_slip_through_the_same_headroom(db) -> None:
    """Two in-flight requests hold their reservations; a third sees the budget as
    spoken for and is refused, instead of all three checking the same stored usage."""
    lim = limiter(db, budget=1000, reserve_tokens=500)

    lim.reserve("alice")  # 500 held
    lim.reserve("alice")  # 500 held -> budget fully spoken for

    with pytest.raises(BudgetExceeded):
        lim.reserve("alice")


def test_a_reservation_is_capped_to_the_remaining_headroom(db) -> None:
    lim = limiter(db, budget=1000, reserve_tokens=800)
    lim.settle(lim.reserve("alice"), [record(600, 100)])  # 300 left

    reservation = lim.reserve("alice")

    assert reservation.tokens == 300


def test_reservations_are_released_even_if_recording_fails(db, monkeypatch) -> None:
    lim = limiter(db, budget=1000, reserve_tokens=1000)
    reservation = lim.reserve("alice")
    monkeypatch.setattr(lim, "_connect", lambda: (_ for _ in ()).throw(RuntimeError("db down")))

    with pytest.raises(RuntimeError):
        lim.settle(reservation, [record()])
    monkeypatch.undo()

    lim.reserve("alice")  # the failed settle still freed the hold


def test_usage_accumulates_atomically_under_concurrent_settles(db) -> None:
    lim = limiter(db, budget=10**9, cap=10**6)
    threads = [
        threading.Thread(target=lambda: lim.settle(lim.reserve("alice"), [record(10, 5, 0.001)]))
        for _ in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert lim.snapshot("alice")["user_tokens_used"] == 20 * 15


def test_the_usage_table_is_created_in_the_given_database_file(db) -> None:
    lim = limiter(db)

    lim.check_db()  # raises if the table is missing
    assert db.exists()


def test_from_env_reads_the_limits_and_falls_back_on_garbage(tmp_path, monkeypatch) -> None:
    # from_env() uses AUTH_DB_PATH; point it at a throwaway file, never the real ./auth.db.
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    lim = UsageLimiter.from_env({"USER_DAILY_TOKEN_BUDGET": "1234", "GLOBAL_DAILY_SPEND_CAP_USD": "abc"})

    assert lim.user_daily_token_budget == 1234
    assert lim.global_daily_spend_cap_usd == 1.0  # the deliberately small fallback
    assert lim.spend_cap_is_fallback is True


@pytest.mark.parametrize("raw", [None, "", "   ", "abc", "nan", "inf", "-inf"])
def test_a_missing_or_invalid_spend_cap_falls_back_to_one_dollar_and_says_so(tmp_path, monkeypatch, raw) -> None:
    """A forgotten or mistyped variable must fail toward a tiny bill: $1/day, flagged so
    startup can warn. nan/inf are rejected too (they'd crash the micro-dollar compare)."""
    from usage import DEFAULT_GLOBAL_DAILY_SPEND_CAP_USD

    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    env = {} if raw is None else {"GLOBAL_DAILY_SPEND_CAP_USD": raw}

    lim = UsageLimiter.from_env(env)

    assert DEFAULT_GLOBAL_DAILY_SPEND_CAP_USD == 1.0
    assert lim.global_daily_spend_cap_usd == 1.0 and lim.spend_cap_is_fallback is True


def test_an_explicit_spend_cap_is_not_flagged_as_the_fallback(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))

    lim = UsageLimiter.from_env({"GLOBAL_DAILY_SPEND_CAP_USD": "0.65"})

    assert lim.global_daily_spend_cap_usd == 0.65 and lim.spend_cap_is_fallback is False


def test_the_fallback_cap_really_stops_spending_at_one_dollar(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    lim = UsageLimiter.from_env({"USER_DAILY_TOKEN_BUDGET": str(10**9)})  # cap var missing

    for _ in range(4):
        lim.settle(lim.reserve("alice"), [record(1, 1, cost=0.25)])  # $1.00 spent

    with pytest.raises(AtCapacity):
        lim.reserve("bob")


# --- the $0.65/day pilot cap ---------------------------------------------------------------------

def test_the_daily_cap_stops_calls_at_exactly_65_cents(db) -> None:
    """Five $0.13 calls (100k input + 6k output tokens at Haiku's $1/$5 per MTok) spend
    exactly $0.65; the sixth is refused before it reaches a model."""
    lim = limiter(db, budget=10**9, cap=0.65)
    haiku_call = record(100_000, 6_000, cost=100_000 / 1e6 * 1.0 + 6_000 / 1e6 * 5.0)

    for _ in range(5):
        lim.settle(lim.reserve("alice"), [haiku_call])

    assert lim.snapshot("alice")["global_spend_usd"] == pytest.approx(0.65)
    with pytest.raises(AtCapacity):
        lim.reserve("bob")


@pytest.mark.parametrize("per_call,calls", [(0.0065, 100), (0.0325, 20), (0.065, 10)])
def test_a_float_total_a_hair_under_the_cap_still_counts_as_reaching_it(db, per_call, calls) -> None:
    """Settled one request at a time (as in production), SQLite's running total for
    100 x $0.0065 — a typical Haiku question — ends at 0.6499999999999992. Compared in
    whole micro-dollars it reaches the cap, so request 101 doesn't slip through."""
    from contextlib import closing

    lim = limiter(db, budget=10**12, cap=0.65)
    for _ in range(calls):
        lim.settle(lim.reserve("alice"), [record(1, 1, cost=per_call)])

    with closing(lim._connect()) as conn:
        raw_total = lim._global_spend(conn, "2026-01-01")  # snapshot() rounds, so read the raw sum
    assert raw_total < 0.65  # the float total really is under...
    with pytest.raises(AtCapacity):
        lim.reserve("bob")  # ...but the cap holds


def test_the_pilot_limits_are_read_from_the_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))

    lim = UsageLimiter.from_env({"GLOBAL_DAILY_SPEND_CAP_USD": "0.65", "USER_DAILY_TOKEN_BUDGET": "100000"})

    assert (lim.global_daily_spend_cap_usd, lim.user_daily_token_budget) == (0.65, 100_000)
