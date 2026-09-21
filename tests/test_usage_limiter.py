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
    assert lim.global_daily_spend_cap_usd == 20.0  # documented default
