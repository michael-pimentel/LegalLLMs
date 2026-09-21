from __future__ import annotations

from providers.rate_limiter import TokenRateLimiter


def test_acquire_does_not_block_when_under_budget(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("providers.rate_limiter.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("providers.rate_limiter.time.monotonic", lambda: 0.0)

    limiter = TokenRateLimiter(tokens_per_window=1000, window_seconds=60)
    limiter.acquire(400)
    limiter.acquire(400)

    assert sleeps == []


def test_acquire_blocks_until_the_window_frees_up_budget(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("providers.rate_limiter.time.monotonic", lambda: clock[0])

    def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr("providers.rate_limiter.time.sleep", fake_sleep)

    limiter = TokenRateLimiter(tokens_per_window=1000, window_seconds=60)
    limiter.acquire(900)
    start = clock[0]

    limiter.acquire(900)  # would blow the 1000-token budget until the first entry ages out

    assert clock[0] >= start + 60


def test_record_actual_frees_up_budget_reserved_by_an_overestimate(monkeypatch) -> None:
    monkeypatch.setattr("providers.rate_limiter.time.monotonic", lambda: 0.0)
    monkeypatch.setattr("providers.rate_limiter.time.sleep", lambda s: None)

    limiter = TokenRateLimiter(tokens_per_window=1000, window_seconds=60)
    reservation = limiter.acquire(900)
    limiter.record_actual(reservation, 100)

    sleeps: list[float] = []
    monkeypatch.setattr("providers.rate_limiter.time.sleep", lambda s: sleeps.append(s))
    limiter.acquire(800)  # only fits because the prior reservation was corrected down to 100

    assert sleeps == []


# --- bounded waits (fail fast so the router can fail over instead of sleeping) -----------------

def test_a_wait_longer_than_max_wait_raises_immediately_instead_of_sleeping(monkeypatch) -> None:
    import pytest

    from providers.rate_limiter import RateLimitExceeded

    sleeps: list[float] = []
    monkeypatch.setattr("providers.rate_limiter.time.monotonic", lambda: 0.0)
    monkeypatch.setattr("providers.rate_limiter.time.sleep", lambda s: sleeps.append(s))
    limiter = TokenRateLimiter(tokens_per_window=1000, window_seconds=60)
    limiter.acquire(900)

    with pytest.raises(RateLimitExceeded) as exc:
        limiter.acquire(900, max_wait=5.0)  # would need ~60s

    assert sleeps == []  # never parked
    assert 59 < exc.value.wait < 61


def test_a_short_wait_within_max_wait_is_slept_and_then_succeeds(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("providers.rate_limiter.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("providers.rate_limiter.time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    limiter = TokenRateLimiter(tokens_per_window=1000, window_seconds=10)
    limiter.acquire(900)

    limiter.acquire(900, max_wait=30.0)  # needs ~10s, allowed 30s

    assert clock[0] >= 10


def test_waiting_does_not_hold_the_lock(monkeypatch) -> None:
    """If it did, a request recording its actual usage during another's wait would deadlock."""
    clock = [0.0]
    monkeypatch.setattr("providers.rate_limiter.time.monotonic", lambda: clock[0])
    limiter = TokenRateLimiter(tokens_per_window=1000, window_seconds=10)
    first = limiter.acquire(900)

    def sleep_and_record(seconds: float) -> None:
        limiter.record_actual(first, 900)  # needs the lock; hangs forever if acquire() still held it
        clock[0] += seconds

    monkeypatch.setattr("providers.rate_limiter.time.sleep", sleep_and_record)

    limiter.acquire(900)  # completes only if the lock was released while waiting
