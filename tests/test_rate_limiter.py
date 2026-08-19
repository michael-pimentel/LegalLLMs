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
