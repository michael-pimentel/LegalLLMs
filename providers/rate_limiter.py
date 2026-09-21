from __future__ import annotations

import time
from collections import deque
from threading import Lock


class RateLimitExceeded(Exception):
    """The token budget is spent and the wait would exceed the caller's patience.
    `wait` is how long until the window would have room."""

    def __init__(self, wait: float) -> None:
        super().__init__(f"token budget spent; would need to wait {wait:.1f}s")
        self.wait = wait


class TokenRateLimiter:
    """Keeps the tokens spent in any trailing `window_seconds` window at or under
    `tokens_per_window`, so we throttle ourselves before a provider's own
    tokens-per-minute quota does (and 429s us).

    `acquire()` reserves an estimate that `record_actual()` corrects afterwards
    with the real usage the API reports, so the running total stays accurate
    across calls instead of drifting on the character-count estimate.

    A caller that passes `max_wait` is never parked longer than that: past it,
    `acquire()` raises RateLimitExceeded immediately so the request can fail over
    to another provider instead of sleeping out most of a minute. Waiting never
    happens while holding the lock, so one waiter can't stall everyone else.
    """

    def __init__(self, tokens_per_window: int, window_seconds: float = 60.0) -> None:
        self.tokens_per_window = tokens_per_window
        self.window_seconds = window_seconds
        self._events: deque[list[float]] = deque()  # each entry is [timestamp, tokens]
        self._lock = Lock()

    def _prune(self, now: float) -> int:
        while self._events and now - self._events[0][0] > self.window_seconds:
            self._events.popleft()
        return int(sum(tokens for _, tokens in self._events))

    def acquire(self, estimated_tokens: int, max_wait: float | None = None) -> list[float]:
        """Block (up to `max_wait` seconds, if given) until `estimated_tokens`
        fits the rolling budget, reserve it, and return the reservation so its
        cost can be corrected later."""
        deadline = None if max_wait is None else time.monotonic() + max_wait
        while True:
            with self._lock:
                now = time.monotonic()
                used = self._prune(now)
                if used + estimated_tokens <= self.tokens_per_window or not self._events:
                    entry = [now, float(estimated_tokens)]
                    self._events.append(entry)
                    return entry
                sleep_for = self.window_seconds - (now - self._events[0][0]) + 0.05

            if deadline is not None and time.monotonic() + sleep_for > deadline:
                raise RateLimitExceeded(sleep_for)
            time.sleep(max(sleep_for, 0.05))

    def record_actual(self, reservation: list[float], actual_tokens: int) -> None:
        """Replace a reservation's estimate with the real token count once known."""
        with self._lock:
            reservation[1] = float(actual_tokens)
