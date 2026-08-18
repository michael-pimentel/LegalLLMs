from __future__ import annotations

import time
from collections import deque
from threading import Lock


class TokenRateLimiter:
    """Blocks callers so the tokens spent in any trailing `window_seconds`
    window stay at or under `tokens_per_window`.

    Groq's free tier enforces a tokens-per-minute quota and bills/throttles
    once it's exceeded. Rather than fire a request and risk that, `acquire()`
    blocks until there's room in the window, reserving an estimate that
    `record_actual()` corrects afterwards with the real usage the API
    reports — so the running total stays accurate across calls instead of
    drifting on the character-count estimate.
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

    def acquire(self, estimated_tokens: int) -> list[float]:
        """Block until `estimated_tokens` fits the rolling budget, reserve it,
        and return the reservation so its cost can be corrected later."""
        with self._lock:
            while True:
                now = time.monotonic()
                used = self._prune(now)
                if used + estimated_tokens <= self.tokens_per_window or not self._events:
                    entry = [now, float(estimated_tokens)]
                    self._events.append(entry)
                    return entry
                sleep_for = self.window_seconds - (now - self._events[0][0]) + 0.05
                time.sleep(max(sleep_for, 0.05))

    def record_actual(self, reservation: list[float], actual_tokens: int) -> None:
        """Replace a reservation's estimate with the real token count once known."""
        with self._lock:
            reservation[1] = float(actual_tokens)
