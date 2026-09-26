"""Retry, failover, metering — the layer between the agent loop and the vendors.

One `ResilientProvider` serves one chat request. It wraps an ordered failover chain
that the registry has already filtered for the request's data class: the paid
primary then one paid fallback for uploads, or up to three free providers for the
bundled sample. The two tiers never mix within a chain.
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .base import BaseLLMProvider, LLMResponse, ProviderError, ProviderUnavailable, ToolSpec, Usage, clean_error_body
from .registry import DataClass, ProviderHandle, ProviderRegistry, check_policy

logger = logging.getLogger("legalllms.providers")


class NoProviderAvailable(Exception):
    """No provider is currently allowed (and healthy) for this data class."""


@dataclass(frozen=True)
class RetryConfig:
    max_retries: int = 2  # retries per provider, i.e. up to 3 attempts
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 8.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RetryConfig":
        env = os.environ if env is None else env

        def num(name: str, default, cast):
            raw = env.get(name)
            try:
                return cast(raw) if raw not in (None, "") else default
            except ValueError:
                return default

        return cls(
            max_retries=max(0, num("PROVIDER_MAX_RETRIES", 2, int)),
            backoff_base_seconds=max(0.0, num("PROVIDER_BACKOFF_BASE_SECONDS", 1.0, float)),
            backoff_max_seconds=max(0.0, num("PROVIDER_BACKOFF_MAX_SECONDS", 8.0, float)),
        )


@dataclass
class CallRecord:
    provider_id: str
    model: str
    tier: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    estimated: bool = False


@dataclass
class UsageMeter:
    """Every successful provider call of one request, for billing/limits/logging."""

    records: list[CallRecord] = field(default_factory=list)
    failover_used: bool = False

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.records)

    @property
    def last_provider(self) -> str:
        return self.records[-1].provider_id if self.records else ""

    @property
    def last_model(self) -> str:
        return self.records[-1].model if self.records else ""


class ResilientProvider(BaseLLMProvider):
    def __init__(
        self,
        registry: ProviderRegistry,
        handles: list[ProviderHandle],
        data_class: DataClass,
        *,
        retry: RetryConfig | None = None,
        meter: UsageMeter | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rand: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not handles:
            raise NoProviderAvailable(f"no provider is available for {data_class.value} data")
        for handle in handles:
            check_policy(data_class, handle)  # fail at construction, not mid-request
        self.registry = registry
        self.data_class = data_class
        self.retry = retry or RetryConfig()
        self.meter = meter if meter is not None else UsageMeter()
        self._sleep = sleep
        self._rand = rand
        self._clock = clock
        # Healthy providers first; ones in cooldown (recently exhausted) go last
        # so an outage doesn't cost every request a full retry cycle.
        self._order = sorted(handles, key=lambda h: registry.in_cooldown(h.id))
        self._position = 0
        self._last_error: ProviderError | None = None
        self._saw_busy = False

    @property
    def model(self) -> str:  # type: ignore[override]
        return self._order[min(self._position, len(self._order) - 1)].model

    @property
    def provider_id(self) -> str:
        return self._order[min(self._position, len(self._order) - 1)].id

    def _backoff(self, attempt: int, error: ProviderError) -> float:
        delay = min(self.retry.backoff_max_seconds, self.retry.backoff_base_seconds * (2**attempt))
        delay *= 0.5 + self._rand() / 2  # jitter: 50-100% of the nominal delay
        if error.retry_after is not None:
            delay = max(delay, min(error.retry_after, self.retry.backoff_max_seconds))
        return delay

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        while self._position < len(self._order):
            handle = self._order[self._position]
            check_policy(self.data_class, handle)  # asserted on every call, not just at construction
            error: ProviderError | None = None

            for attempt in range(self.retry.max_retries + 1):
                started = self._clock()
                try:
                    response = handle.provider.complete(messages, system_prompt=system_prompt, tools=tools)
                except ProviderError as exc:
                    error = exc
                    # A provider asking for a longer pause than our backoff ceiling (a
                    # 429 with Retry-After: 30, or our own spent token budget) is not
                    # worth sleeping out: give up on it now and let failover take over.
                    too_long = exc.retry_after is not None and exc.retry_after > self.retry.backoff_max_seconds
                    will_retry = exc.retryable and attempt < self.retry.max_retries and not too_long
                    delay = self._backoff(attempt, exc) if will_retry else 0.0
                    # Upstream error bodies are logged (they say WHY: model gone, quota, ...).
                    # The request payload, which holds contract text, never is.
                    logger.warning(
                        "provider_error provider=%s model=%s attempt=%d/%d kind=%s status=%s %s body=%s",
                        handle.id, handle.model, attempt + 1, self.retry.max_retries + 1,
                        exc.kind, exc.status,
                        f"retry_in={delay:.1f}s" if will_retry else "giving_up",
                        clean_error_body(exc.body) or "-",
                    )
                    if not will_retry:
                        break
                    self._sleep(delay)
                    continue

                self._record(handle, response, self._clock() - started)
                self.registry.record_success(handle.id)
                return response

            assert error is not None
            self._last_error = error
            self._saw_busy = self._saw_busy or error.kind == "busy"
            # auth / billing / not_found -> disabled until restart; busy -> short cooldown
            # (never disabled, never probed); bad_request -> nothing (the request was wrong).
            self.registry.report_runtime_failure(handle.id, error)

            if not error.failover_eligible:
                raise ProviderUnavailable(
                    f"{handle.id} rejected the request ({error.kind})", busy=False, last_error=error
                )
            self._position += 1
            if self._position < len(self._order):
                self.meter.failover_used = True
                logger.warning(
                    "provider_failover from=%s to=%s reason=%s",
                    handle.id, self._order[self._position].id, error.kind,
                )

        last = self._last_error
        raise ProviderUnavailable(
            "all providers failed", busy=self._saw_busy, last_error=last
        )

    def _record(self, handle: ProviderHandle, response: LLMResponse, elapsed: float) -> None:
        usage = response.usage if response.usage is not None else Usage(estimated=True)
        self.meter.records.append(CallRecord(
            provider_id=handle.id,
            model=handle.model,
            tier=handle.tier,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=ProviderRegistry.estimate_cost(handle, usage),
            latency_ms=int(elapsed * 1000),
            estimated=usage.estimated,
        ))


class ProviderRouter:
    """Builds the per-request provider for a data class."""

    def __init__(self, registry: ProviderRegistry, retry: RetryConfig | None = None) -> None:
        self.registry = registry
        self.retry = retry or RetryConfig.from_env()

    def provider_for(self, data_class: DataClass, meter: UsageMeter | None = None, **kwargs: Any) -> ResilientProvider:
        handles = self.registry.routable_handles(data_class)
        return ResilientProvider(self.registry, handles, data_class, retry=self.retry, meter=meter, **kwargs)
