"""Provider registry, routing policy and startup validation.

Routing policy (enforced in code, not by convention):

* Documents a customer uploaded (DataClass.USER) may be sent ONLY to paid
  providers: one primary and one fallback from a different vendor, both chosen
  by env (PRIMARY_PROVIDER / FALLBACK_PROVIDER).
* The free-tier providers (Groq, NVIDIA, Cerebras) may see ONLY the bundled
  sample contract (DataClass.SAMPLE) — never anything a customer wrote or
  uploaded — and the sample is served ONLY by them: if all are unusable the
  sample is unavailable, it never falls back to the paid providers.

The policy has two layers so one bug can't defeat it: the registry only ever
*offers* policy-compliant providers for a data class (`routable_handles`), and
`check_policy` is asserted again by ResilientProvider on every provider call.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Mapping

from .anthropic_provider import AnthropicProvider
from .base import BaseLLMProvider, ProviderError, Usage, clean_error_body
from .ollama_provider import OllamaProvider
from .openai_compatible_provider import OpenAICompatibleProvider

logger = logging.getLogger("legalllms.providers")

TIER_PAID = "paid"
TIER_FREE = "free"
TIER_LOCAL = "local"


class DataClass(str, Enum):
    """What a request's retrieval scope contains. Decides which providers may see it."""

    USER = "user"  # anything a customer uploaded (the safe default)
    SAMPLE = "sample"  # only the bundled sample contract


class PolicyViolation(Exception):
    """A provider was asked to process data its tier is not allowed to see."""


class ConfigError(ValueError):
    """Missing or invalid provider configuration."""


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    vendor: str
    tier: str
    kind: str  # "anthropic" | "openai_compatible" | "ollama"
    label: str
    api_key_env: str = ""
    base_url: str | None = None
    # OpenAI's current chat models reject `max_tokens`; everything else accepts it.
    max_tokens_param: str = "max_tokens"


SPECS: dict[str, ProviderSpec] = {
    spec.id: spec
    for spec in (
        ProviderSpec("anthropic", "anthropic", TIER_PAID, "anthropic", "Anthropic Claude", "ANTHROPIC_API_KEY"),
        ProviderSpec(
            "openai", "openai", TIER_PAID, "openai_compatible", "OpenAI", "OPENAI_API_KEY",
            base_url="https://api.openai.com/v1", max_tokens_param="max_completion_tokens",
        ),
        ProviderSpec(
            "deepseek", "deepseek", TIER_PAID, "openai_compatible", "DeepSeek", "DEEPSEEK_API_KEY",
            base_url="https://api.deepseek.com/v1",
        ),
        ProviderSpec(
            "groq", "groq", TIER_FREE, "openai_compatible", "Groq (free tier)", "GROQ_API_KEY",
            base_url="https://api.groq.com/openai/v1",
        ),
        ProviderSpec(
            "nvidia", "nvidia", TIER_FREE, "openai_compatible", "NVIDIA NIM (free credits)", "NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1",
        ),
        ProviderSpec(
            "cerebras", "cerebras", TIER_FREE, "openai_compatible", "Cerebras (free tier)", "CEREBRAS_API_KEY",
            base_url="https://api.cerebras.ai/v1", max_tokens_param="max_completion_tokens",
        ),
        # Defined so `create_provider()` can build them for local experiments, but
        # never routable: not in PAID_PROVIDER_IDS nor SAMPLE_PROVIDER_IDS.
        ProviderSpec(
            "openrouter", "openrouter", TIER_FREE, "openai_compatible", "OpenRouter", "OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
        ),
        ProviderSpec(
            "gemini", "google", TIER_FREE, "openai_compatible", "Google Gemini", "GEMINI_API_KEY",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        ProviderSpec("ollama", "ollama", TIER_LOCAL, "ollama", "Local Ollama (dev only)"),
    )
}

PAID_PROVIDER_IDS = frozenset(s.id for s in SPECS.values() if s.tier == TIER_PAID)
# The only free providers allowed anywhere in the request path, and only for SAMPLE data.
SAMPLE_PROVIDER_IDS = frozenset({"groq", "nvidia", "cerebras"})
# Default sample chain, in failover order.
DEFAULT_SAMPLE_PROVIDERS = "groq,nvidia,cerebras"
# Chain lengths: uploads get a primary plus one failover; the sample may use all three free providers.
MAX_USER_CHAIN = 2
MAX_SAMPLE_CHAIN = 3


def check_policy(data_class: DataClass, handle: "ProviderHandle") -> None:
    """Raise PolicyViolation unless `handle` may process `data_class`."""
    if data_class is DataClass.USER:
        if handle.tier != TIER_PAID or handle.id not in PAID_PROVIDER_IDS:
            raise PolicyViolation(
                f"provider {handle.id!r} (tier {handle.tier!r}) may not process user-uploaded documents"
            )
    elif data_class is DataClass.SAMPLE:
        # Free providers only: the sample never spends the paid budget, even as a last resort.
        if handle.tier != TIER_FREE or handle.id not in SAMPLE_PROVIDER_IDS:
            raise PolicyViolation(f"provider {handle.id!r} may not serve the sample contract")
    else:  # pragma: no cover - exhaustive
        raise PolicyViolation(f"unknown data class {data_class!r}")


# --- settings ------------------------------------------------------------------

def _env_number(env: Mapping[str, str], name: str, default, cast):
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class ProviderSettings:
    api_key: str
    model: str
    max_output_tokens: int
    timeout_seconds: float
    price_input_per_mtok: float
    price_output_per_mtok: float
    tokens_per_minute: int | None = None
    max_total_tokens: int | None = None
    effort: str | None = None


def load_settings(spec: ProviderSpec, env: Mapping[str, str]) -> ProviderSettings:
    """Read a provider's settings from env. Nothing is defaulted that can rot: the
    model id is REQUIRED, and paid providers must declare prices (without them
    the cost caps could not work)."""
    prefix = spec.id.upper()
    api_key = (env.get(spec.api_key_env, "") if spec.api_key_env else "").strip()
    if spec.api_key_env and not api_key:
        raise ConfigError(f"{spec.api_key_env} is not set")
    model = env.get(f"{prefix}_MODEL", "").strip()
    if not model:
        raise ConfigError(f"{prefix}_MODEL is not set (model ids are retired over time, so there is no default)")

    global_max_out = _env_number(env, "MAX_OUTPUT_TOKENS", 2048, int)
    max_output = _env_number(env, f"{prefix}_MAX_OUTPUT_TOKENS", global_max_out, int)
    timeout = _env_number(env, f"{prefix}_TIMEOUT_SECONDS", _env_number(env, "PROVIDER_TIMEOUT_SECONDS", 30.0, float), float)
    if max_output <= 0:
        raise ConfigError(f"{prefix}_MAX_OUTPUT_TOKENS must be positive")

    price_in = _env_number(env, f"{prefix}_PRICE_INPUT_PER_MTOK", None, float)
    price_out = _env_number(env, f"{prefix}_PRICE_OUTPUT_PER_MTOK", None, float)
    if spec.tier == TIER_PAID:
        missing = [n for n, v in ((f"{prefix}_PRICE_INPUT_PER_MTOK", price_in), (f"{prefix}_PRICE_OUTPUT_PER_MTOK", price_out)) if v is None]
        if missing:
            raise ConfigError(f"{', '.join(missing)} not set (USD per million tokens; required so spend can be capped)")
    return ProviderSettings(
        api_key=api_key,
        model=model,
        max_output_tokens=max_output,
        timeout_seconds=timeout,
        price_input_per_mtok=price_in or 0.0,
        price_output_per_mtok=price_out or 0.0,
        tokens_per_minute=_env_number(env, f"{prefix}_TOKENS_PER_MINUTE", None, int),
        max_total_tokens=_env_number(env, f"{prefix}_MAX_TOTAL_TOKENS", None, int),
        effort=(env.get(f"{prefix}_EFFORT") or "").strip() or None,
    )


def build_provider(spec: ProviderSpec, settings: ProviderSettings) -> BaseLLMProvider:
    if spec.kind == "anthropic":
        return AnthropicProvider(
            api_key=settings.api_key,
            model=settings.model,
            max_output_tokens=settings.max_output_tokens,
            timeout_seconds=settings.timeout_seconds,
            effort=settings.effort,
        )
    if spec.kind == "openai_compatible":
        return OpenAICompatibleProvider(
            base_url=spec.base_url or "",
            api_key=settings.api_key,
            model=settings.model,
            label=spec.id,
            max_output_tokens=settings.max_output_tokens,
            max_tokens_param=spec.max_tokens_param,
            timeout_seconds=settings.timeout_seconds,
            max_total_tokens=settings.max_total_tokens,
            tokens_per_minute=settings.tokens_per_minute,
        )
    if spec.kind == "ollama":
        return OllamaProvider(
            model=settings.model,
            max_output_tokens=settings.max_output_tokens,
            timeout_seconds=settings.timeout_seconds,
        )
    raise ConfigError(f"unknown provider kind {spec.kind!r}")  # pragma: no cover


# --- routing config ------------------------------------------------------------

@dataclass
class RoutingConfig:
    primary: str | None
    fallback: str | None
    sample: tuple[str, ...]
    errors: list[str]


def load_routing_config(env: Mapping[str, str] | None = None) -> RoutingConfig:
    """PRIMARY_PROVIDER / FALLBACK_PROVIDER (paid, different vendors) and
    SAMPLE_PROVIDERS (free, sample-only). Problems are collected, not raised:
    the app still boots (so /api/health can report it) but the bad provider is
    left out of routing, loudly."""
    env = os.environ if env is None else env
    errors: list[str] = []

    def paid_choice(name: str) -> str | None:
        value = (env.get(name) or "").strip().lower()
        if not value:
            return None
        if value not in PAID_PROVIDER_IDS:
            errors.append(f"{name}={value!r} is not a paid provider (allowed: {', '.join(sorted(PAID_PROVIDER_IDS))}); "
                          "user-uploaded documents may only go to paid providers")
            return None
        return value

    primary = paid_choice("PRIMARY_PROVIDER")
    fallback = paid_choice("FALLBACK_PROVIDER")
    if primary is None:
        errors.append("PRIMARY_PROVIDER is not set to a valid paid provider: uploaded documents cannot be answered")
    if primary and fallback and SPECS[primary].vendor == SPECS[fallback].vendor:
        errors.append(f"FALLBACK_PROVIDER={fallback!r} has the same vendor as PRIMARY_PROVIDER={primary!r}; "
                      "the fallback must be a different vendor (a shared outage would defeat it). Fallback disabled.")
        fallback = None

    sample: list[str] = []
    for raw in (env.get("SAMPLE_PROVIDERS", DEFAULT_SAMPLE_PROVIDERS) or "").split(","):
        pid = raw.strip().lower()
        if not pid:
            continue
        if pid not in SAMPLE_PROVIDER_IDS:
            errors.append(f"SAMPLE_PROVIDERS entry {pid!r} ignored: only {', '.join(sorted(SAMPLE_PROVIDER_IDS))} may serve the sample contract")
            continue
        if pid not in sample:
            sample.append(pid)
    return RoutingConfig(primary=primary, fallback=fallback, sample=tuple(sample), errors=errors)


# --- registry ------------------------------------------------------------------

# Re-probe schedule for a provider whose validation failed with a TRANSIENT error
# (429 / 5xx / timeout / "overloaded"): 1m, 5m, 15m, then hourly. A successful probe
# resets it. Deliberately slow: each probe is a real request, and free tiers have
# small daily request quotas.
REPROBE_BACKOFF_SECONDS: tuple[float, ...] = (60.0, 300.0, 900.0, 3600.0)

STATE_UNKNOWN = "unknown"    # not validated yet (startup)
STATE_OK = "ok"              # model listed AND the 1-token probe succeeded: routable
STATE_RETRYING = "retrying"  # transient failure: not routable, re-probed on the backoff schedule
STATE_DISABLED = "disabled"  # permanent failure: not routable, never re-probed, until restart

# ProviderError.kind -> disable category. Everything except "transient" is permanent:
# a bad key, no billing, a model the account can't call, or a request the provider
# rejects outright won't fix itself by waiting.
_CATEGORY_BY_KIND = {
    "auth": "auth",
    "billing": "billing",
    "not_found": "not_found",
    "bad_request": "rejected",
    "busy": "transient",
}
_PUBLIC_LABELS = {
    "config": "misconfigured",
    "auth": "authentication rejected",
    "billing": "billing / payment required",
    "not_found": "model not callable by this account",
    "rejected": "request rejected by the provider",
}


@dataclass(frozen=True)
class ProviderHandle:
    id: str
    vendor: str
    tier: str
    model: str
    provider: BaseLLMProvider
    settings: ProviderSettings


@dataclass(frozen=True)
class ProviderStatus:
    state: str
    # Public reason: safe for the unauthenticated /api/health (no upstream error
    # bodies, no model ids, no secrets).
    reason: str = ""
    # Diagnostic detail: may quote the upstream error body. Logs only, never served.
    detail: str = ""
    category: str = ""  # ok | config | auth | billing | not_found | rejected | transient
    checked_at: float = 0.0
    next_probe_at: float | None = None
    failures: int = 0  # consecutive transient validation failures (the backoff step)


def model_is_served(model: str, served: set[str]) -> bool:
    """Exact match, or an alias that resolves to a dated snapshot
    (`claude-x-4` listed as `claude-x-4-20250101`)."""
    if model in served:
        return True
    pattern = re.compile(re.escape(model) + r"-\d{8}")
    return any(pattern.fullmatch(m) for m in served)


class ProviderRegistry:
    """Builds the configured providers, validates them, and answers "which providers
    may see this data class right now?".

    Validation = the configured model is LISTED by the provider AND one 1-token probe
    call SUCCEEDS. Listing alone isn't enough: accounts can list models they can't
    pay for (Cerebras returns 402) or can't call (NVIDIA returns 404).

    Probes happen only at startup and when re-enabling a transiently-failed provider.
    Nothing polls healthy providers, and permanent failures are never re-probed.
    """

    def __init__(
        self,
        config: RoutingConfig,
        *,
        env: Mapping[str, str] | None = None,
        factory: Callable[[ProviderSpec, ProviderSettings], BaseLLMProvider] = build_provider,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.config = config
        self._env = os.environ if env is None else env
        self._factory = factory
        self._clock = clock
        self._sleep = sleep
        self._cooldown_seconds = cooldown_seconds
        self._lock = threading.RLock()
        self._handles: dict[str, ProviderHandle] = {}
        self._status: dict[str, ProviderStatus] = {
            pid: ProviderStatus(STATE_UNKNOWN, "not validated yet") for pid in self.referenced_ids()
        }
        self._cooldown_until: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- introspection

    def referenced_ids(self) -> list[str]:
        ids: list[str] = []
        for pid in (self.config.primary, self.config.fallback, *self.config.sample):
            if pid and pid not in ids:
                ids.append(pid)
        return ids

    def role(self, pid: str) -> str:
        if pid == self.config.primary:
            return "primary"
        if pid == self.config.fallback:
            return "fallback"
        return "sample" if pid in self.config.sample else "unused"

    def status(self, pid: str) -> ProviderStatus:
        with self._lock:
            return self._status.get(pid, ProviderStatus(STATE_DISABLED, "not configured", category="config"))

    def describe(self) -> str:
        parts = []
        for role, pid in (("primary", self.config.primary), ("fallback", self.config.fallback)):
            if pid:
                parts.append(f"uploads/{role}={pid}[{self.status(pid).state}]")
        for pid in self.config.sample:
            parts.append(f"sample={pid}[{self.status(pid).state}]")
        return ", ".join(parts) or "no providers configured"

    def _count_ok(self, pids) -> int:
        with self._lock:
            return sum(
                1 for pid in pids
                if pid and pid in self._handles and self._status.get(pid, ProviderStatus(STATE_UNKNOWN)).state == STATE_OK
            )

    def valid_paid_count(self) -> int:
        """Paid providers (primary/fallback) that passed validation."""
        return self._count_ok((self.config.primary, self.config.fallback))

    def valid_sample_count(self) -> int:
        """Free sample providers that passed validation."""
        return self._count_ok(self.config.sample)

    def max_call_timeout_seconds(self) -> float:
        """The longest per-call HTTP timeout of any configured provider (0 if none).
        Read-only; the web client derives its chat timeout from it."""
        with self._lock:
            return max((h.settings.timeout_seconds for h in self._handles.values()), default=0.0)

    def snapshot(self) -> list[dict]:
        """Per-provider state and public reason, for /api/health. Never includes the
        diagnostic detail (upstream bodies), model ids, or anything from the env."""
        now = self._clock()
        out = []
        for pid in self.referenced_ids():
            status = self.status(pid)
            reason = status.reason
            if status.state == STATE_RETRYING and status.next_probe_at is not None:
                reason = f"{reason}; next probe in {max(0, int(status.next_probe_at - now))}s"
            out.append({"id": pid, "role": self.role(pid), "tier": SPECS[pid].tier, "state": status.state, "reason": reason})
        return out

    # -- validation

    def validate_all(self) -> None:
        for error in self.config.errors:
            logger.error("PROVIDER CONFIG ERROR: %s", error)
        ids = self.referenced_ids()
        if ids:
            # Independent network round-trips: validate concurrently so startup (and the
            # platform's first health check) isn't the sum of every provider's latency.
            with ThreadPoolExecutor(max_workers=len(ids), thread_name_prefix="provider-validate") as pool:
                list(pool.map(self._validate_safely, ids))
        logger.info("provider routing: %s", self.describe())
        if self.valid_sample_count() == 0:
            logger.warning(
                "SAMPLE FLOW UNAVAILABLE: no free provider validated (%s). The sample contract reports "
                "'temporarily unavailable' (it never falls back to the paid providers) until one does.",
                ", ".join(self.config.sample) or "none configured",
            )
        if self.valid_paid_count() == 0:
            logger.error("UPLOADS UNAVAILABLE: no paid provider")

    def validate(self, pid: str) -> ProviderStatus:
        """List models, confirm the configured one is there, then send exactly ONE
        1-token probe. The probe is never retried within a validation: a transient
        failure schedules the next attempt on the backoff schedule instead."""
        spec = SPECS[pid]
        try:
            settings = load_settings(spec, self._env)
            provider = self._factory(spec, settings)
        except (ConfigError, ValueError) as exc:
            return self._disable(pid, "config", f"misconfigured: {exc}", f"misconfigured: {exc}")

        with self._lock:
            # Routability is decided by state, not by the presence of a handle.
            self._handles[pid] = ProviderHandle(pid, spec.vendor, spec.tier, settings.model, provider, settings)

        try:
            served = self._list_models_with_retries(provider)
        except ProviderError as exc:
            return self._validation_failure(pid, exc, stage="model list")

        if not model_is_served(settings.model, served):
            examples = ", ".join(sorted(served)[:8])
            return self._disable(
                pid, "not_found",
                "configured model is not served by this provider",
                f"configured model {settings.model!r} is not served by this account "
                f"({len(served)} models listed, e.g. {examples})",
            )

        try:
            provider.probe()
        except ProviderError as exc:
            return self._validation_failure(pid, exc, stage="probe")
        return self._mark_ok(pid, f"model {settings.model!r} listed and 1-token probe succeeded")

    def _validate_safely(self, pid: str) -> None:
        try:
            self.validate(pid)
        except Exception as exc:  # noqa: BLE001 - one provider's bug must not stop the others
            logger.exception("provider validation crashed provider=%s", pid)
            self._retry_later(pid, "validation error", f"validation crashed: {type(exc).__name__}: {exc}")

    def _list_models_with_retries(self, provider: BaseLLMProvider, attempts: int = 3) -> set[str]:
        """Listing is free (not a completion), so a transient failure here gets a few
        quick retries before counting as a failed validation."""
        for attempt in range(attempts):
            try:
                return provider.list_models()
            except ProviderError as exc:
                if not exc.retryable or attempt == attempts - 1:
                    raise
                self._sleep(min(1.0 * 2**attempt, 4.0))
        raise AssertionError("unreachable")  # pragma: no cover

    def _validation_failure(self, pid: str, exc: ProviderError, *, stage: str) -> ProviderStatus:
        category = _CATEGORY_BY_KIND.get(exc.kind, "rejected")
        http = f"HTTP {exc.status}" if exc.status is not None else "timeout/network error"
        # Scrubbed again here (idempotent) so a provider that forgot to clean its body
        # can never put a key-shaped token into the log.
        detail = f"{stage} failed ({http}, {exc.kind}): {clean_error_body(exc.body or exc)}"
        if category == "transient":
            return self._retry_later(pid, f"temporarily unavailable ({http}) during {stage}", detail)
        return self._disable(pid, category, f"{_PUBLIC_LABELS[category]} ({http}) during {stage}", detail)

    # -- state transitions

    def _disable(self, pid: str, category: str, public: str, detail: str) -> ProviderStatus:
        with self._lock:
            previous = self._status.get(pid)
            status = ProviderStatus(
                STATE_DISABLED, f"{public}; disabled until restart", detail, category, self._clock(), None,
                previous.failures if previous else 0,
            )
            self._status[pid] = status
            # Checked under the lock so exactly one thread sees the last working paid
            # provider go down (e.g. a tripped spend limit mid-day).
            uploads_just_lost = (
                previous is not None and previous.state == STATE_OK
                and pid in (self.config.primary, self.config.fallback)
                and self.valid_paid_count() == 0
            )
        if previous is None or previous.state != STATE_DISABLED:
            # Exactly one WARNING: a permanent failure is never re-probed, so after
            # this line the provider stays quiet until the process restarts.
            logger.warning("PROVIDER DISABLED until restart: provider=%s reason=%s: %s", pid, category, detail)
        if uploads_just_lost:
            logger.error("UPLOADS UNAVAILABLE: no paid provider")
        return status

    def _retry_later(self, pid: str, public: str, detail: str) -> ProviderStatus:
        now = self._clock()
        with self._lock:
            previous = self._status.get(pid)
            failures = (previous.failures if previous is not None and previous.state == STATE_RETRYING else 0) + 1
            delay = REPROBE_BACKOFF_SECONDS[min(failures, len(REPROBE_BACKOFF_SECONDS)) - 1]
            status = ProviderStatus(STATE_RETRYING, public, detail, "transient", now, now + delay, failures)
            self._status[pid] = status
        logger.warning(
            "PROVIDER UNAVAILABLE provider=%s (transient, failed validation #%d): %s; next probe in %ds",
            pid, failures, detail, int(delay),
        )
        return status

    def _mark_ok(self, pid: str, detail: str) -> ProviderStatus:
        with self._lock:
            previous = self._status.get(pid)
            status = ProviderStatus(STATE_OK, "validated: model listed and probe succeeded", detail, "ok", self._clock(), None, 0)
            self._status[pid] = status
        if previous is None or previous.state != STATE_OK:
            recovered = f" (recovered after {previous.failures} failed validation(s))" if previous and previous.failures else ""
            logger.info("provider ready provider=%s: %s%s", pid, detail, recovered)
        return status

    # -- runtime feedback (from ResilientProvider)

    def report_runtime_failure(self, pid: str, error: ProviderError) -> None:
        """A real request to `pid` failed for good (after its retries).

        - auth / billing / not_found: the account can't use this provider, so it is
          disabled until restart (one WARNING, then quiet). This is what ends the old
          "the model list says ok, every request says 402" flapping.
        - busy (429 / 5xx / timeout): NOT disabled and NOT probed. The provider only
          goes to the back of the failover order for a short cooldown, so one
          rate-limit blip can't take the only paid provider out for minutes.
        - bad_request: the request itself was wrong; the provider is fine.
        """
        if error.kind == "busy":
            with self._lock:
                self._cooldown_until[pid] = self._clock() + self._cooldown_seconds
            return
        category = _CATEGORY_BY_KIND.get(error.kind)
        if category in {"auth", "billing", "not_found"}:
            http = f"HTTP {error.status}" if error.status is not None else "no status"
            self._disable(
                pid, category, f"{_PUBLIC_LABELS[category]} ({http}) at runtime",
                f"runtime request failed ({http}, {error.kind}): {clean_error_body(error.body or error)}",
            )

    def record_success(self, pid: str) -> None:
        with self._lock:
            self._cooldown_until.pop(pid, None)

    def in_cooldown(self, pid: str) -> bool:
        with self._lock:
            return self._cooldown_until.get(pid, 0.0) > self._clock()

    # -- routing

    def _usable(self, pid: str | None) -> ProviderHandle | None:
        if not pid:
            return None
        with self._lock:
            handle = self._handles.get(pid)
            status = self._status.get(pid)
        if handle is None or status is None or status.state != STATE_OK:
            return None
        return handle

    def routable_handles(self, data_class: DataClass) -> list[ProviderHandle]:
        """Ordered providers allowed to serve `data_class` right now (validated ones only).

        USER data: the paid primary, then the paid fallback. SAMPLE data: the free
        sample providers in their configured order. The two never mix — an empty
        result means "unavailable", not "try the other tier".
        """
        if data_class is DataClass.USER:
            chain = [h for h in (self._usable(self.config.primary), self._usable(self.config.fallback)) if h]
            chain = chain[:MAX_USER_CHAIN]
        else:
            chain = [h for h in (self._usable(pid) for pid in self.config.sample) if h]
            chain = chain[:MAX_SAMPLE_CHAIN]
        for handle in chain:
            check_policy(data_class, handle)
        return chain

    # -- cost

    @staticmethod
    def estimate_cost(handle: ProviderHandle, usage: Usage) -> float:
        s = handle.settings
        return usage.input_tokens / 1e6 * s.price_input_per_mtok + usage.output_tokens / 1e6 * s.price_output_per_mtok

    # -- background re-probing (the ONLY background provider activity)

    def reprobe_due(self) -> list[str]:
        """Re-validate every RETRYING provider whose backoff timer has expired.
        Healthy providers are never re-probed and permanently disabled ones never come
        back without a restart: free-tier daily request limits can't absorb polling."""
        now = self._clock()
        with self._lock:
            due = [
                pid for pid in self.referenced_ids()
                if (s := self._status.get(pid)) is not None
                and s.state == STATE_RETRYING and s.next_probe_at is not None and s.next_probe_at <= now
            ]
        for pid in due:
            self._validate_safely(pid)
        return due

    def start_background_reprobing(self, poll_seconds: float = 5.0) -> None:
        if self._thread and self._thread.is_alive():
            return

        def loop() -> None:
            while not self._stop.wait(poll_seconds):
                try:
                    self.reprobe_due()
                except Exception:  # noqa: BLE001 - never let the re-probe thread die
                    logger.exception("provider re-probe loop failed; continuing")

        self._thread = threading.Thread(target=loop, name="provider-reprobe", daemon=True)
        self._thread.start()

    def stop_background_reprobing(self) -> None:
        self._stop.set()
