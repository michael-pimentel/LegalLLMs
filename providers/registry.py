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
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Mapping

from .anthropic_provider import AnthropicProvider
from .base import BaseLLMProvider, ProviderError, Usage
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

@dataclass(frozen=True)
class ProviderHandle:
    id: str
    vendor: str
    tier: str
    model: str
    provider: BaseLLMProvider
    settings: ProviderSettings


@dataclass
class ProviderStatus:
    state: str  # "ok" | "unknown" (not yet verified) | "disabled"
    reason: str = ""
    checked_at: float = 0.0


def model_is_served(model: str, served: set[str]) -> bool:
    """Exact match, or an alias that resolves to a dated snapshot
    (`claude-x-4` listed as `claude-x-4-20250101`)."""
    if model in served:
        return True
    pattern = re.compile(re.escape(model) + r"-\d{8}")
    return any(pattern.fullmatch(m) for m in served)


class ProviderRegistry:
    """Builds the configured providers, verifies each one's model is actually
    served, and answers "which providers may see this data class right now?"."""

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
            pid: ProviderStatus("unknown", "not validated yet") for pid in self.referenced_ids()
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

    def status(self, pid: str) -> ProviderStatus:
        with self._lock:
            return self._status.get(pid, ProviderStatus("disabled", "not configured"))

    def describe(self) -> str:
        parts = []
        for role, pid in (("primary", self.config.primary), ("fallback", self.config.fallback)):
            if pid:
                parts.append(f"uploads/{role}={pid}[{self.status(pid).state}]")
        for pid in self.config.sample:
            parts.append(f"sample={pid}[{self.status(pid).state}]")
        return ", ".join(parts) or "no providers configured"

    def valid_paid_count(self) -> int:
        """Paid providers (primary/fallback) whose model was verified as served."""
        with self._lock:
            return sum(
                1 for pid in (self.config.primary, self.config.fallback)
                if pid and pid in self._handles and self._status[pid].state == "ok"
            )

    # -- validation

    def validate_all(self) -> None:
        for error in self.config.errors:
            logger.error("PROVIDER CONFIG ERROR: %s", error)
        for pid in self.referenced_ids():
            self.validate(pid)
        logger.info("provider routing: %s", self.describe())
        if not self.routable_handles(DataClass.SAMPLE):
            logger.warning(
                "SAMPLE FLOW UNAVAILABLE: no usable free provider (%s). The sample contract will report "
                "'temporarily unavailable'; it never falls back to the paid providers.",
                ", ".join(self.config.sample) or "none configured",
            )
        if self.valid_paid_count() == 0:
            logger.error("NO VALID PAID PROVIDER: uploaded-document questions cannot be answered until this is fixed")

    def validate(self, pid: str) -> ProviderStatus:
        spec = SPECS[pid]
        log_level = logging.ERROR if spec.tier == TIER_PAID else logging.WARNING
        try:
            settings = load_settings(spec, self._env)
            provider = self._factory(spec, settings)
        except (ConfigError, ValueError) as exc:
            return self._set(pid, "disabled", f"misconfigured: {exc}", log_level)

        handle = ProviderHandle(pid, spec.vendor, spec.tier, settings.model, provider, settings)
        try:
            served = self._list_models_with_retries(provider)
        except ProviderError as exc:
            with self._lock:
                self._handles[pid] = handle
            if exc.kind in {"auth", "billing"}:
                return self._set(pid, "disabled", f"model list rejected (HTTP {exc.status}, {exc.kind}): {exc.body}", log_level)
            return self._set(pid, "unknown", f"could not verify the model list ({exc.kind}, HTTP {exc.status}): {exc.body}", logging.WARNING)

        if not model_is_served(settings.model, served):
            sample = ", ".join(sorted(served)[:8])
            with self._lock:
                self._handles.pop(pid, None)
            return self._set(
                pid, "disabled",
                f"configured model {settings.model!r} is not served by this account "
                f"({len(served)} models listed, e.g. {sample})", log_level,
            )
        with self._lock:
            self._handles[pid] = handle
        return self._set(pid, "ok", f"model {settings.model!r} verified", logging.INFO)

    def _list_models_with_retries(self, provider: BaseLLMProvider, attempts: int = 3) -> set[str]:
        for attempt in range(attempts):
            try:
                return provider.list_models()
            except ProviderError as exc:
                if not exc.retryable or attempt == attempts - 1:
                    raise
                self._sleep(min(1.0 * 2**attempt, 4.0))
        raise AssertionError("unreachable")  # pragma: no cover

    def _set(self, pid: str, state: str, reason: str, level: int) -> ProviderStatus:
        status = ProviderStatus(state, reason, self._clock())
        with self._lock:
            previous = self._status.get(pid)
            self._status[pid] = status
        if state == "disabled":
            logger.log(level, "PROVIDER DISABLED provider=%s: %s", pid, reason)
        elif state == "unknown":
            logger.log(level, "PROVIDER UNVERIFIED provider=%s: %s", pid, reason)
        elif previous is None or previous.state != "ok":
            logger.log(level, "provider ready provider=%s: %s", pid, reason)
        return status

    # -- runtime health (fed by ResilientProvider)

    def mark_invalid(self, pid: str, reason: str) -> None:
        self._set(pid, "disabled", reason, logging.ERROR)

    def record_failure(self, pid: str) -> None:
        with self._lock:
            self._cooldown_until[pid] = self._clock() + self._cooldown_seconds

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
        if handle is None or status is None or status.state == "disabled":
            return None
        return handle

    def routable_handles(self, data_class: DataClass) -> list[ProviderHandle]:
        """Ordered providers allowed to serve `data_class` right now.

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

    # -- background re-validation (models get retired while the app runs)

    def start_background_revalidation(self, *, ok_interval: float = 900.0, bad_interval: float = 60.0) -> None:
        if self._thread and self._thread.is_alive():
            return

        def loop() -> None:
            while not self._stop.wait(15.0):
                for pid in self.referenced_ids():
                    status = self.status(pid)
                    interval = ok_interval if status.state == "ok" else bad_interval
                    if self._clock() - status.checked_at >= interval:
                        try:
                            self.validate(pid)
                        except Exception:  # noqa: BLE001 - never let the checker thread die
                            logger.exception("provider re-validation crashed provider=%s", pid)

        self._thread = threading.Thread(target=loop, name="provider-revalidation", daemon=True)
        self._thread.start()

    def stop_background_revalidation(self) -> None:
        self._stop.set()
