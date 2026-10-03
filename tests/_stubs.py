"""Shared test doubles: scripted providers and a registry wired to them."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from providers.base import BaseLLMProvider, LLMResponse, ProviderError, Usage
from providers.registry import ProviderRegistry, load_routing_config


def hash_embedding(text: str, dim: int = 256) -> list[float]:
    """A deterministic, network-free stand-in for the embedding model in tests (bag of
    hashed words). Production has no such fallback: it's local model or 503."""
    vector = [0.0] * dim
    for token in re.findall(r"[A-Za-z0-9]{2,}", text.lower()):
        vector[int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector

# A complete, valid routing environment: paid primary + fallback (different vendors),
# and the three free sample providers. Every provider has its model and (if paid) prices.
BASE_ENV: dict[str, str] = {
    "PRIMARY_PROVIDER": "anthropic",
    "FALLBACK_PROVIDER": "openai",
    "SAMPLE_PROVIDERS": "groq,nvidia,cerebras",
    "ANTHROPIC_API_KEY": "k-anthropic",
    "ANTHROPIC_MODEL": "claude-test",
    "ANTHROPIC_PRICE_INPUT_PER_MTOK": "3",
    "ANTHROPIC_PRICE_OUTPUT_PER_MTOK": "15",
    "OPENAI_API_KEY": "k-openai",
    "OPENAI_MODEL": "gpt-test",
    "OPENAI_PRICE_INPUT_PER_MTOK": "1",
    "OPENAI_PRICE_OUTPUT_PER_MTOK": "5",
    "GROQ_API_KEY": "k-groq",
    "GROQ_MODEL": "groq-test",
    "NVIDIA_API_KEY": "k-nvidia",
    "NVIDIA_MODEL": "nvidia-test",
    "CEREBRAS_API_KEY": "k-cerebras",
    "CEREBRAS_MODEL": "cerebras-test",
}

MODELS = {
    "anthropic": "claude-test",
    "openai": "gpt-test",
    "groq": "groq-test",
    "nvidia": "nvidia-test",
    "cerebras": "cerebras-test",
}


def answer(text: str = "The term is one year.", *, input_tokens: int = 100, output_tokens: int = 20, stop: str = "end_turn") -> LLMResponse:
    """A plain final answer (with an empty CITATIONS line, like a model would emit)."""
    return LLMResponse(text=f"{text}\nCITATIONS:", usage=Usage(input_tokens, output_tokens), stop_reason=stop)


def busy(status: int = 503, body: str = "overloaded", retry_after: float | None = None) -> ProviderError:
    return ProviderError(f"HTTP {status}", kind="busy", status=status, body=body, retry_after=retry_after)


def failure(kind: str, status: int = 400, body: str = "nope") -> ProviderError:
    return ProviderError(f"HTTP {status}", kind=kind, status=status, body=body)


class StubProvider(BaseLLMProvider):
    """Returns/raises one scripted step per call. With no script left it answers
    with a default answer, so tests only script what they care about."""

    def __init__(self, model: str = "stub-model", script: list[Any] | None = None, served: set[str] | None = None) -> None:
        self.model = model
        self.script = list(script or [])
        self.calls: list[dict[str, Any]] = []
        self.served = served if served is not None else {model}
        self.list_error: Exception | None = None
        self.list_calls = 0
        # Probe outcomes: `probe_script` is consumed one entry per probe (an Exception
        # to raise, or None for success); once it's empty, `probe_error` (if set) is
        # raised on every probe, otherwise the probe succeeds.
        self.probe_script: list[Exception | None] = []
        self.probe_error: Exception | None = None
        self.probe_calls = 0

    def complete(self, messages, *, system_prompt=None, tools=None) -> LLMResponse:
        self.calls.append({"messages": messages, "system_prompt": system_prompt, "tools": tools})
        step = self.script.pop(0) if self.script else answer()
        if isinstance(step, Exception):
            raise step
        return step

    def list_models(self) -> set[str]:
        self.list_calls += 1
        if self.list_error is not None:
            raise self.list_error
        return set(self.served)

    def probe(self) -> Usage:
        self.probe_calls += 1
        if self.probe_script:
            outcome = self.probe_script.pop(0)
            if outcome is not None:
                raise outcome
            return Usage(5, 1)
        if self.probe_error is not None:
            raise self.probe_error
        return Usage(5, 1)


class FakeClock:
    """Manually advanced monotonic clock for backoff tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_stubs(**scripts: list[Any]) -> dict[str, StubProvider]:
    """One stub per routable provider id; pass `anthropic=[...]` etc. to script them."""
    return {pid: StubProvider(model, scripts.get(pid)) for pid, model in MODELS.items()}


def make_registry(
    stubs: dict[str, StubProvider] | None = None,
    env: dict[str, str] | None = None,
    *,
    validate: bool = True,
    clock=None,
) -> ProviderRegistry:
    stubs = stubs if stubs is not None else make_stubs()
    env = dict(BASE_ENV if env is None else env)
    extra = {"clock": clock} if clock is not None else {}
    registry = ProviderRegistry(
        load_routing_config(env),
        env=env,
        factory=lambda spec, settings: stubs[spec.id],
        sleep=lambda _seconds: None,
        **extra,
    )
    if validate:
        registry.validate_all()
    return registry
