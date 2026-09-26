from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolSpec:
    """Provider-agnostic description of a callable tool (JSON-schema parameters)."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    """Token usage of one provider call, as reported by the provider (or, when
    the provider reports nothing, a conservative estimate — see `estimated`)."""

    input_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class LLMResponse:
    """Normalized result of a completion call.

    stop_reason is "tool_use" when the model wants to call one or more tools
    before it can produce a final answer — callers must check tool_calls
    rather than assuming text alone is the full response. "max_tokens" means
    the output cap was hit (which, for reasoning models, can leave `text`
    empty because the reasoning consumed the budget).
    """

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: Usage | None = None


class ProviderError(Exception):
    """A provider call failed. `kind` drives what the caller does next:

    - "busy":        429 / 5xx / timeout / connection error / garbled body.
                     Transient — retry with backoff, then fail over.
    - "auth":        401/403 (bad or revoked key). Not retryable; fail over.
    - "not_found":   404 (the configured model isn't served). Not retryable; fail over.
    - "billing":     out of credit/quota. Not retryable; fail over.
    - "bad_request": 400/413/422 — the request itself is wrong, so the other
                     provider would reject it too. Not retryable; no failover.

    `body` is the (truncated) upstream error body. It comes from the provider,
    not from us — request payloads (which hold contract text) are never put in
    an exception.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        status: int | None = None,
        body: str = "",
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.body = body
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind == "busy"

    @property
    def failover_eligible(self) -> bool:
        return self.kind in {"busy", "auth", "not_found", "billing"}


class ProviderUnavailable(Exception):
    """Every provider in the chain failed. `busy` is True when the failures
    were transient (the user should just retry), False when they weren't."""

    def __init__(self, message: str, *, busy: bool, last_error: ProviderError | None = None) -> None:
        super().__init__(message)
        self.busy = busy
        self.last_error = last_error


# Billing problems that some APIs report as 400/403/429 instead of 402. "usage limit"
# covers a spend limit set in a provider's console ("You have reached your specified
# API usage limits") when it isn't reported as a 402 billing_error.
_BILLING_MARKERS = (
    "insufficient_quota", "credit balance", "billing", "exceeded your current quota",
    "payment required", "usage limit",
)

_ERROR_BODY_LIMIT = 500

# Key-shaped tokens (OpenAI/Anthropic sk-..., Groq gsk_..., NVIDIA nvapi-..., Cerebras
# csk-..., Hugging Face hf_..., bearer tokens). Upstream error bodies sometimes echo a
# (partially masked) key; they are logged, so they are scrubbed first.
_SECRET_RE = re.compile(r"\b(?:sk-ant-|sk-proj-|sk-|gsk_|nvapi-|csk-|hf_)[A-Za-z0-9_\-*.]{6,}")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-*]{8,}")


def clean_error_body(body: Any) -> str:
    """Collapse whitespace, scrub key-shaped tokens, and truncate an upstream error
    body for logging."""
    text = " ".join(str(body or "").split())
    text = _SECRET_RE.sub("[redacted-key]", text)
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    return text[:_ERROR_BODY_LIMIT]


def classify_status(status: int, body: str = "") -> str:
    lowered = body.lower()
    if status == 402 or (status in {400, 403, 429} and any(m in lowered for m in _BILLING_MARKERS)):
        return "billing"
    if status in {401, 403}:
        return "auth"
    if status == 404:
        return "not_found"
    if status in {408, 409, 425, 429} or status >= 500:
        return "busy"
    if "overloaded" in lowered:  # an "overloaded" body under a 4xx is still transient
        return "busy"
    return "bad_request"


def parse_retry_after(value: str | None, *, cap: float = 30.0) -> float | None:
    """Retry-After as seconds (the HTTP-date form is ignored), capped so an
    upstream can't park a request thread for minutes."""
    if not value:
        return None
    try:
        return max(0.0, min(float(value), cap))
    except ValueError:
        return None


class BaseLLMProvider(ABC):
    """Abstract base class for concrete LLM provider implementations."""

    model: str = "unknown"

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        """Run one completion turn.

        messages follows the {"role": "user"|"assistant", "content": ...}
        shape so multi-turn tool loops (assistant tool call -> tool result ->
        assistant final answer) can be represented uniformly across providers.

        Implementations raise ProviderError for every upstream failure.
        """
        raise NotImplementedError

    def list_models(self) -> set[str]:
        """Model ids this provider lists for the account. Used at startup to verify
        the configured model exists. Being listed does NOT prove the account can
        call it (see probe())."""
        raise NotImplementedError

    def probe(self) -> Usage:
        """Send one minimal completion (1 output token, no tools) and return its
        usage. Proves the account can actually call the configured model: models
        can be listed yet unpayable (HTTP 402) or uncallable (HTTP 404). Any HTTP
        success counts, even an empty or truncated reply. Raises ProviderError."""
        raise NotImplementedError
