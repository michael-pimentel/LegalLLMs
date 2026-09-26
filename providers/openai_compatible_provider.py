from __future__ import annotations

import json
import os
import uuid
from threading import Lock
from typing import Any

import requests

from .base import (
    BaseLLMProvider,
    LLMResponse,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    classify_status,
    clean_error_body,
    parse_retry_after,
)
from .rate_limiter import RateLimitExceeded, TokenRateLimiter

# The longest a request will wait for room in the local token budget before giving
# up so the router can fail over to another provider instead of sleeping.
LIMITER_MAX_WAIT_SECONDS = float(os.getenv("LIMITER_MAX_WAIT_SECONDS", "5"))

# Shared per-label limiters so throttling applies across the many short-lived
# provider instances created over the life of the process, not just within a
# single request.
_RATE_LIMITERS: dict[str, TokenRateLimiter] = {}
_RATE_LIMITERS_LOCK = Lock()

_TRIM_MARKER = "[earlier tool output omitted to stay within the token budget]"

_CONNECT_TIMEOUT_SECONDS = 5.0
_LIST_MODELS_TIMEOUT_SECONDS = 15.0


def _estimate_tokens(text: str) -> int:
    """Rough ~4-chars-per-token estimate. Only used to decide whether to trim
    context or wait before sending, and as a conservative stand-in when a
    provider reports no usage; the rate limiter is corrected afterwards with
    the real usage the API reports."""
    return max(1, (len(text) + 3) // 4)


def _trim_to_budget(messages: list[dict[str, Any]], token_budget: int) -> list[dict[str, Any]]:
    """Drop the oldest tool-result content first. The agent loop resends the
    full running history on every tool-calling iteration, so old tool output
    is what balloons a multi-step question past the token budget while being
    the least useful part of the context for producing the final answer."""
    trimmed = list(messages)
    protect_from = max(len(trimmed) - 2, 0)  # keep the latest exchange intact
    for idx in range(protect_from):
        if _estimate_tokens(json.dumps(trimmed)) <= token_budget:
            break
        msg = trimmed[idx]
        if msg.get("role") == "tool" and msg.get("content") and msg["content"] != _TRIM_MARKER:
            trimmed[idx] = {**msg, "content": _TRIM_MARKER}
    return trimmed


def _to_openai_messages(messages: list[dict[str, Any]], system_prompt: str | None) -> list[dict[str, Any]]:
    """Translate canonical {role, content, tool_calls?, tool_call_id?} messages
    into the OpenAI chat/completions message format."""
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = msg["role"]
        if role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": msg["tool_call_id"],
                "content": msg["content"],
            })
            continue

        if role == "assistant" and msg.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": msg.get("content") or None,
                "tool_calls": [
                    {
                        "id": call.id if isinstance(call, ToolCall) else call["id"],
                        "type": "function",
                        "function": {
                            "name": call.name if isinstance(call, ToolCall) else call["name"],
                            "arguments": json.dumps(call.arguments if isinstance(call, ToolCall) else call["arguments"]),
                        },
                    }
                    for call in msg["tool_calls"]
                ],
            })
            continue

        out.append({"role": role, "content": msg["content"]})
    return out


def _http_error(response: requests.Response) -> ProviderError:
    try:
        body = clean_error_body(response.text)
    except Exception:  # noqa: BLE001 - a broken body must not mask the status
        body = ""
    status = response.status_code
    headers = getattr(response, "headers", None) or {}
    return ProviderError(
        f"HTTP {status} from provider",
        kind=classify_status(status, body),
        status=status,
        body=body,
        retry_after=parse_retry_after(headers.get("Retry-After")),
    )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Provider for any backend exposing an OpenAI-compatible /chat/completions
    endpoint (Groq, NVIDIA NIM, OpenAI, DeepSeek, ...) — configured purely by
    base_url + api_key + model, so adding a new such backend never requires a
    new provider class."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        label: str = "openai-compatible",
        *,
        max_output_tokens: int = 1024,
        max_tokens_param: str = "max_tokens",
        timeout_seconds: float = 30.0,
        max_total_tokens: int | None = None,
        tokens_per_minute: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.label = label
        self.max_output_tokens = max_output_tokens
        self.max_tokens_param = max_tokens_param
        self.timeout_seconds = timeout_seconds
        self.max_total_tokens = max_total_tokens
        if not self.api_key:
            raise ValueError(f"An API key is required for provider '{label}'")
        if not self.model:
            raise ValueError(f"A model is required for provider '{label}'")

        self.rate_limiter: TokenRateLimiter | None = None
        if tokens_per_minute:
            with _RATE_LIMITERS_LOCK:
                if label not in _RATE_LIMITERS:
                    _RATE_LIMITERS[label] = TokenRateLimiter(tokens_per_minute)
                self.rate_limiter = _RATE_LIMITERS[label]

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def list_models(self) -> set[str]:
        try:
            response = requests.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=(_CONNECT_TIMEOUT_SECONDS, _LIST_MODELS_TIMEOUT_SECONDS),
            )
        except (requests.RequestException, OSError) as exc:
            raise ProviderError(f"Could not reach {self.label} to list models: {type(exc).__name__}", kind="busy") from exc
        if response.status_code >= 400:
            raise _http_error(response)
        try:
            data = response.json()
            entries = data["data"] if isinstance(data, dict) else data
            ids = {str(entry["id"]) for entry in entries}
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError(f"Unparseable model list from {self.label}", kind="busy") from exc
        # Gemini's OpenAI-compatible endpoint prefixes ids with "models/".
        return {i.removeprefix("models/") for i in ids}

    def probe(self) -> Usage:
        """One 1-token completion, no tools, no system prompt. Bypasses the local
        token limiter: it's a single tiny request and only runs at startup or when
        re-enabling a provider. Any 2xx with a `choices` array counts as success —
        reasoning models legitimately return empty content at a 1-token cap."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            self.max_tokens_param: 1,
        }
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=(_CONNECT_TIMEOUT_SECONDS, self.timeout_seconds),
            )
        except (requests.RequestException, OSError) as exc:
            raise ProviderError(f"{self.label} probe failed: {type(exc).__name__}", kind="busy") from exc
        if response.status_code >= 400:
            raise _http_error(response)
        try:
            data = response.json()
            if not isinstance(data["choices"], list) or not data["choices"]:
                raise ValueError("empty choices")
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError(
                f"Unparseable probe response from {self.label}",
                kind="busy",
                status=response.status_code,
                body=clean_error_body(getattr(response, "text", "")),
            ) from exc
        usage = data.get("usage") or {}
        return Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_openai_messages(messages, system_prompt),
            # Always capped: an uncapped completion is an uncapped bill.
            self.max_tokens_param: self.max_output_tokens,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        if self.max_total_tokens:
            prompt_budget = max(self.max_total_tokens - self.max_output_tokens, 512)
            payload["messages"] = _trim_to_budget(payload["messages"], prompt_budget)

        estimated_input = _estimate_tokens(json.dumps(payload))
        reservation = None
        if self.rate_limiter:
            try:
                reservation = self.rate_limiter.acquire(
                    estimated_input + self.max_output_tokens, max_wait=LIMITER_MAX_WAIT_SECONDS
                )
            except RateLimitExceeded as exc:
                # Our own throttle, not the provider's 429: same handling (transient,
                # failover-eligible), but we know how long the wait would be.
                raise ProviderError(
                    f"{self.label} local token budget spent",
                    kind="busy",
                    status=429,
                    body=f"local rate limit: about {exc.wait:.0f}s until the token window has room",
                    retry_after=exc.wait,
                ) from exc

        def _release() -> None:
            if reservation is not None and self.rate_limiter is not None:
                self.rate_limiter.record_actual(reservation, 0)

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=(_CONNECT_TIMEOUT_SECONDS, self.timeout_seconds),
            )
        except (requests.RequestException, OSError) as exc:
            _release()
            raise ProviderError(
                f"{self.label} request failed: {type(exc).__name__}", kind="busy"
            ) from exc

        if response.status_code >= 400:
            _release()
            raise _http_error(response)

        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            _release()
            raise ProviderError(
                f"Unparseable response from {self.label}",
                kind="busy",
                status=response.status_code,
                body=clean_error_body(getattr(response, "text", "")),
            ) from exc

        raw_usage = data.get("usage") or {}
        if raw_usage.get("prompt_tokens") is not None or raw_usage.get("completion_tokens") is not None:
            usage = Usage(
                input_tokens=int(raw_usage.get("prompt_tokens") or 0),
                output_tokens=int(raw_usage.get("completion_tokens") or 0),
            )
        else:
            # No usage reported: assume the worst reasonable case rather than
            # zero, so cost controls never under-count.
            usage = Usage(
                input_tokens=estimated_input,
                output_tokens=_estimate_tokens(message.get("content") or ""),
                estimated=True,
            )

        if reservation is not None and self.rate_limiter is not None:
            self.rate_limiter.record_actual(reservation, usage.total_tokens)

        tool_calls: list[ToolCall] = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            raw_arguments = function.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            except json.JSONDecodeError:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(ToolCall(
                id=call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                name=function["name"],
                arguments=arguments,
            ))

        if tool_calls:
            stop_reason = "tool_use"
        elif choice.get("finish_reason") == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        return LLMResponse(
            text=message.get("content") or "",
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
        )
