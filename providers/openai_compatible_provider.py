from __future__ import annotations

import json
import uuid
from threading import Lock
from typing import Any

import requests

from .base import BaseLLMProvider, LLMResponse, ToolCall, ToolSpec
from .rate_limiter import TokenRateLimiter

# Shared per-label limiters so throttling applies across the many short-lived
# provider instances server.py creates (one per /api/chat request), not just
# within a single request's lifetime.
_RATE_LIMITERS: dict[str, TokenRateLimiter] = {}
_RATE_LIMITERS_LOCK = Lock()

_TRIM_MARKER = "[earlier tool output omitted to stay within the token budget]"


def _estimate_tokens(text: str) -> int:
    """Rough ~4-chars-per-token estimate. Only used to decide whether to trim
    context or wait before sending; the rate limiter is corrected afterwards
    with the real `usage.total_tokens` the API reports."""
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


class OpenAICompatibleProvider(BaseLLMProvider):
    """Provider for any backend exposing an OpenAI-compatible /chat/completions
    endpoint (Groq, NVIDIA NIM, etc.) — configured purely by base_url + api_key,
    so adding a new such backend never requires a new provider class."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        label: str = "openai-compatible",
        *,
        max_total_tokens: int | None = None,
        tokens_per_minute: int | None = None,
        max_completion_tokens: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.label = label
        self.max_total_tokens = max_total_tokens
        self.max_completion_tokens = max_completion_tokens
        if not self.api_key:
            raise ValueError(f"An API key is required for provider '{label}'")

        self.rate_limiter: TokenRateLimiter | None = None
        if tokens_per_minute:
            with _RATE_LIMITERS_LOCK:
                if label not in _RATE_LIMITERS:
                    _RATE_LIMITERS[label] = TokenRateLimiter(tokens_per_minute)
                self.rate_limiter = _RATE_LIMITERS[label]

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
        if self.max_completion_tokens:
            payload["max_tokens"] = self.max_completion_tokens

        if self.max_total_tokens:
            completion_reserve = self.max_completion_tokens or 1024
            prompt_budget = max(self.max_total_tokens - completion_reserve, 512)
            payload["messages"] = _trim_to_budget(payload["messages"], prompt_budget)

        reservation = None
        if self.rate_limiter:
            estimate = _estimate_tokens(json.dumps(payload)) + (self.max_completion_tokens or 0)
            reservation = self.rate_limiter.acquire(estimate)

        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            response = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=120)
            response.raise_for_status()
        except Exception:
            if reservation is not None:
                self.rate_limiter.record_actual(reservation, 0)
            raise

        data = response.json()
        if reservation is not None:
            actual_tokens = (data.get("usage") or {}).get("total_tokens")
            if actual_tokens is not None:
                self.rate_limiter.record_actual(reservation, actual_tokens)
        message = data["choices"][0]["message"]

        tool_calls: list[ToolCall] = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            raw_arguments = function.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(ToolCall(
                id=call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                name=function["name"],
                arguments=arguments,
            ))

        return LLMResponse(
            text=message.get("content") or "",
            tool_calls=tool_calls,
            stop_reason="tool_use" if tool_calls else "end_turn",
        )
