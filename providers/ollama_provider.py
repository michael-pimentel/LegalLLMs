from __future__ import annotations

import os
import uuid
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
)


def _to_ollama_messages(messages: list[dict[str, Any]], system_prompt: str | None) -> list[dict[str, Any]]:
    """Translate canonical {role, content, tool_calls?, tool_call_id?} messages
    into Ollama's /api/chat message format."""
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = msg["role"]
        if role == "tool":
            out.append({"role": "tool", "content": msg["content"]})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": msg.get("content") or "",
                "tool_calls": [
                    {
                        "function": {
                            "name": call.name if isinstance(call, ToolCall) else call["name"],
                            "arguments": call.arguments if isinstance(call, ToolCall) else call["arguments"],
                        }
                    }
                    for call in msg["tool_calls"]
                ],
            })
            continue

        out.append({"role": role, "content": msg["content"]})
    return out


class OllamaProvider(BaseLLMProvider):
    """Local Ollama-backed provider.

    Uses /api/chat (not /api/generate) — /api/generate silently ignores the
    "tools" field, so tool calling only works through the chat endpoint.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL") or ""
        if not self.model:
            raise ValueError("OLLAMA_MODEL is required")
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds

    def list_models(self) -> set[str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
        except (requests.RequestException, OSError) as exc:
            raise ProviderError(f"Could not reach ollama: {type(exc).__name__}", kind="busy") from exc
        if response.status_code >= 400:
            body = clean_error_body(response.text)
            raise ProviderError(f"HTTP {response.status_code} from ollama", kind=classify_status(response.status_code, body), status=response.status_code, body=body)
        return {m["name"] for m in response.json().get("models", [])}

    def probe(self) -> Usage:
        """One 1-token generation via /api/chat (the endpoint that honors tools)."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            "stream": False,
            "options": {"num_predict": 1},
        }
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_seconds)
        except (requests.RequestException, OSError) as exc:
            raise ProviderError(f"ollama probe failed: {type(exc).__name__}", kind="busy") from exc
        if response.status_code >= 400:
            body = clean_error_body(response.text)
            raise ProviderError(f"HTTP {response.status_code} from ollama", kind=classify_status(response.status_code, body), status=response.status_code, body=body)
        data = response.json()
        return Usage(int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0))

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_ollama_messages(messages, system_prompt),
            "stream": False,
            "options": {"num_predict": self.max_output_tokens},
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

        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_seconds)
        except (requests.RequestException, OSError) as exc:
            raise ProviderError(f"ollama request failed: {type(exc).__name__}", kind="busy") from exc
        if response.status_code >= 400:
            body = clean_error_body(response.text)
            raise ProviderError(f"HTTP {response.status_code} from ollama", kind=classify_status(response.status_code, body), status=response.status_code, body=body)
        data = response.json()
        message = data.get("message", {})

        tool_calls: list[ToolCall] = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            tool_calls.append(ToolCall(
                id=call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                name=function["name"],
                arguments=function.get("arguments") or {},
            ))

        return LLMResponse(
            text=message.get("content", ""),
            tool_calls=tool_calls,
            stop_reason="tool_use" if tool_calls else "end_turn",
            usage=Usage(
                input_tokens=int(data.get("prompt_eval_count") or 0),
                output_tokens=int(data.get("eval_count") or 0),
            ),
        )
