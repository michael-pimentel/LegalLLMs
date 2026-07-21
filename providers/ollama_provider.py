from __future__ import annotations

import os
import uuid
from typing import Any

import requests

from .base import BaseLLMProvider, LLMResponse, ToolCall, ToolSpec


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

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")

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

        response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        response.raise_for_status()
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
        )
