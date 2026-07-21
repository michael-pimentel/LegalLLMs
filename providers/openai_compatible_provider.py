from __future__ import annotations

import json
import uuid
from typing import Any

import requests

from .base import BaseLLMProvider, LLMResponse, ToolCall, ToolSpec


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

    def __init__(self, base_url: str, api_key: str | None, model: str, label: str = "openai-compatible") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.label = label
        if not self.api_key:
            raise ValueError(f"An API key is required for provider '{label}'")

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

        headers = {"Authorization": f"Bearer {self.api_key}"}
        response = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=120)
        response.raise_for_status()
        data = response.json()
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
