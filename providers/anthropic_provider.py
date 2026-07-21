from __future__ import annotations

import os
from typing import Any

from .base import BaseLLMProvider, LLMResponse, ToolCall, ToolSpec


def _to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate canonical {role, content, tool_calls?, tool_call_id?} messages
    into Anthropic's content-block message format."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            out.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg["content"],
                }],
            })
            continue

        if role == "assistant" and msg.get("tool_calls"):
            content: list[dict[str, Any]] = []
            if msg.get("content"):
                content.append({"type": "text", "text": msg["content"]})
            for call in msg["tool_calls"]:
                content.append({
                    "type": "tool_use",
                    "id": call.id if isinstance(call, ToolCall) else call["id"],
                    "name": call.name if isinstance(call, ToolCall) else call["name"],
                    "input": call.arguments if isinstance(call, ToolCall) else call["arguments"],
                })
            out.append({"role": "assistant", "content": content})
            continue

        out.append({"role": role, "content": msg["content"]})
    return out


class AnthropicProvider(BaseLLMProvider):
    """Anthropic-backed provider using Claude Sonnet 4.6."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required")

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError("anthropic package is required") from exc

        client = anthropic.Anthropic(api_key=self.api_key)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1024,
            "messages": _to_anthropic_messages(messages),
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]

        response = client.messages.create(**kwargs)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "end_turn",
        )
