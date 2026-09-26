from __future__ import annotations

import os
from typing import Any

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
    """Anthropic-backed provider (official SDK).

    The model is not defaulted: model ids are retired on a schedule, so a
    baked-in default is a future outage. Set ANTHROPIC_MODEL.

    The SDK's own retries are disabled (max_retries=0): retry/backoff and
    failover live one layer up in ResilientProvider so they are uniform across
    vendors and visible in our logs.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        effort: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("ANTHROPIC_MODEL") or ""
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required")
        if not self.model:
            raise ValueError("ANTHROPIC_MODEL is required")
        self.max_output_tokens = max_output_tokens
        # Optional thinking-effort hint (low|medium|high|...). Reasoning tokens
        # count against max_tokens, so a low effort keeps answers from being
        # starved of output budget on models that think by default.
        self.effort = effort

        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError("anthropic package is required") from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(
            api_key=self.api_key,
            max_retries=0,
            timeout=anthropic.Timeout(timeout_seconds, connect=5.0),
        )

    def _map_error(self, exc: Exception) -> ProviderError:
        anthropic = self._anthropic
        if isinstance(exc, anthropic.APIStatusError):
            status = exc.status_code
            body = clean_error_body(getattr(exc, "message", "") or getattr(exc, "body", ""))
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            return ProviderError(
                f"HTTP {status} from anthropic",
                kind=classify_status(status, body),
                status=status,
                body=body,
                retry_after=parse_retry_after(headers.get("retry-after")),
            )
        # APITimeoutError is a subclass of APIConnectionError.
        return ProviderError(f"anthropic request failed: {type(exc).__name__}", kind="busy")

    def list_models(self) -> set[str]:
        anthropic = self._anthropic
        try:
            return {model.id for model in self._client.models.list(limit=1000)}
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            raise self._map_error(exc) from exc

    def probe(self) -> Usage:
        """One 1-token message, no tools, no system prompt, no thinking/effort config
        (some models reject an explicit thinking setting). A reply truncated at
        max_tokens is still a success: it proves the key, billing and model work."""
        anthropic = self._anthropic
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ping"}],
            )
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            raise self._map_error(exc) from exc
        raw_usage = getattr(response, "usage", None)
        return Usage(
            input_tokens=int(getattr(raw_usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(raw_usage, "output_tokens", 0) or 0),
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        anthropic = self._anthropic
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": _to_anthropic_messages(messages),
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        try:
            response = self._client.messages.create(**kwargs)
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            raise self._map_error(exc) from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))

        raw_usage = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=sum(
                int(getattr(raw_usage, field, 0) or 0)
                for field in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            ),
            output_tokens=int(getattr(raw_usage, "output_tokens", 0) or 0),
        )

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "end_turn",
            usage=usage,
        )
