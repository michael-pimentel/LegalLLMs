from __future__ import annotations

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
class LLMResponse:
    """Normalized result of a completion call.

    stop_reason is "tool_use" when the model wants to call one or more tools
    before it can produce a final answer — callers must check tool_calls
    rather than assuming text alone is the full response.
    """

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"


class BaseLLMProvider(ABC):
    """Abstract base class for concrete LLM provider implementations."""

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
        """
        raise NotImplementedError
