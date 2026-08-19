from __future__ import annotations

from typing import Any

import pytest

from agent.loop import MAX_TOOL_ITERATIONS, AgentLoop
from agent.logging import AgentLogger
from providers.base import BaseLLMProvider, LLMResponse, ToolCall


class ScriptedProvider(BaseLLMProvider):
    """Returns one canned LLMResponse per call, in order, and records what
    each call was invoked with so tests can assert on the transcript."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, *, system_prompt=None, tools=None) -> LLMResponse:
        self.calls.append({"messages": messages, "system_prompt": system_prompt, "tools": tools})
        return self._responses[len(self.calls) - 1]


class FakeIngestor:
    """No-op retrieval store: enough surface for AgentLoop + its ToolExecutor."""

    def query(self, question: str, owner: str, top_k: int = 5) -> list[dict]:
        return []

    def get_chunk(self, chunk_id: str, owner: str) -> dict | None:
        return None

    def get_by_parent_section(self, parent_section: str, owner: str) -> list[dict]:
        return []


@pytest.fixture
def logger(tmp_path) -> AgentLogger:
    return AgentLogger(log_path=tmp_path / "agent_trace.jsonl")


def _tool_call_response() -> LLMResponse:
    return LLMResponse(
        text="",
        tool_calls=[ToolCall(id="call_1", name="search_again_with_different_query", arguments={"query": "renewal terms"})],
        stop_reason="tool_use",
    )


def test_loop_stops_at_max_iterations_and_returns_the_forced_answer(logger: AgentLogger) -> None:
    responses = [_tool_call_response() for _ in range(MAX_TOOL_ITERATIONS)]
    responses.append(LLMResponse(text="Best guess given limited info.\nCITATIONS:", tool_calls=[]))
    provider = ScriptedProvider(responses)
    loop = AgentLoop(provider, FakeIngestor(), owner="test-user", logger=logger)

    result = loop.ask("What is the renewal notice period?")

    assert result.incomplete is True
    assert result.iterations == MAX_TOOL_ITERATIONS
    assert result.answer == "Best guess given limited info."
    # MAX_TOOL_ITERATIONS tool-calling turns plus one forced final turn.
    assert len(provider.calls) == MAX_TOOL_ITERATIONS + 1
    # The forced final turn must not be offered tools again.
    assert provider.calls[-1]["tools"] is None


def test_loop_returns_direct_answer_before_hitting_the_cap(logger: AgentLogger) -> None:
    responses = [LLMResponse(text="The notice period is 30 days.\nCITATIONS:", tool_calls=[])]
    provider = ScriptedProvider(responses)
    loop = AgentLoop(provider, FakeIngestor(), owner="test-user", logger=logger)

    result = loop.ask("What is the renewal notice period?")

    assert result.incomplete is False
    assert result.iterations == 1
    assert result.answer == "The notice period is 30 days."
    assert len(provider.calls) == 1
