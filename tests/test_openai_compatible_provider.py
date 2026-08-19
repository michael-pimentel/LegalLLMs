from __future__ import annotations

from typing import Any

from providers.openai_compatible_provider import OpenAICompatibleProvider, _trim_to_budget

_MARKER = "[earlier tool output omitted to stay within the token budget]"


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return self._payload


def _fake_reply(content: str = "answer", total_tokens: int = 42) -> FakeResponse:
    return FakeResponse({
        "choices": [{"message": {"content": content, "tool_calls": []}}],
        "usage": {"total_tokens": total_tokens},
    })


def test_trim_to_budget_replaces_oldest_tool_messages_first() -> None:
    messages = [
        {"role": "user", "content": "x" * 4000},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "content": "y" * 4000},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "content": "z" * 4000},
    ]

    trimmed = _trim_to_budget(messages, token_budget=500)

    assert trimmed[2]["content"] == _MARKER
    # The most recent exchange is protected even though the budget is still tight.
    assert trimmed[-1]["content"] == "z" * 4000


def test_trim_to_budget_is_a_no_op_when_already_under_budget() -> None:
    messages = [
        {"role": "user", "content": "short question"},
        {"role": "assistant", "content": "short answer", "tool_calls": []},
    ]

    assert _trim_to_budget(messages, token_budget=5000) == messages


def test_complete_caps_completion_tokens_and_corrects_the_rate_limiter_reservation(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(url, json, headers, timeout):
        captured.update(json)
        return _fake_reply(total_tokens=55)

    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", fake_post)

    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        api_key="key",
        model="test-model",
        label="test-provider-caps",
        max_total_tokens=1000,
        tokens_per_minute=1000,
        max_completion_tokens=64,
    )

    result = provider.complete([{"role": "user", "content": "hi"}])

    assert captured["max_tokens"] == 64
    assert result.text == "answer"
    assert provider.rate_limiter is not None
    assert provider.rate_limiter._events[-1][1] == 55


def test_complete_trims_oversized_history_before_sending(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(url, json, headers, timeout):
        captured.update(json)
        return _fake_reply()

    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", fake_post)

    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        api_key="key",
        model="test-model",
        label="test-provider-trim",
        max_total_tokens=200,
        max_completion_tokens=50,
    )

    messages = [
        {"role": "user", "content": "question " + "a" * 2000},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "1", "content": "b" * 2000},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "2", "content": "c" * 2000},
    ]

    provider.complete(messages)

    sent = captured["messages"]
    assert sent[2]["content"] == _MARKER
    # Latest tool result is protected from trimming.
    assert sent[4]["content"] == "c" * 2000


def test_complete_does_not_reserve_rate_limit_budget_on_a_failed_request(monkeypatch) -> None:
    def fake_post(url, json, headers, timeout):
        raise ConnectionError("network down")

    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", fake_post)

    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        api_key="key",
        model="test-model",
        label="test-provider-failure",
        tokens_per_minute=1000,
    )

    try:
        provider.complete([{"role": "user", "content": "hi"}])
    except ConnectionError:
        pass

    assert provider.rate_limiter is not None
    assert provider.rate_limiter._events[-1][1] == 0
