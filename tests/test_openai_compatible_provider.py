from __future__ import annotations

import json
from typing import Any

import pytest
import requests

from providers.base import ProviderError
from providers.openai_compatible_provider import OpenAICompatibleProvider, _trim_to_budget

_MARKER = "[earlier tool output omitted to stay within the token budget]"


class FakeResponse:
    def __init__(self, payload: Any = None, *, status: int = 200, text: str | None = None, headers: dict | None = None) -> None:
        self._payload = payload
        self.status_code = status
        self.text = text if text is not None else json.dumps(payload)
        self.headers = headers or {}

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def _reply(content: str = "answer", *, usage: dict | None = None, finish: str = "stop", tool_calls=None) -> FakeResponse:
    body: dict[str, Any] = {"choices": [{"message": {"content": content, "tool_calls": tool_calls or []}, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return FakeResponse(body)


def make(monkeypatch, response_or_exc, *, captured: dict | None = None, **kwargs) -> OpenAICompatibleProvider:
    def fake_post(url, json, headers, timeout):
        if captured is not None:
            captured.update(json)
            captured["_url"], captured["_headers"], captured["_timeout"] = url, headers, timeout
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc

    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", fake_post)
    defaults = dict(base_url="https://example.test/v1", api_key="key", model="test-model", label="test-provider")
    defaults.update(kwargs)
    return OpenAICompatibleProvider(**defaults)


HI = [{"role": "user", "content": "hi"}]


# --- context trimming (unchanged behavior) -----------------------------------------------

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
    assert trimmed[-1]["content"] == "z" * 4000  # the most recent exchange is protected


def test_trim_to_budget_is_a_no_op_when_already_under_budget() -> None:
    messages = [
        {"role": "user", "content": "short question"},
        {"role": "assistant", "content": "short answer", "tool_calls": []},
    ]

    assert _trim_to_budget(messages, token_budget=5000) == messages


def test_complete_trims_oversized_history_before_sending(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    provider = make(monkeypatch, _reply(usage={"prompt_tokens": 1, "completion_tokens": 1}), captured=captured,
                    label="trim", max_total_tokens=200, max_output_tokens=50)
    messages = [
        {"role": "user", "content": "question " + "a" * 2000},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "1", "content": "b" * 2000},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "2", "content": "c" * 2000},
    ]

    provider.complete(messages)

    assert captured["messages"][2]["content"] == _MARKER
    assert captured["messages"][4]["content"] == "c" * 2000


# --- output cap on every call -----------------------------------------------------------------

def test_every_call_carries_the_output_token_cap(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    provider = make(monkeypatch, _reply(usage={"prompt_tokens": 1, "completion_tokens": 1}), captured=captured, max_output_tokens=64)

    provider.complete(HI)

    assert captured["max_tokens"] == 64


def test_a_backend_can_name_the_cap_parameter_differently(monkeypatch) -> None:
    """OpenAI's current chat models reject `max_tokens` and require `max_completion_tokens`."""
    captured: dict[str, Any] = {}
    provider = make(monkeypatch, _reply(usage={"prompt_tokens": 1, "completion_tokens": 1}), captured=captured,
                    max_output_tokens=77, max_tokens_param="max_completion_tokens")

    provider.complete(HI)

    assert captured["max_completion_tokens"] == 77
    assert "max_tokens" not in captured


def test_a_timeout_is_always_set_on_the_request(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    provider = make(monkeypatch, _reply(usage={"prompt_tokens": 1, "completion_tokens": 1}), captured=captured, timeout_seconds=12.0)

    provider.complete(HI)

    assert captured["_timeout"] == (5.0, 12.0)  # (connect, read)


# --- usage -------------------------------------------------------------------------------------

def test_reported_usage_is_returned_and_corrects_the_rate_limiter(monkeypatch) -> None:
    provider = make(monkeypatch, _reply(usage={"prompt_tokens": 40, "completion_tokens": 15}),
                    label="usage-limiter", tokens_per_minute=1000, max_output_tokens=64)

    result = provider.complete(HI)

    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.estimated) == (40, 15, False)
    assert provider.rate_limiter._events[-1][1] == 55


def test_missing_usage_falls_back_to_a_nonzero_estimate_so_cost_controls_cannot_undercount(monkeypatch) -> None:
    provider = make(monkeypatch, _reply("a reasonably long answer " * 20))  # no "usage" key at all

    result = provider.complete(HI)

    assert result.usage.estimated is True
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0


# --- error classification ---------------------------------------------------------------------

@pytest.mark.parametrize("status,kind", [
    (429, "busy"), (500, "busy"), (502, "busy"), (503, "busy"), (529, "busy"), (408, "busy"),
    (401, "auth"), (403, "auth"),
    (404, "not_found"),
    (400, "bad_request"), (413, "bad_request"), (422, "bad_request"),
])
def test_http_errors_are_classified_for_retry_or_failover(monkeypatch, status: int, kind: str) -> None:
    provider = make(monkeypatch, FakeResponse(status=status, text='{"error": "x"}'))

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == kind and exc.value.status == status


def test_the_upstream_error_body_is_preserved_not_swallowed(monkeypatch) -> None:
    """The original code called raise_for_status() and threw the body away, so a
    retired model showed up in logs as just "404 Client Error"."""
    body = '{"error": {"message": "The model `llama-old` does not exist", "code": "model_not_found"}}'
    provider = make(monkeypatch, FakeResponse(status=404, text=body))

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert "model_not_found" in exc.value.body
    assert "llama-old" in exc.value.body


@pytest.mark.parametrize("status,body", [
    (429, '{"error": {"code": "insufficient_quota"}}'),
    (400, '{"error": {"message": "Your credit balance is too low"}}'),
    (402, "payment required"),
])
def test_out_of_credit_is_billing_not_a_transient_error(monkeypatch, status: int, body: str) -> None:
    """Retrying a 429 that means "you have no quota left" just wastes time."""
    provider = make(monkeypatch, FakeResponse(status=status, text=body))

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "billing" and not exc.value.retryable and exc.value.failover_eligible


def test_retry_after_header_is_parsed_and_capped(monkeypatch) -> None:
    provider = make(monkeypatch, FakeResponse(status=429, text="slow down", headers={"Retry-After": "7"}))
    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)
    assert exc.value.retry_after == 7.0

    provider = make(monkeypatch, FakeResponse(status=429, text="slow down", headers={"Retry-After": "9999"}))
    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)
    assert exc.value.retry_after == 30.0


@pytest.mark.parametrize("exc_type", [requests.Timeout, requests.ConnectionError, ConnectionError, TimeoutError])
def test_network_failures_are_transient(monkeypatch, exc_type) -> None:
    provider = make(monkeypatch, exc_type("boom"))

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "busy" and exc.value.retryable


@pytest.mark.parametrize("bad", [
    FakeResponse(payload=None, text="<html>gateway error</html>"),  # not JSON
    FakeResponse({"error": "no choices here"}),
    FakeResponse({"choices": []}),
])
def test_a_garbled_200_is_treated_as_transient_instead_of_crashing(monkeypatch, bad: FakeResponse) -> None:
    provider = make(monkeypatch, bad)

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "busy"


def test_error_messages_never_contain_the_request_payload(monkeypatch) -> None:
    provider = make(monkeypatch, FakeResponse(status=500, text="internal error"))
    secret = "SECRET-CONTRACT-TEXT"

    with pytest.raises(ProviderError) as exc:
        provider.complete([{"role": "user", "content": secret}], system_prompt=secret)

    assert secret not in str(exc.value) and secret not in exc.value.body


def test_complete_does_not_reserve_rate_limit_budget_on_a_failed_request(monkeypatch) -> None:
    provider = make(monkeypatch, ConnectionError("network down"), label="failure-limiter", tokens_per_minute=1000)

    with pytest.raises(ProviderError):
        provider.complete(HI)

    assert provider.rate_limiter._events[-1][1] == 0


# --- response parsing -----------------------------------------------------------------------

def test_finish_reason_length_is_reported_as_max_tokens_so_empty_answers_are_explicable(monkeypatch) -> None:
    provider = make(monkeypatch, _reply("", usage={"prompt_tokens": 5, "completion_tokens": 64}, finish="length"))

    result = provider.complete(HI)

    assert result.text == "" and result.stop_reason == "max_tokens"


def test_tool_calls_are_parsed_and_bad_argument_json_becomes_empty_arguments(monkeypatch) -> None:
    calls = [
        {"id": "a", "function": {"name": "search_again_with_different_query", "arguments": '{"query": "renewal"}'}},
        {"id": "b", "function": {"name": "fetch_parent_section", "arguments": "{not json"}},
        {"id": "c", "function": {"name": "fetch_parent_section", "arguments": '["a list"]'}},
    ]
    provider = make(monkeypatch, _reply("", usage={"prompt_tokens": 1, "completion_tokens": 1}, tool_calls=calls))

    result = provider.complete(HI)

    assert result.stop_reason == "tool_use"
    assert [c.arguments for c in result.tool_calls] == [{"query": "renewal"}, {}, {}]


# --- model list (startup validation) ---------------------------------------------------------

def test_list_models_parses_the_openai_shape_and_strips_gemini_prefixes(monkeypatch) -> None:
    monkeypatch.setattr(
        "providers.openai_compatible_provider.requests.get",
        lambda url, headers, timeout: FakeResponse({"data": [{"id": "gpt-x"}, {"id": "models/gemini-y"}]}),
    )
    provider = OpenAICompatibleProvider("https://example.test/v1", "key", "gpt-x", "lm")

    assert provider.list_models() == {"gpt-x", "gemini-y"}


def test_list_models_classifies_failures(monkeypatch) -> None:
    provider = OpenAICompatibleProvider("https://example.test/v1", "key", "m", "lm")

    monkeypatch.setattr("providers.openai_compatible_provider.requests.get",
                        lambda url, headers, timeout: FakeResponse(status=401, text="bad key"))
    with pytest.raises(ProviderError) as exc:
        provider.list_models()
    assert exc.value.kind == "auth"

    def boom(url, headers, timeout):
        raise requests.Timeout("slow")

    monkeypatch.setattr("providers.openai_compatible_provider.requests.get", boom)
    with pytest.raises(ProviderError) as exc:
        provider.list_models()
    assert exc.value.kind == "busy"


def test_a_model_is_required_there_is_no_default() -> None:
    with pytest.raises(ValueError, match="model"):
        OpenAICompatibleProvider("https://example.test/v1", "key", "", "lm")
    with pytest.raises(ValueError, match="API key"):
        OpenAICompatibleProvider("https://example.test/v1", None, "m", "lm")


def test_a_spent_local_token_budget_fails_fast_as_a_transient_error_instead_of_sleeping(monkeypatch) -> None:
    """Sleeping out most of a minute inside the request defeats both the ~30s answer
    target and failover; instead the limiter gives up quickly so the router can move on."""
    provider = make(monkeypatch, _reply(usage={"prompt_tokens": 1, "completion_tokens": 1}),
                    label="spent-budget", tokens_per_minute=100, max_output_tokens=64)
    provider.rate_limiter.acquire(100)  # the minute's budget is already spent

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "busy" and exc.value.status == 429
    assert exc.value.retry_after is not None and exc.value.retry_after > 5  # longer than we'd wait
    assert "local rate limit" in exc.value.body
