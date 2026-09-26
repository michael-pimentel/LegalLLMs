"""AnthropicProvider against a faked SDK client (no network, no key)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest

from providers.anthropic_provider import AnthropicProvider
from providers.base import ProviderError

HI = [{"role": "user", "content": "hi"}]


def _provider(**kwargs) -> AnthropicProvider:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("model", "claude-test")
    return AnthropicProvider(**kwargs)


def _api_error(cls, status: int, message: str = "boom", headers: dict | None = None):
    request = httpx.Request("POST", "https://api.anthropic.test/v1/messages")
    response = httpx.Response(status, request=request, headers=headers or {})
    return cls(message, response=response, body={"error": {"message": message}})


def _message(text: str = "hello", *, usage=None, stop="end_turn", extra_blocks=None):
    blocks = [SimpleNamespace(type="text", text=text)] + (extra_blocks or [])
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop,
        usage=usage or SimpleNamespace(input_tokens=11, output_tokens=7, cache_creation_input_tokens=0, cache_read_input_tokens=0),
    )


def test_a_model_and_key_are_required_there_is_no_default_model(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider(model="claude-test")
    with pytest.raises(ValueError, match="ANTHROPIC_MODEL"):
        AnthropicProvider(api_key="k")


def test_sdk_retries_are_disabled_so_the_app_owns_retry_and_failover() -> None:
    assert _provider()._client.max_retries == 0


def test_every_call_sends_max_tokens_and_the_configured_model(monkeypatch) -> None:
    provider = _provider(max_output_tokens=321)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(provider._client.messages, "create", lambda **kw: captured.update(kw) or _message())

    provider.complete(HI, system_prompt="sys")

    assert captured["max_tokens"] == 321 and captured["model"] == "claude-test" and captured["system"] == "sys"
    assert "output_config" not in captured  # only sent when an effort is configured


def test_effort_is_passed_through_only_when_configured(monkeypatch) -> None:
    provider = _provider(effort="low")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(provider._client.messages, "create", lambda **kw: captured.update(kw) or _message())

    provider.complete(HI)

    assert captured["output_config"] == {"effort": "low"}


def test_usage_text_and_tool_calls_are_extracted(monkeypatch) -> None:
    provider = _provider()
    tool_block = SimpleNamespace(type="tool_use", id="t1", name="fetch_parent_section", input={"chunk_id": "a"})
    usage = SimpleNamespace(input_tokens=100, output_tokens=25, cache_creation_input_tokens=10, cache_read_input_tokens=5)
    monkeypatch.setattr(provider._client.messages, "create",
                        lambda **kw: _message("thinking out loud", usage=usage, stop="tool_use", extra_blocks=[tool_block]))

    result = provider.complete(HI)

    assert result.text == "thinking out loud" and result.stop_reason == "tool_use"
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [("t1", "fetch_parent_section", {"chunk_id": "a"})]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (115, 25)  # cache tokens count toward input


@pytest.mark.parametrize("cls,status,kind", [
    (anthropic.RateLimitError, 429, "busy"),
    (anthropic.InternalServerError, 500, "busy"),
    (anthropic.OverloadedError, 529, "busy"),
    (anthropic.AuthenticationError, 401, "auth"),
    (anthropic.PermissionDeniedError, 403, "auth"),
    (anthropic.NotFoundError, 404, "not_found"),
    (anthropic.BadRequestError, 400, "bad_request"),
])
def test_sdk_errors_are_mapped_to_provider_error_kinds(monkeypatch, cls, status: int, kind: str) -> None:
    provider = _provider()

    def raise_it(**kw):
        raise _api_error(cls, status, "the upstream message")

    monkeypatch.setattr(provider._client.messages, "create", raise_it)

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == kind and exc.value.status == status
    assert "the upstream message" in exc.value.body  # upstream reason kept for the logs


def test_a_low_credit_balance_400_is_billing_so_it_fails_over_instead_of_erroring(monkeypatch) -> None:
    provider = _provider()

    def raise_it(**kw):
        raise _api_error(anthropic.BadRequestError, 400, "Your credit balance is too low to access the Anthropic API")

    monkeypatch.setattr(provider._client.messages, "create", raise_it)

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "billing" and exc.value.failover_eligible and not exc.value.retryable


def test_retry_after_is_read_from_the_response_headers(monkeypatch) -> None:
    provider = _provider()

    def raise_it(**kw):
        raise _api_error(anthropic.RateLimitError, 429, "slow down", headers={"retry-after": "12"})

    monkeypatch.setattr(provider._client.messages, "create", raise_it)

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.retry_after == 12.0


@pytest.mark.parametrize("make_exc", [
    lambda: anthropic.APITimeoutError(request=httpx.Request("POST", "https://x")),
    lambda: anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")),
])
def test_timeouts_and_connection_errors_are_transient(monkeypatch, make_exc) -> None:
    provider = _provider()

    def raise_it(**kw):
        raise make_exc()

    monkeypatch.setattr(provider._client.messages, "create", raise_it)

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "busy" and exc.value.retryable


def test_list_models_returns_the_ids(monkeypatch) -> None:
    provider = _provider()
    monkeypatch.setattr(provider._client.models, "list", lambda **kw: [SimpleNamespace(id="claude-a"), SimpleNamespace(id="claude-b")])

    assert provider.list_models() == {"claude-a", "claude-b"}


def test_list_models_maps_auth_failures(monkeypatch) -> None:
    provider = _provider()

    def raise_it(**kw):
        raise _api_error(anthropic.AuthenticationError, 401, "invalid x-api-key")

    monkeypatch.setattr(provider._client.models, "list", raise_it)

    with pytest.raises(ProviderError) as exc:
        provider.list_models()

    assert exc.value.kind == "auth"


@pytest.mark.parametrize("cls,status,message", [
    (anthropic.BadRequestError, 400, "You have reached your specified API usage limits. You will regain access on 2026-10-01 at 00:00 UTC."),
    (anthropic.APIStatusError, 402, "Your credit balance is too low to access the Anthropic API."),
])
def test_spend_limit_and_billing_errors_are_billing_not_retryable_but_failover_eligible(monkeypatch, cls, status, message) -> None:
    provider = _provider()

    def raise_it(**kw):
        raise _api_error(cls, status, message)

    monkeypatch.setattr(provider._client.messages, "create", raise_it)

    with pytest.raises(ProviderError) as exc:
        provider.complete(HI)

    assert exc.value.kind == "billing" and not exc.value.retryable and exc.value.failover_eligible
