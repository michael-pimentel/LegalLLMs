"""Retry with backoff, one failover, error classification, metering and logging."""

from __future__ import annotations

import logging

import pytest

from providers.base import ProviderUnavailable
from providers.registry import DataClass
from providers.resilient import ProviderRouter, ResilientProvider, RetryConfig, UsageMeter
from tests._stubs import answer, busy, failure, make_registry, make_stubs

MESSAGES = [{"role": "user", "content": "What is the term?"}]


def build(stubs=None, *, retry=None, data_class=DataClass.USER, meter=None):
    """(provider, stubs, registry, sleeps) with sleep recorded instead of slept."""
    stubs = stubs if stubs is not None else make_stubs()
    registry = make_registry(stubs)
    sleeps: list[float] = []
    provider = ProviderRouter(registry, retry or RetryConfig()).provider_for(
        data_class, meter, sleep=sleeps.append, rand=lambda: 1.0  # rand=1.0 -> no jitter reduction
    )
    return provider, stubs, registry, sleeps


def test_a_healthy_call_goes_straight_through_with_no_retry() -> None:
    provider, stubs, _, sleeps = build()

    provider.complete(MESSAGES)

    assert len(stubs["anthropic"].calls) == 1
    assert sleeps == []


def test_transient_errors_are_retried_with_exponential_backoff_then_succeed() -> None:
    stubs = make_stubs(anthropic=[busy(429), busy(503)])  # third attempt gets the default answer
    provider, _, _, sleeps = build(stubs, retry=RetryConfig(max_retries=2, backoff_base_seconds=1.0, backoff_max_seconds=8.0))

    response = provider.complete(MESSAGES)

    assert response.text.startswith("The term")
    assert len(stubs["anthropic"].calls) == 3
    assert sleeps == [1.0, 2.0]  # 1s then 2s (jitter pinned to 100%)
    assert stubs["openai"].calls == []  # never needed the fallback


def test_a_short_retry_after_from_the_provider_is_honored() -> None:
    stubs = make_stubs(anthropic=[busy(429, retry_after=5.0)])
    provider, _, _, sleeps = build(stubs, retry=RetryConfig(max_retries=2, backoff_base_seconds=1.0, backoff_max_seconds=8.0))

    provider.complete(MESSAGES)

    assert sleeps == [5.0]  # longer than the 1s backoff, so the provider's request wins
    assert stubs["openai"].calls == []


def test_a_retry_after_longer_than_the_backoff_ceiling_is_not_slept_out_it_fails_over() -> None:
    """A 429 saying "come back in 30s" (or our own spent token budget) is not worth
    parking the request for; the fallback provider should take it right away."""
    stubs = make_stubs(anthropic=[busy(429, retry_after=30.0)])
    provider, _, _, sleeps = build(stubs, retry=RetryConfig(max_retries=2, backoff_max_seconds=8.0))

    response = provider.complete(MESSAGES)

    assert response.text.startswith("The term")
    assert sleeps == []  # no sleeping at all
    assert len(stubs["anthropic"].calls) == 1  # not retried
    assert len(stubs["openai"].calls) == 1


def test_exhausted_retries_fail_over_once_to_the_fallback_provider() -> None:
    stubs = make_stubs(anthropic=[busy(), busy(), busy()])
    meter = UsageMeter()
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=2), meter=meter)

    response = provider.complete(MESSAGES)

    assert response.text.startswith("The term")
    assert len(stubs["anthropic"].calls) == 3
    assert len(stubs["openai"].calls) == 1
    assert meter.failover_used is True
    assert meter.last_provider == "openai"


def test_after_a_failover_later_calls_in_the_same_request_stay_on_the_fallback() -> None:
    stubs = make_stubs(anthropic=[busy()] * 3)
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=2))

    provider.complete(MESSAGES)
    provider.complete(MESSAGES)

    assert len(stubs["anthropic"].calls) == 3  # not retried again on the 2nd call
    assert len(stubs["openai"].calls) == 2


def test_all_providers_transiently_failing_reports_busy_not_error() -> None:
    stubs = make_stubs(anthropic=[busy()] * 9, openai=[busy()] * 9)
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=1))

    with pytest.raises(ProviderUnavailable) as exc:
        provider.complete(MESSAGES)

    assert exc.value.busy is True
    assert exc.value.last_error.kind == "busy"


def test_a_bad_request_is_not_retried_and_does_not_fail_over() -> None:
    """A 400 means the request itself is wrong, so the other vendor would reject it too."""
    stubs = make_stubs(anthropic=[failure("bad_request", 400, "prompt is too long")])
    provider, _, _, sleeps = build(stubs)

    with pytest.raises(ProviderUnavailable) as exc:
        provider.complete(MESSAGES)

    assert exc.value.busy is False
    assert len(stubs["anthropic"].calls) == 1
    assert stubs["openai"].calls == []
    assert sleeps == []


def test_an_auth_error_is_not_retried_but_does_fail_over_and_disables_the_provider() -> None:
    stubs = make_stubs(anthropic=[failure("auth", 401, "invalid x-api-key")])
    provider, _, registry, sleeps = build(stubs)

    provider.complete(MESSAGES)

    assert len(stubs["anthropic"].calls) == 1 and sleeps == []
    assert len(stubs["openai"].calls) == 1
    assert registry.status("anthropic").state == "disabled"


def test_a_billing_error_fails_over_immediately() -> None:
    stubs = make_stubs(anthropic=[failure("billing", 400, "credit balance is too low")])
    provider, _, _, sleeps = build(stubs)

    provider.complete(MESSAGES)

    assert len(stubs["anthropic"].calls) == 1 and sleeps == []
    assert len(stubs["openai"].calls) == 1


def test_busy_primary_plus_dead_fallback_still_reports_busy_because_retrying_may_help() -> None:
    stubs = make_stubs(anthropic=[busy()] * 9, openai=[failure("auth", 401)])
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=0))

    with pytest.raises(ProviderUnavailable) as exc:
        provider.complete(MESSAGES)

    assert exc.value.busy is True


def test_a_recently_exhausted_provider_goes_last_so_the_next_request_skips_its_retry_cycle() -> None:
    stubs = make_stubs(anthropic=[busy()] * 3)
    registry = make_registry(stubs)
    router = ProviderRouter(registry, RetryConfig(max_retries=2))
    router.provider_for(DataClass.USER, sleep=lambda _s: None).complete(MESSAGES)  # anthropic exhausted -> cooldown
    calls_before = len(stubs["anthropic"].calls)

    second = router.provider_for(DataClass.USER, sleep=lambda _s: None)
    second.complete(MESSAGES)

    assert len(stubs["anthropic"].calls) == calls_before  # skipped
    assert second.provider_id == "openai"


def test_usage_and_estimated_cost_are_recorded_per_call() -> None:
    from providers.base import LLMResponse, Usage

    stubs = make_stubs(anthropic=[LLMResponse("ok\nCITATIONS:", usage=Usage(2_000_000, 1_000_000))])
    meter = UsageMeter()
    provider, _, _, _ = build(stubs, meter=meter)

    provider.complete(MESSAGES)

    record = meter.records[0]
    assert (record.provider_id, record.model) == ("anthropic", "claude-test")
    assert (record.input_tokens, record.output_tokens) == (2_000_000, 1_000_000)
    assert record.cost_usd == pytest.approx(2 * 3 + 1 * 15)  # $3/M in, $15/M out
    assert meter.total_tokens == 3_000_000


def test_failed_attempts_are_not_charged() -> None:
    stubs = make_stubs(anthropic=[busy(), busy(), busy()])
    meter = UsageMeter()
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=2), meter=meter)

    provider.complete(MESSAGES)

    assert len(meter.records) == 1  # only the successful fallback call
    assert meter.records[0].provider_id == "openai"


def test_upstream_error_bodies_are_logged_but_request_contents_never_are(caplog) -> None:
    secret = "SECRET-CONTRACT-TEXT-ACME-INDEMNITY"
    stubs = make_stubs(anthropic=[failure("not_found", 404, "The model `claude-old` does not exist")])
    provider, _, _, _ = build(stubs)

    with caplog.at_level(logging.DEBUG):
        provider.complete([{"role": "user", "content": f"Question about {secret}"}], system_prompt=f"system {secret}")

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "The model `claude-old` does not exist" in logged  # the WHY is logged
    assert "provider=anthropic" in logged and "kind=not_found" in logged
    assert secret not in logged  # contract text is not
    assert "k-anthropic" not in logged  # nor keys


def test_the_provider_reports_which_model_will_serve_the_request() -> None:
    provider, _, _, _ = build()

    assert (provider.provider_id, provider.model) == ("anthropic", "claude-test")


def test_sample_data_uses_the_free_chain_and_fails_over_between_them() -> None:
    stubs = make_stubs(groq=[busy()] * 3)
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=2), data_class=DataClass.SAMPLE)

    provider.complete(MESSAGES)

    assert len(stubs["groq"].calls) == 3
    assert len(stubs["nvidia"].calls) == 1
    assert stubs["cerebras"].calls == []  # not needed
    assert stubs["anthropic"].calls == [] and stubs["openai"].calls == []


def test_the_sample_chain_fails_over_groq_then_nvidia_then_cerebras() -> None:
    stubs = make_stubs(groq=[busy()] * 3, nvidia=[busy()] * 3)
    meter = UsageMeter()
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=2), meter=meter, data_class=DataClass.SAMPLE)

    response = provider.complete(MESSAGES)

    assert response.text.startswith("The term")
    assert [len(stubs[p].calls) for p in ("groq", "nvidia", "cerebras")] == [3, 3, 1]
    assert meter.last_provider == "cerebras" and meter.failover_used is True
    assert stubs["anthropic"].calls == [] and stubs["openai"].calls == []


def test_when_all_three_free_providers_fail_the_sample_reports_unavailable_and_never_touches_the_paid_ones() -> None:
    stubs = make_stubs(groq=[busy()] * 9, nvidia=[busy()] * 9, cerebras=[busy()] * 9)
    provider, _, _, _ = build(stubs, retry=RetryConfig(max_retries=1), data_class=DataClass.SAMPLE)

    with pytest.raises(ProviderUnavailable) as exc:
        provider.complete(MESSAGES)

    assert exc.value.busy is True
    assert [len(stubs[p].calls) for p in ("groq", "nvidia", "cerebras")] == [2, 2, 2]
    assert stubs["anthropic"].calls == [] and stubs["openai"].calls == []


def test_a_dead_free_provider_is_skipped_at_runtime_in_the_sample_chain() -> None:
    stubs = make_stubs(groq=[failure("not_found", 404, "model retired")])
    provider, _, registry, _ = build(stubs, data_class=DataClass.SAMPLE)

    response = provider.complete(MESSAGES)

    assert response.text.startswith("The term")
    assert registry.status("groq").state == "disabled"
    assert len(stubs["nvidia"].calls) == 1 and stubs["cerebras"].calls == []
