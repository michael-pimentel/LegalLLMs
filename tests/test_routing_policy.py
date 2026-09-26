"""The data-routing policy: user-uploaded documents go only to paid providers;
Groq/NVIDIA may only see the bundled sample contract. Plus startup validation
of configured models."""

from __future__ import annotations

import logging

import pytest

from providers.base import ProviderError
from providers.registry import (
    DataClass,
    PolicyViolation,
    ProviderHandle,
    ProviderRegistry,
    ProviderSettings,
    RoutingConfig,
    check_policy,
    load_routing_config,
    model_is_served,
)
from providers.resilient import NoProviderAvailable, ProviderRouter, ResilientProvider, RetryConfig, UsageMeter
from providers.base import ProviderUnavailable
from tests._stubs import BASE_ENV, FakeClock, StubProvider, answer, busy, failure, make_registry, make_stubs

NO_SLEEP = dict(sleep=lambda _s: None)
_SETTINGS = ProviderSettings("k", "m", 1024, 30.0, 0.0, 0.0)


def _ids(handles) -> list[str]:
    return [h.id for h in handles]


# --- the policy itself ---------------------------------------------------------------

def test_user_documents_are_routable_only_to_paid_providers() -> None:
    registry = make_registry()

    assert _ids(registry.routable_handles(DataClass.USER)) == ["anthropic", "openai"]


def test_sample_contract_is_routable_to_the_three_free_providers_in_failover_order() -> None:
    registry = make_registry()

    assert _ids(registry.routable_handles(DataClass.SAMPLE)) == ["groq", "nvidia", "cerebras"]


def test_the_sample_chain_follows_the_configured_order() -> None:
    registry = make_registry(env={**BASE_ENV, "SAMPLE_PROVIDERS": "cerebras,groq"})

    assert _ids(registry.routable_handles(DataClass.SAMPLE)) == ["cerebras", "groq"]


def test_the_default_sample_chain_is_groq_then_nvidia_then_cerebras() -> None:
    env = {k: v for k, v in BASE_ENV.items() if k != "SAMPLE_PROVIDERS"}

    assert load_routing_config(env).sample == ("groq", "nvidia", "cerebras")


@pytest.mark.parametrize("free_id", ["groq", "nvidia", "cerebras", "openrouter", "gemini"])
def test_check_policy_rejects_any_free_provider_for_user_data(free_id: str) -> None:
    handle = ProviderHandle(free_id, free_id, "free", "m", StubProvider(), _SETTINGS)

    with pytest.raises(PolicyViolation):
        check_policy(DataClass.USER, handle)


def test_check_policy_cannot_be_fooled_by_a_free_provider_claiming_to_be_paid() -> None:
    """The tier label alone isn't trusted: the provider id must also be on the paid list."""
    lying = ProviderHandle("groq", "groq", "paid", "m", StubProvider(), _SETTINGS)

    with pytest.raises(PolicyViolation):
        check_policy(DataClass.USER, lying)


def test_resilient_provider_refuses_to_be_built_around_a_free_provider_for_user_data() -> None:
    registry = make_registry()
    groq = ProviderHandle("groq", "groq", "free", "groq-test", StubProvider(), _SETTINGS)

    with pytest.raises(PolicyViolation):
        ResilientProvider(registry, [groq], DataClass.USER)


def test_free_providers_are_never_called_for_user_data_even_when_every_paid_provider_fails() -> None:
    """The failure mode the policy exists for: an outage of the paid providers must
    NOT silently degrade to sending customer documents to a free tier."""
    stubs = make_stubs(anthropic=[busy()] * 9, openai=[busy()] * 9)
    registry = make_registry(stubs)
    provider = ProviderRouter(registry, RetryConfig(max_retries=1)).provider_for(DataClass.USER, **NO_SLEEP)

    with pytest.raises(ProviderUnavailable):
        provider.complete([{"role": "user", "content": "confidential contract text"}])

    assert stubs["groq"].calls == []
    assert stubs["nvidia"].calls == []
    assert stubs["cerebras"].calls == []
    assert len(stubs["anthropic"].calls) == 2 and len(stubs["openai"].calls) == 2


def test_free_providers_are_never_called_for_user_data_when_the_paid_ones_are_disabled() -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = set()  # model retired
    stubs["openai"].served = set()
    registry = make_registry(stubs)

    assert registry.routable_handles(DataClass.USER) == []
    with pytest.raises(NoProviderAvailable):
        ProviderRouter(registry).provider_for(DataClass.USER)
    assert stubs["groq"].calls == [] and stubs["nvidia"].calls == [] and stubs["cerebras"].calls == []


def test_a_tampered_routing_config_naming_a_free_provider_as_primary_is_still_blocked() -> None:
    """Defense in depth: even if config validation were bypassed and a free provider
    ended up as the "primary", the registry's policy assertion refuses to route to it."""
    stubs = make_stubs()
    registry = make_registry(stubs)
    registry.config = RoutingConfig(primary="groq", fallback="openai", sample=("groq",), errors=[])

    with pytest.raises(PolicyViolation):
        registry.routable_handles(DataClass.USER)


def test_the_sample_never_falls_back_to_the_paid_providers_when_every_free_provider_is_unusable(caplog) -> None:
    """The demo must never spend the paid budget: with Groq, NVIDIA and Cerebras all
    unusable the sample is simply unavailable, even though the paid providers are healthy."""
    stubs = make_stubs()
    for free in ("groq", "nvidia", "cerebras"):
        stubs[free].served = set()

    with caplog.at_level(logging.WARNING, logger="legalllms.providers"):
        registry = make_registry(stubs)

    assert registry.routable_handles(DataClass.SAMPLE) == []
    assert _ids(registry.routable_handles(DataClass.USER)) == ["anthropic", "openai"]  # uploads unaffected
    with pytest.raises(NoProviderAvailable):
        ProviderRouter(registry).provider_for(DataClass.SAMPLE)
    assert stubs["anthropic"].calls == [] and stubs["openai"].calls == []
    assert any("SAMPLE FLOW UNAVAILABLE" in r.message for r in caplog.records)  # loud at startup


def test_the_sample_keeps_working_on_whichever_free_provider_is_left() -> None:
    stubs = make_stubs()
    stubs["groq"].served = set()
    stubs["nvidia"].served = set()

    assert _ids(make_registry(stubs).routable_handles(DataClass.SAMPLE)) == ["cerebras"]


@pytest.mark.parametrize("paid_id", ["anthropic", "openai", "deepseek"])
def test_check_policy_rejects_paid_providers_for_sample_data(paid_id: str) -> None:
    handle = ProviderHandle(paid_id, paid_id, "paid", "m", StubProvider(), _SETTINGS)

    with pytest.raises(PolicyViolation):
        check_policy(DataClass.SAMPLE, handle)


def test_a_resilient_provider_for_sample_data_refuses_a_paid_provider() -> None:
    registry = make_registry()
    paid = ProviderHandle("anthropic", "anthropic", "paid", "claude-test", StubProvider(), _SETTINGS)

    with pytest.raises(PolicyViolation):
        ResilientProvider(registry, [paid], DataClass.SAMPLE)


# --- Cerebras registration ------------------------------------------------------------------------

def test_cerebras_is_registered_like_the_other_free_providers() -> None:
    from providers.registry import PAID_PROVIDER_IDS, SAMPLE_PROVIDER_IDS, SPECS

    spec = SPECS["cerebras"]
    assert (spec.tier, spec.kind, spec.api_key_env) == ("free", "openai_compatible", "CEREBRAS_API_KEY")
    assert spec.base_url == "https://api.cerebras.ai/v1"
    assert "cerebras" in SAMPLE_PROVIDER_IDS and "cerebras" not in PAID_PROVIDER_IDS


def test_cerebras_needs_a_model_and_a_key_and_has_no_default_model() -> None:
    no_model = {k: v for k, v in BASE_ENV.items() if k != "CEREBRAS_MODEL"}
    no_key = {k: v for k, v in BASE_ENV.items() if k != "CEREBRAS_API_KEY"}

    assert "CEREBRAS_MODEL is not set" in make_registry(env=no_model).status("cerebras").reason
    assert "CEREBRAS_API_KEY is not set" in make_registry(env=no_key).status("cerebras").reason


def test_cerebras_is_validated_against_its_model_list_at_startup(caplog) -> None:
    stubs = make_stubs()
    stubs["cerebras"].served = {"some-other-model"}

    with caplog.at_level(logging.WARNING, logger="legalllms.providers"):
        registry = make_registry(stubs)

    assert registry.status("cerebras").state == "disabled"
    assert "not served" in registry.status("cerebras").reason
    assert any("PROVIDER DISABLED until restart: provider=cerebras" in r.message for r in caplog.records)
    assert _ids(registry.routable_handles(DataClass.SAMPLE)) == ["groq", "nvidia"]
    assert stubs["cerebras"].probe_calls == 0  # not listed -> never probed


def test_the_real_cerebras_provider_uses_the_documented_endpoint_and_output_cap_parameter(monkeypatch) -> None:
    """Built through the real factory (no stubs): right base URL, right model-list URL, and
    the cap goes in `max_completion_tokens` (Cerebras's primary parameter)."""
    from providers.registry import SPECS, build_provider, load_settings

    seen: dict = {}

    class Resp:
        status_code = 200
        headers: dict = {}
        text = "{}"

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(url, headers, timeout):
        seen["get"] = (url, headers)
        return Resp({"object": "list", "data": [{"id": "llama-x"}]})

    def fake_post(url, json, headers, timeout):
        seen["post"] = (url, json)
        return Resp({"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    monkeypatch.setattr("providers.openai_compatible_provider.requests.get", fake_get)
    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", fake_post)
    provider = build_provider(SPECS["cerebras"], load_settings(SPECS["cerebras"], BASE_ENV))

    assert provider.list_models() == {"llama-x"}
    provider.complete([{"role": "user", "content": "hi"}])

    assert seen["get"][0] == "https://api.cerebras.ai/v1/models"
    assert seen["get"][1]["Authorization"] == "Bearer k-cerebras"
    assert seen["post"][0] == "https://api.cerebras.ai/v1/chat/completions"
    assert seen["post"][1]["max_completion_tokens"] == 2048 and "max_tokens" not in seen["post"][1]
    assert seen["post"][1]["model"] == "cerebras-test"


def test_the_sample_can_never_be_routed_to_the_local_ollama_provider() -> None:
    handle = ProviderHandle("ollama", "ollama", "local", "m", StubProvider(), _SETTINGS)

    with pytest.raises(PolicyViolation):
        check_policy(DataClass.SAMPLE, handle)


# --- routing config validation ---------------------------------------------------------

def test_a_free_provider_cannot_be_configured_as_primary_or_fallback() -> None:
    config = load_routing_config({**BASE_ENV, "PRIMARY_PROVIDER": "groq", "FALLBACK_PROVIDER": "nvidia"})

    assert config.primary is None and config.fallback is None
    assert any("PRIMARY_PROVIDER" in e and "paid" in e for e in config.errors)
    assert any("FALLBACK_PROVIDER" in e for e in config.errors)


def test_the_fallback_must_be_a_different_vendor_than_the_primary() -> None:
    config = load_routing_config({**BASE_ENV, "PRIMARY_PROVIDER": "openai", "FALLBACK_PROVIDER": "openai"})

    assert config.primary == "openai" and config.fallback is None
    assert any("different vendor" in e for e in config.errors)


def test_sample_providers_are_limited_to_the_three_free_sample_providers() -> None:
    config = load_routing_config({**BASE_ENV, "SAMPLE_PROVIDERS": "groq, anthropic ,nvidia,gemini,cerebras"})

    assert config.sample == ("groq", "nvidia", "cerebras")
    assert sum("SAMPLE_PROVIDERS entry" in e for e in config.errors) == 2


def test_no_primary_provider_is_reported_as_a_config_error() -> None:
    env = {k: v for k, v in BASE_ENV.items() if k != "PRIMARY_PROVIDER"}
    config = load_routing_config(env)

    assert config.primary is None
    assert any("PRIMARY_PROVIDER is not set" in e for e in config.errors)


# --- startup validation of models ---------------------------------------------------------

def test_a_provider_whose_configured_model_is_not_served_is_disabled_loudly(caplog) -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = {"some-other-model"}

    with caplog.at_level(logging.WARNING, logger="legalllms.providers"):
        registry = make_registry(stubs)

    assert registry.status("anthropic").state == "disabled"
    assert "not served" in registry.status("anthropic").reason
    assert "claude-test" not in registry.status("anthropic").reason  # model ids stay out of the public reason
    assert "claude-test" in registry.status("anthropic").detail  # ...but are in the log detail
    assert any("PROVIDER DISABLED until restart: provider=anthropic" in r.message for r in caplog.records)
    # ...and it is out of routing, so the fallback carries the load.
    assert _ids(registry.routable_handles(DataClass.USER)) == ["openai"]


def test_healthy_provider_is_marked_ok_after_validation() -> None:
    registry = make_registry()

    assert registry.status("anthropic").state == "ok"
    assert registry.valid_paid_count() == 2


def test_no_valid_paid_provider_is_visible_to_health() -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = set()
    stubs["openai"].served = set()

    assert make_registry(stubs).valid_paid_count() == 0


def test_a_missing_model_env_var_disables_the_provider_instead_of_using_a_default() -> None:
    env = {k: v for k, v in BASE_ENV.items() if k != "ANTHROPIC_MODEL"}
    registry = make_registry(env=env)

    assert registry.status("anthropic").state == "disabled"
    assert "ANTHROPIC_MODEL is not set" in registry.status("anthropic").reason


def test_a_paid_provider_without_prices_is_disabled_because_spend_could_not_be_capped() -> None:
    env = {k: v for k, v in BASE_ENV.items() if k != "OPENAI_PRICE_OUTPUT_PER_MTOK"}
    registry = make_registry(env=env)

    assert registry.status("openai").state == "disabled"
    assert "OPENAI_PRICE_OUTPUT_PER_MTOK" in registry.status("openai").reason


def test_free_providers_do_not_need_prices() -> None:
    assert make_registry().status("groq").state == "ok"


def test_a_rejected_api_key_at_validation_disables_the_provider() -> None:
    stubs = make_stubs()
    stubs["openai"].list_error = failure("auth", status=401, body="invalid api key")

    registry = make_registry(stubs)

    assert registry.status("openai").state == "disabled"
    assert registry.status("openai").category == "auth"
    assert "authentication rejected (HTTP 401)" in registry.status("openai").reason
    assert "invalid api key" not in registry.status("openai").reason  # upstream body: log detail only
    assert "invalid api key" in registry.status("openai").detail


def test_a_transient_model_list_failure_is_retried_then_the_provider_waits_for_its_reprobe() -> None:
    """Listing is free, so it gets quick retries; if it still fails the provider is NOT
    routable (it was never validated) and is re-validated on the backoff schedule."""
    stubs = make_stubs()
    stubs["anthropic"].list_error = busy(body="upstream hiccup")

    registry = make_registry(stubs)

    assert stubs["anthropic"].list_calls == 3  # retried
    assert stubs["anthropic"].probe_calls == 0  # never got as far as the probe
    assert registry.status("anthropic").state == "retrying"
    assert _ids(registry.routable_handles(DataClass.USER)) == ["openai"]  # not routable
    assert registry.valid_paid_count() == 1


def test_a_permanently_disabled_provider_comes_back_only_after_a_restart() -> None:
    """The background loop never re-probes a permanent failure; a restart (a fresh
    validation, here `validate()`) re-enables it once the underlying problem is fixed."""
    clock = FakeClock()
    stubs = make_stubs()
    stubs["anthropic"].served = set()
    registry = make_registry(stubs, clock=clock)
    assert registry.status("anthropic").state == "disabled"

    stubs["anthropic"].served = {"claude-test"}  # fixed upstream...
    clock.advance(24 * 3600)
    registry.reprobe_due()
    assert registry.status("anthropic").state == "disabled"  # ...but nothing re-probes it

    registry.validate("anthropic")  # what a restart does

    assert registry.status("anthropic").state == "ok"
    assert _ids(registry.routable_handles(DataClass.USER)) == ["anthropic", "openai"]


def test_model_alias_matches_its_dated_snapshot() -> None:
    assert model_is_served("claude-x-4", {"claude-x-4-20250101"})
    assert model_is_served("claude-x-4", {"claude-x-4"})
    assert not model_is_served("claude-x-4", {"claude-x-4-mini", "claude-x-40-20250101"})


def test_a_runtime_not_found_error_disables_the_provider_and_fails_over() -> None:
    """A model retired while the app is running: the first request fails over, and the
    provider is taken out of routing (and health) instead of being retried forever."""
    stubs = make_stubs(anthropic=[failure("not_found", status=404, body="model not found")])
    registry = make_registry(stubs)
    provider = ProviderRouter(registry, RetryConfig()).provider_for(DataClass.USER, **NO_SLEEP)

    response = provider.complete([{"role": "user", "content": "hi"}])

    assert response.text.startswith("The term")
    assert registry.status("anthropic").state == "disabled"
    assert _ids(registry.routable_handles(DataClass.USER)) == ["openai"]
    assert len(stubs["openai"].calls) == 1


def test_ok_and_bad_paths_never_leak_secrets_into_the_provider_status_reason() -> None:
    stubs = make_stubs()
    stubs["openai"].list_error = failure("auth", status=401, body="bad key")
    registry = make_registry(stubs)

    assert "k-openai" not in registry.status("openai").reason
