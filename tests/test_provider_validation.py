"""Provider validation: model listed AND one 1-token probe succeeds.

- permanent failures (401/402/403, 404, not listed, misconfigured) disable a provider
  until restart, with one WARNING and no re-probe;
- transient failures (429/5xx/timeout/"overloaded") are re-probed on a
  1m -> 5m -> 15m -> 1h (capped) schedule that resets on success;
- nothing polls healthy providers, and a paid provider gets exactly one probe per
  startup or re-enable.
"""

from __future__ import annotations

import logging
import time

import pytest

from providers.base import ProviderError, ProviderUnavailable, classify_status, clean_error_body
from providers.registry import REPROBE_BACKOFF_SECONDS, DataClass
from providers.resilient import NoProviderAvailable, ProviderRouter, RetryConfig
from tests._stubs import BASE_ENV, FakeClock, answer, busy, failure, make_registry, make_stubs

MSG = [{"role": "user", "content": "What is the term?"}]
NO_SLEEP = {"sleep": lambda _s: None}


def _ids(handles) -> list[str]:
    return [h.id for h in handles]


def _messages_about(caplog, pid: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if f"provider={pid}" in r.getMessage()]


# --- validation = listed AND probe --------------------------------------------------------------

def test_a_provider_is_valid_only_after_its_model_is_listed_and_one_probe_succeeds() -> None:
    stubs = make_stubs()

    registry = make_registry(stubs)

    for pid, stub in stubs.items():
        assert registry.status(pid).state == "ok"
        assert (stub.list_calls, stub.probe_calls) == (1, 1), pid
    assert "probe succeeded" in registry.status("anthropic").reason


@pytest.mark.parametrize("probe_error,category", [
    (failure("billing", 402, "Payment required to access this resource. Visit your billing tab."), "billing"),  # Cerebras
    (failure("not_found", 404, "Function 'abc': Not found for account 'xyz'"), "not_found"),  # NVIDIA
])
def test_a_listed_but_unpayable_or_uncallable_model_is_never_marked_valid(probe_error, category) -> None:
    """The exact Phase 0 finding: the model IS listed, but the account can't call it."""
    clock = FakeClock()
    stubs = make_stubs()
    stubs["cerebras"].probe_error = probe_error

    registry = make_registry(stubs, clock=clock)
    for _ in range(48):  # two simulated days of background ticks
        clock.advance(3600)
        registry.reprobe_due()

    assert "cerebras-test" in stubs["cerebras"].served  # listed...
    status = registry.status("cerebras")
    assert status.state == "disabled" and status.category == category  # ...never valid
    assert "cerebras" not in _ids(registry.routable_handles(DataClass.SAMPLE))
    assert registry.valid_sample_count() == 2
    assert stubs["cerebras"].calls == []  # no user question ever reached it


def test_a_sample_chain_of_only_an_unpayable_provider_is_unavailable_without_calling_it() -> None:
    stubs = make_stubs()
    stubs["cerebras"].probe_error = failure("billing", 402, "Payment required")
    registry = make_registry(stubs, env={**BASE_ENV, "SAMPLE_PROVIDERS": "cerebras"})

    with pytest.raises(NoProviderAvailable):
        ProviderRouter(registry).provider_for(DataClass.SAMPLE)

    assert stubs["cerebras"].calls == []
    assert stubs["anthropic"].calls == [] and stubs["openai"].calls == []  # and no paid fallback


def test_a_probe_the_provider_rejects_outright_disables_it_until_restart() -> None:
    stubs = make_stubs()
    stubs["groq"].probe_error = failure("bad_request", 400, "max_tokens must be at least 16")

    registry = make_registry(stubs)

    status = registry.status("groq")
    assert status.state == "disabled" and status.category == "rejected"
    assert status.reason == "request rejected by the provider (HTTP 400) during probe; disabled until restart"
    assert "max_tokens must be at least 16" in status.detail  # the WHY is in the log detail


# --- permanent failures: disabled until restart, one WARNING, then quiet -------------------------

@pytest.mark.parametrize("status_code,kind,category", [(401, "auth", "auth"), (402, "billing", "billing"), (403, "auth", "auth")])
def test_401_402_403_disable_until_restart_with_one_warning_and_no_reprobe(caplog, status_code, kind, category) -> None:
    clock = FakeClock()
    stubs = make_stubs()
    stubs["nvidia"].probe_error = failure(kind, status_code, "upstream says no")

    with caplog.at_level(logging.DEBUG, logger="legalllms.providers"):
        registry = make_registry(stubs, clock=clock)
        for _ in range(7 * 24):  # a simulated week of hourly background ticks
            clock.advance(3600)
            assert registry.reprobe_due() == []

    status = registry.status("nvidia")
    assert status.state == "disabled" and status.category == category and status.next_probe_at is None
    assert (stubs["nvidia"].list_calls, stubs["nvidia"].probe_calls) == (1, 1)  # never re-probed
    records = _messages_about(caplog, "nvidia")
    assert len(records) == 1  # one line, then quiet
    assert records[0].levelno == logging.WARNING
    assert f"reason={category}" in records[0].getMessage() and f"HTTP {status_code}" in records[0].getMessage()


def test_a_401_from_the_model_list_disables_without_probing() -> None:
    stubs = make_stubs()
    stubs["openai"].list_error = failure("auth", 401, "invalid api key")

    registry = make_registry(stubs)

    assert registry.status("openai").state == "disabled"
    assert stubs["openai"].list_calls == 1  # auth isn't retried
    assert stubs["openai"].probe_calls == 0


def test_a_runtime_402_disables_until_restart_instead_of_flapping(caplog) -> None:
    """Phase 0's flap: the model list said ok, every request said 402, and a 60s list
    re-check kept re-enabling it. Now a runtime 402 disables it until restart."""
    clock = FakeClock()
    stubs = make_stubs(anthropic=[failure("billing", 402, "Your credit balance is too low")])
    registry = make_registry(stubs, clock=clock)
    router = ProviderRouter(registry, RetryConfig(max_retries=2))

    with caplog.at_level(logging.DEBUG, logger="legalllms.providers"):
        router.provider_for(DataClass.USER, **NO_SLEEP).complete(MSG)  # 402 -> fails over to openai
        for _ in range(24):
            clock.advance(3600)
            registry.reprobe_due()
            router.provider_for(DataClass.USER, **NO_SLEEP).complete(MSG)

    assert registry.status("anthropic").state == "disabled" and registry.status("anthropic").category == "billing"
    assert len(stubs["anthropic"].calls) == 1  # the one request that found out; never routed again
    assert stubs["anthropic"].probe_calls == 1  # the startup probe only: no re-probe
    assert stubs["anthropic"].list_calls == 1
    assert len([r for r in _messages_about(caplog, "anthropic") if "PROVIDER DISABLED" in r.getMessage()]) == 1


def test_a_runtime_404_also_disables_until_restart() -> None:
    stubs = make_stubs(nvidia=[failure("not_found", 404, "Function not found for account")], groq=[busy()] * 9)
    registry = make_registry(stubs)

    ProviderRouter(registry, RetryConfig(max_retries=0)).provider_for(DataClass.SAMPLE, **NO_SLEEP).complete(MSG)

    assert registry.status("nvidia").state == "disabled" and registry.status("nvidia").category == "not_found"


# --- transient failures: re-probe on 1m -> 5m -> 15m -> 1h, reset on success ----------------------

def test_the_backoff_schedule_is_1m_5m_15m_then_hourly() -> None:
    assert REPROBE_BACKOFF_SECONDS == (60.0, 300.0, 900.0, 3600.0)


def test_a_503_is_reprobed_on_the_backoff_schedule_never_early_and_resets_on_success() -> None:
    clock = FakeClock()
    stubs = make_stubs()
    stubs["nvidia"].probe_error = busy(503, "Service temporarily overloaded")
    registry = make_registry(stubs, clock=clock)
    assert registry.status("nvidia").state == "retrying"
    assert "nvidia" not in _ids(registry.routable_handles(DataClass.SAMPLE))

    for expected_delay in (60, 300, 900, 3600, 3600, 3600):  # capped at an hour
        probes = stubs["nvidia"].probe_calls
        assert registry.status("nvidia").next_probe_at - clock.now == expected_delay
        clock.advance(expected_delay - 1)
        assert registry.reprobe_due() == []  # not a second early
        clock.advance(1)
        assert registry.reprobe_due() == ["nvidia"]
        assert stubs["nvidia"].probe_calls == probes + 1  # exactly one probe when due
        assert registry.status("nvidia").state == "retrying"

    stubs["nvidia"].probe_error = None  # the provider recovers
    clock.advance(3600)
    registry.reprobe_due()
    status = registry.status("nvidia")
    assert status.state == "ok" and status.failures == 0 and status.next_probe_at is None
    assert _ids(registry.routable_handles(DataClass.SAMPLE)) == ["groq", "nvidia", "cerebras"]

    # Backoff was reset: the next transient failure starts over at 1 minute, not 1 hour.
    stubs["nvidia"].probe_error = busy(503, "overloaded again")
    registry.validate("nvidia")
    assert registry.status("nvidia").next_probe_at - clock.now == 60


@pytest.mark.parametrize("error", [
    busy(429, "rate limit reached"),
    busy(500, "internal error"),
    busy(529, '{"type":"overloaded_error"}'),
    ProviderError("groq probe failed: ReadTimeout", kind="busy", status=None),
    ProviderError("HTTP 400", kind=classify_status(400, "The model is currently overloaded"), status=400, body="overloaded"),
])
def test_429_5xx_timeouts_and_overloaded_are_transient(error) -> None:
    stubs = make_stubs()
    stubs["groq"].probe_error = error

    registry = make_registry(stubs)

    status = registry.status("groq")
    assert status.state == "retrying" and status.category == "transient"
    assert stubs["groq"].probe_calls == 1  # the probe itself is never retried within a validation


def test_a_transient_failure_logs_a_warning_with_the_next_probe_time(caplog) -> None:
    stubs = make_stubs()
    stubs["nvidia"].probe_error = busy(503, "Service temporarily overloaded")

    with caplog.at_level(logging.WARNING, logger="legalllms.providers"):
        make_registry(stubs)

    [record] = _messages_about(caplog, "nvidia")
    assert "PROVIDER UNAVAILABLE" in record.getMessage() and "next probe in 60s" in record.getMessage()


# --- probe budget: once per startup / re-enable; never poll healthy providers ---------------------

def test_a_paid_provider_is_probed_once_at_startup_and_never_again_while_it_serves_traffic() -> None:
    clock = FakeClock()
    stubs = make_stubs(anthropic=[busy()] * 3 + [answer()] * 20)  # includes a runtime transient failure
    registry = make_registry(stubs, clock=clock)
    router = ProviderRouter(registry, RetryConfig(max_retries=2))

    for _ in range(12):
        try:
            router.provider_for(DataClass.USER, **NO_SLEEP).complete(MSG)
        except ProviderUnavailable:
            pass
        clock.advance(2 * 3600)
        registry.reprobe_due()

    assert stubs["anthropic"].probe_calls == 1
    assert stubs["openai"].probe_calls == 1
    assert registry.status("anthropic").state == "ok"  # a runtime 5xx never disables...
    assert stubs["anthropic"].list_calls == 1  # ...and nothing re-lists or re-probes it


def test_a_paid_provider_is_probed_exactly_once_per_re_enable() -> None:
    clock = FakeClock()
    stubs = make_stubs()
    stubs["anthropic"].probe_script = [busy(529, "Overloaded")]  # startup probe fails, the next succeeds
    registry = make_registry(stubs, clock=clock)
    assert registry.status("anthropic").state == "retrying" and stubs["anthropic"].probe_calls == 1

    clock.advance(59)
    registry.reprobe_due()
    assert stubs["anthropic"].probe_calls == 1  # not early

    clock.advance(1)
    registry.reprobe_due()
    assert registry.status("anthropic").state == "ok" and stubs["anthropic"].probe_calls == 2  # the re-enable

    for _ in range(100):
        clock.advance(3600)
        registry.reprobe_due()
    assert stubs["anthropic"].probe_calls == 2  # and never again while healthy


def test_healthy_providers_are_never_polled() -> None:
    clock = FakeClock()
    stubs = make_stubs()
    registry = make_registry(stubs, clock=clock)
    before = {pid: (s.list_calls, s.probe_calls) for pid, s in stubs.items()}

    for _ in range(24 * 12):  # a simulated day of 5-minute background ticks
        clock.advance(300)
        registry.reprobe_due()

    assert {pid: (s.list_calls, s.probe_calls) for pid, s in stubs.items()} == before


def test_a_runtime_transient_failure_only_cools_the_provider_down() -> None:
    stubs = make_stubs(anthropic=[busy()] * 3)
    registry = make_registry(stubs)

    ProviderRouter(registry, RetryConfig(max_retries=2)).provider_for(DataClass.USER, **NO_SLEEP).complete(MSG)

    assert registry.status("anthropic").state == "ok"  # still validated and routable
    assert registry.in_cooldown("anthropic")  # just moved to the back of the chain for a while
    assert stubs["anthropic"].probe_calls == 1


def test_the_background_thread_reprobes_due_providers_and_stops() -> None:
    clock = FakeClock()
    stubs = make_stubs()
    stubs["nvidia"].probe_script = [busy(503, "overloaded")]
    registry = make_registry(stubs, clock=clock)
    clock.advance(60)

    registry.start_background_reprobing(poll_seconds=0.01)
    try:
        deadline = time.monotonic() + 5
        while registry.status("nvidia").state != "ok" and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        registry.stop_background_reprobing()

    assert registry.status("nvidia").state == "ok" and stubs["nvidia"].probe_calls == 2


# --- the probe request itself ----------------------------------------------------------------------

class _Resp:
    def __init__(self, payload=None, status: int = 200, text: str = "{}") -> None:
        self._payload, self.status_code, self.text, self.headers = payload, status, text, {}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


@pytest.mark.parametrize("pid,cap_param", [("groq", "max_tokens"), ("nvidia", "max_tokens"), ("cerebras", "max_completion_tokens")])
def test_the_openai_compatible_probe_is_one_token_no_tools_and_skips_the_local_limiter(monkeypatch, pid, cap_param) -> None:
    from providers.registry import SPECS, build_provider, load_settings

    sent: dict = {}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, body=json)
        return _Resp({"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {"prompt_tokens": 9, "completion_tokens": 1}})

    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", fake_post)
    env = {**BASE_ENV, f"{pid.upper()}_TOKENS_PER_MINUTE": "1000"}
    provider = build_provider(SPECS[pid], load_settings(SPECS[pid], env))
    provider.rate_limiter.acquire(1000)  # the limiter is full...

    usage = provider.probe()  # ...but the probe doesn't wait on it

    assert sent["url"] == f"{SPECS[pid].base_url}/chat/completions"
    assert sent["body"] == {"model": f"{pid}-test", "messages": [{"role": "user", "content": "ping"}], cap_param: 1}
    assert (usage.input_tokens, usage.output_tokens) == (9, 1)


@pytest.mark.parametrize("response,kind", [
    (_Resp(status=402, text='{"message":"Payment required","code":"payment_required"}'), "billing"),
    (_Resp(status=404, text="Function not found for account"), "not_found"),
    (_Resp(status=503, text="Service temporarily overloaded"), "busy"),
    (_Resp(payload=None, text="<html>bad gateway</html>"), "busy"),  # garbled 200
    (_Resp(payload={"choices": []}), "busy"),
])
def test_openai_compatible_probe_failures_are_classified(monkeypatch, response, kind) -> None:
    from providers.openai_compatible_provider import OpenAICompatibleProvider

    monkeypatch.setattr("providers.openai_compatible_provider.requests.post", lambda url, json, headers, timeout: response)
    provider = OpenAICompatibleProvider("https://example.test/v1", "key", "m", "probe-test")

    with pytest.raises(ProviderError) as exc:
        provider.probe()

    assert exc.value.kind == kind


def test_the_anthropic_probe_is_one_token_with_no_tools_system_or_effort(monkeypatch) -> None:
    from types import SimpleNamespace

    from providers.anthropic_provider import AnthropicProvider

    provider = AnthropicProvider(api_key="k", model="claude-test", effort="low")
    sent: dict = {}

    def fake_create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=8, output_tokens=1), content=[], stop_reason="max_tokens")

    monkeypatch.setattr(provider._client.messages, "create", fake_create)

    usage = provider.probe()

    assert sent == {"model": "claude-test", "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}]}
    assert (usage.input_tokens, usage.output_tokens) == (8, 1)


# --- classification and redaction -----------------------------------------------------------------

@pytest.mark.parametrize("status,body,kind", [
    (402, "", "billing"),
    (400, "You have reached your specified API usage limits. You will regain access on 2026-10-01.", "billing"),
    (400, "Your credit balance is too low to access the Anthropic API.", "billing"),
    (401, "", "auth"),
    (403, "", "auth"),
    (400, "The model is overloaded, please retry", "busy"),
    (529, "", "busy"),
    (400, "prompt is too long", "bad_request"),
])
def test_classify_status_covers_spend_limits_and_overloaded(status, body, kind) -> None:
    assert classify_status(status, body) == kind


@pytest.mark.parametrize("secret", [
    "sk-proj-AbCdEf1234567890", "sk-ant-api03-AbCdEf123456", "sk-AbCdEf1234567890", "gsk_AbCdEf1234567890",
    "nvapi-AbCdEf1234567890", "csk-AbCdEf1234567890", "hf_AbCdEf1234567890",
])
def test_upstream_error_bodies_are_scrubbed_of_key_shaped_tokens(secret) -> None:
    cleaned = clean_error_body(f'{{"error": "Incorrect API key provided: {secret}. You can find your key..."}}')

    assert secret not in cleaned and "[redacted-key]" in cleaned
    assert "Incorrect API key provided" in cleaned  # the useful part survives


def test_bearer_tokens_are_scrubbed_but_ordinary_words_are_not() -> None:
    cleaned = clean_error_body("Authorization: Bearer abcdefghijklmnop123 was rejected for task-123 (risk-free)")

    assert "abcdefghijklmnop123" not in cleaned and "Bearer [redacted]" in cleaned
    assert "task-123" in cleaned and "risk-free" in cleaned


# --- decision 4, kept deliberately: a spend limit fails CLOSED until restart ------------------------

SPEND_LIMIT_ERRORS = [
    failure("billing", 400, "You have reached your specified API usage limits. You will regain access on 2026-10-01 at 00:00 UTC."),
    failure("billing", 402, '{"type":"error","error":{"type":"billing_error","message":"Your credit balance is too low."}}'),
]


@pytest.mark.parametrize("error", SPEND_LIMIT_ERRORS)
def test_a_spend_limit_disables_uploads_until_restart_even_when_it_says_when_access_resumes(caplog, error) -> None:
    """No automatic re-probe, even after the stated reset time: a tripped console limit
    means the app's own $0.65/day cap didn't stop spending first, so uploads stay off
    until someone looks and restarts."""
    clock = FakeClock()
    env = {k: v for k, v in BASE_ENV.items() if k != "FALLBACK_PROVIDER"}  # one paid provider, like the pilot
    stubs = make_stubs(anthropic=[error])
    registry = make_registry(stubs, env=env, clock=clock)
    router = ProviderRouter(registry, RetryConfig(max_retries=2))

    with caplog.at_level(logging.DEBUG, logger="legalllms.providers"):
        with pytest.raises(ProviderUnavailable):
            router.provider_for(DataClass.USER, **NO_SLEEP).complete(MSG)
        for _ in range(14 * 24):  # two weeks of hourly ticks: well past any "regain access" time
            clock.advance(3600)
            registry.reprobe_due()

    status = registry.status("anthropic")
    assert status.state == "disabled" and status.category == "billing"
    assert stubs["anthropic"].probe_calls == 1  # the startup probe only; never re-probed
    assert len(stubs["anthropic"].calls) == 1  # the one request that hit the limit; not retried
    with pytest.raises(NoProviderAvailable):
        router.provider_for(DataClass.USER)
    uploads = [(r.levelno, r.getMessage()) for r in caplog.records if "UPLOADS UNAVAILABLE" in r.getMessage()]
    assert uploads == [(logging.ERROR, "UPLOADS UNAVAILABLE: no paid provider")]  # once, when the last one went


def test_losing_the_primary_while_the_fallback_works_does_not_log_uploads_unavailable(caplog) -> None:
    stubs = make_stubs(anthropic=[SPEND_LIMIT_ERRORS[0]])
    registry = make_registry(stubs)

    with caplog.at_level(logging.DEBUG, logger="legalllms.providers"):
        ProviderRouter(registry, RetryConfig(max_retries=0)).provider_for(DataClass.USER, **NO_SLEEP).complete(MSG)

    assert registry.status("anthropic").state == "disabled"
    assert not [r for r in caplog.records if "UPLOADS UNAVAILABLE" in r.getMessage()]
