"""scripts/check_models.py (pre-deploy model check) and the render.yaml it reads.

The script is driven with stub providers here, so nothing touches the network. The
render.yaml tests pin the deploy settings CLAUDE.md requires: production mode,
TRUST_PROXY, every writable path on the persistent disk, and routing that passes the
data-routing policy with every referenced provider fully configured.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from providers.registry import PAID_PROVIDER_IDS, SAMPLE_PROVIDER_IDS, SPECS, load_routing_config
from scripts import check_models
from tests._stubs import BASE_ENV, failure, make_stubs

REPO = Path(__file__).resolve().parent.parent
RENDER_YAML = REPO / "render.yaml"


def _factory(stubs):
    return lambda spec, settings: stubs[spec.id]


# --- check() ---------------------------------------------------------------------------

def test_every_referenced_provider_is_listed_and_probed_once() -> None:
    stubs = make_stubs()

    results, errors = check_models.check(BASE_ENV, factory=_factory(stubs))

    assert errors == []
    assert [(r.provider, r.role, r.ok) for r in results] == [
        ("anthropic", "primary", True), ("openai", "fallback", True),
        ("groq", "sample", True), ("nvidia", "sample", True), ("cerebras", "sample", True),
    ]
    assert all(stub.probe_calls == 1 for stub in stubs.values())
    assert check_models.healthy(results)


def test_a_model_the_account_does_not_list_fails_with_the_listed_count() -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = {"claude-other", "claude-older"}

    results, _ = check_models.check(BASE_ENV, factory=_factory(stubs))

    primary = results[0]
    assert (primary.provider, primary.ok, primary.outcome) == ("anthropic", False, "disabled: not_found")
    assert "'claude-test'" in primary.detail and "2 models listed" in primary.detail
    assert stubs["anthropic"].probe_calls == 0


def test_no_probe_only_lists_models() -> None:
    stubs = make_stubs()
    stubs["groq"].served = {"something-else"}

    results, _ = check_models.check(BASE_ENV, probe=False, factory=_factory(stubs))

    assert all(stub.probe_calls == 0 for stub in stubs.values())
    by_id = {r.provider: r for r in results}
    assert by_id["anthropic"].outcome == "listed (not probed)"
    assert not by_id["groq"].ok and "--list groq" in by_id["groq"].detail


def test_healthy_needs_a_paid_and_a_sample_provider() -> None:
    stubs = make_stubs()
    for pid in ("groq", "nvidia", "cerebras"):
        stubs[pid].probe_error = failure("billing", 402)

    results, _ = check_models.check(BASE_ENV, factory=_factory(stubs))

    assert not check_models.healthy(results)


def test_a_free_provider_as_primary_is_reported_not_checked() -> None:
    env = {**BASE_ENV, "PRIMARY_PROVIDER": "groq", "FALLBACK_PROVIDER": ""}

    results, errors = check_models.check(env, factory=_factory(make_stubs()))

    assert any("PRIMARY_PROVIDER='groq' is not a paid provider" in e for e in errors)
    assert [r.role for r in results] == ["sample", "sample", "sample"]
    assert not check_models.healthy(results)


def test_list_served_works_before_a_model_or_prices_are_set() -> None:
    stubs = make_stubs()
    stubs["anthropic"].served = {"claude-b", "claude-a"}
    env = {"ANTHROPIC_API_KEY": "k-anthropic"}

    assert check_models.list_served("anthropic", env, _factory(stubs)) == ["claude-a", "claude-b"]


# --- render.yaml overlay -----------------------------------------------------------------

def test_deploy_env_takes_plain_values_from_render_and_only_secrets_from_local(tmp_path) -> None:
    blueprint = tmp_path / "render.yaml"
    blueprint.write_text(
        "services:\n"
        "  - type: web\n"
        "    envVars:\n"
        "      - key: PRIMARY_PROVIDER\n        value: anthropic\n"
        "      - key: ANTHROPIC_MODEL\n        value: claude-deploy\n"
        "      - key: ANTHROPIC_PRICE_INPUT_PER_MTOK\n        value: \"1\"\n"
        "      - key: ANTHROPIC_API_KEY\n        sync: false\n",
        encoding="utf-8",
    )
    local = {"ANTHROPIC_API_KEY": "k-local", "ANTHROPIC_MODEL": "claude-local", "FALLBACK_PROVIDER": "openai"}

    values, secrets = check_models.read_render_env(blueprint)
    env = check_models.deploy_env(values, secrets, local)

    assert env == {
        "PRIMARY_PROVIDER": "anthropic", "ANTHROPIC_MODEL": "claude-deploy",
        "ANTHROPIC_PRICE_INPUT_PER_MTOK": "1", "ANTHROPIC_API_KEY": "k-local",
    }


def test_output_never_contains_a_key(tmp_path, monkeypatch, capsys) -> None:
    for name in list(BASE_ENV):
        monkeypatch.setenv(name, BASE_ENV[name])
    stubs = make_stubs()
    # An upstream body that echoes a key-shaped token must be scrubbed in the output.
    stubs["nvidia"].probe_error = failure("auth", 401, body="invalid key nvapi-SECRETSECRETSECRET1234")

    status = check_models.main(["--env-file", str(tmp_path / "missing.env")], factory=_factory(stubs))

    out = capsys.readouterr().out
    assert status == 0
    assert "FAIL  nvidia" in out
    assert "SECRETSECRET" not in out
    for name, value in BASE_ENV.items():
        if name.endswith("_API_KEY"):
            assert value not in out


# --- the real render.yaml ----------------------------------------------------------------

@pytest.fixture(scope="module")
def render_env() -> tuple[dict[str, str], list[str]]:
    return check_models.read_render_env(RENDER_YAML)


def test_render_runs_in_production_behind_the_trusted_proxy(render_env) -> None:
    values, _ = render_env
    assert values["ENV"] == "production"
    assert values["TRUST_PROXY"].strip().lower() in {"1", "true", "yes", "on"}
    assert values.get("CSP_REPORT_ONLY", "false").lower() != "true"


def test_render_puts_every_writable_path_on_the_disk(render_env) -> None:
    import yaml

    service = yaml.safe_load(RENDER_YAML.read_text(encoding="utf-8"))["services"][0]
    mount = service["disk"]["mountPath"].rstrip("/")
    assert mount != "/app/data"  # the image's sample contract lives there
    values, _ = render_env
    for name in ("DATA_FOLDER", "CHROMA_PERSIST_DIR", "AUTH_DB_PATH", "AGENT_LOG_PATH"):
        assert values[name].startswith(mount + "/"), name


def test_render_routing_passes_policy_and_is_fully_configured(render_env) -> None:
    values, secrets = render_env
    config = load_routing_config(values)

    assert config.errors == []
    assert config.primary in PAID_PROVIDER_IDS
    assert config.sample and set(config.sample) <= SAMPLE_PROVIDER_IDS
    for pid in (config.primary, config.fallback, *config.sample):
        if not pid:
            continue
        prefix = pid.upper()
        assert values.get(f"{prefix}_MODEL"), f"{prefix}_MODEL"
        assert SPECS[pid].api_key_env in secrets  # prompted at deploy, never in the repo
        if pid in PAID_PROVIDER_IDS:
            assert float(values[f"{prefix}_PRICE_INPUT_PER_MTOK"]) > 0
            assert float(values[f"{prefix}_PRICE_OUTPUT_PER_MTOK"]) > 0
    assert float(values["GLOBAL_DAILY_SPEND_CAP_USD"]) > 0


def test_render_commits_no_secret_values(render_env) -> None:
    values, _ = render_env
    assert not [k for k in values if k.endswith(("_API_KEY", "_TOKEN", "_SECRET"))]
