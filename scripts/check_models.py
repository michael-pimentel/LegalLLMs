"""Check that the configured model ids are served and callable, before a deploy.
Manual: needs real keys; not collected by pytest (it lives outside tests/).

For every provider the routing config references (PRIMARY_PROVIDER, FALLBACK_PROVIDER,
SAMPLE_PROVIDERS) it runs the app's own startup validation: the model must be LISTED
by the provider AND one 1-token probe must succeed. The probe is a real completion
(a few tokens; on a paid provider a tiny fraction of a cent). --no-probe only lists
models, which costs nothing.

Settings come from the environment and .env (the shell wins, as in server.py). With
--render-yaml, the deploy's settings are used instead: the plain values from
render.yaml, plus only the `sync: false` keys (the API keys) from your local env. So
it checks the routing and model ids that will actually deploy, with your keys.

Usage:
  .venv/Scripts/python scripts/check_models.py [--render-yaml render.yaml] [--no-probe]
  .venv/Scripts/python scripts/check_models.py --list groq [nvidia ...]

Never prints keys (only whether each is set); upstream error bodies are scrubbed with
clean_error_body(). Exit status: 0 when at least one paid provider and one sample
provider pass (what /api/health calls "ok"), else 1.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402
from dotenv import dotenv_values  # noqa: E402

from providers.base import BaseLLMProvider, ProviderError, clean_error_body  # noqa: E402
from providers.registry import (  # noqa: E402
    SPECS,
    STATE_OK,
    TIER_PAID,
    ConfigError,
    ProviderRegistry,
    ProviderSettings,
    ProviderSpec,
    build_provider,
    load_routing_config,
    load_settings,
    model_is_served,
)

Factory = Callable[[ProviderSpec, ProviderSettings], BaseLLMProvider]


@dataclass(frozen=True)
class Result:
    provider: str
    role: str
    model: str
    ok: bool
    outcome: str  # short label: "ok", "disabled: not_found", "listed (not probed)", ...
    detail: str   # scrubbed explanation; may quote an upstream error body


# --- settings ------------------------------------------------------------------------

def load_local_env(env_file: Path | None) -> dict[str, str]:
    """.env, then the process environment on top (the shell wins, like load_dotenv())."""
    env: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        env.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    env.update(os.environ)
    return env


def read_render_env(path: Path) -> tuple[dict[str, str], list[str]]:
    """(plain values, names of `sync: false` secrets) of the web service in a Blueprint."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    services = [s for s in data.get("services") or [] if s.get("type") == "web"]
    if len(services) != 1:
        raise ValueError(f"{path}: expected exactly one web service, found {len(services)}")
    values: dict[str, str] = {}
    secrets: list[str] = []
    for item in services[0].get("envVars") or []:
        key = item.get("key")
        if not key:
            continue
        if "value" in item:
            values[key] = str(item["value"])
        elif item.get("sync") is False:
            secrets.append(key)
    return values, secrets


def deploy_env(render_values: Mapping[str, str], secrets: list[str], local: Mapping[str, str]) -> dict[str, str]:
    """What the deployed service will see: render.yaml's values plus only the secret
    keys from the local env. Other local settings (a FALLBACK_PROVIDER, a timeout)
    are left out, since Render won't have them either."""
    env = dict(render_values)
    env.update({name: local[name] for name in secrets if local.get(name)})
    return env


# --- checks --------------------------------------------------------------------------

def _outcome(state: str, category: str) -> str:
    return "ok" if state == STATE_OK else f"{state}: {category}"


def _list_only(pid: str, role: str, model: str, env: Mapping[str, str], factory: Factory) -> Result:
    spec = SPECS[pid]
    try:
        settings = load_settings(spec, env)
        served = factory(spec, settings).list_models()
    except (ConfigError, ValueError) as exc:
        return Result(pid, role, model, False, "misconfigured", str(exc))
    except ProviderError as exc:
        return Result(pid, role, model, False, f"model list failed: {exc.kind}", clean_error_body(exc.body or exc))
    if model_is_served(settings.model, served):
        return Result(pid, role, model, True, "listed (not probed)", f"{len(served)} models listed")
    return Result(
        pid, role, model, False, "not listed",
        f"{settings.model!r} is not among the {len(served)} models listed; see --list {pid}",
    )


def check(env: Mapping[str, str], *, probe: bool = True, factory: Factory = build_provider) -> tuple[list[Result], list[str]]:
    """Validate every provider the routing config references. Returns the results and
    the routing config errors (e.g. a free provider named as PRIMARY_PROVIDER)."""
    config = load_routing_config(env)
    registry = ProviderRegistry(config, env=env, factory=factory)
    results: list[Result] = []
    for pid in registry.referenced_ids():
        role = registry.role(pid)
        model = (env.get(f"{pid.upper()}_MODEL") or "").strip() or "-"
        if probe:
            status = registry.validate(pid)
            results.append(Result(pid, role, model, status.state == STATE_OK, _outcome(status.state, status.category), status.detail))
        else:
            results.append(_list_only(pid, role, model, env, factory))
    return results, config.errors


def healthy(results: list[Result]) -> bool:
    """At least one paid and one sample provider pass: /api/health's "ok"."""
    paid_ok = any(r.ok for r in results if r.role in ("primary", "fallback"))
    sample_ok = any(r.ok for r in results if r.role == "sample")
    return paid_ok and sample_ok


def list_served(pid: str, env: Mapping[str, str], factory: Factory = build_provider) -> list[str]:
    """Every model id `pid` lists for this key, to pick a <PROVIDER>_MODEL from. Works
    before a model or prices are set (placeholders fill them; nothing is called)."""
    spec = SPECS[pid]
    prefix = pid.upper()
    filled = dict(env)
    filled.setdefault(f"{prefix}_MODEL", "-")
    if not filled[f"{prefix}_MODEL"].strip():
        filled[f"{prefix}_MODEL"] = "-"
    if spec.tier == TIER_PAID:
        for suffix in ("_PRICE_INPUT_PER_MTOK", "_PRICE_OUTPUT_PER_MTOK"):
            if not (filled.get(prefix + suffix) or "").strip():
                filled[prefix + suffix] = "0"
    return sorted(factory(spec, load_settings(spec, filled)).list_models())


# --- CLI -----------------------------------------------------------------------------

def _print_results(results: list[Result], errors: list[str]) -> None:
    for error in errors:
        print(f"ROUTING CONFIG ERROR: {error}")
    if not results:
        print("No providers are referenced (set PRIMARY_PROVIDER and SAMPLE_PROVIDERS).")
        return
    width_model = max(len(r.model) for r in results)
    for r in results:
        print(f"{'PASS' if r.ok else 'FAIL'}  {r.provider:<9} {r.role:<8} {r.model:<{width_model}}  {r.outcome}")
        if r.detail and not r.ok:
            print(f"      {r.detail}")


def main(argv: list[str] | None = None, *, factory: Factory = build_provider) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env-file", type=Path, default=REPO / ".env", help="local .env with the keys (default: repo .env)")
    parser.add_argument("--render-yaml", type=Path, help="check the deploy's settings from this Blueprint, with local keys")
    parser.add_argument("--no-probe", action="store_true", help="only check that each model is listed (no completion call)")
    parser.add_argument("--list", nargs="+", metavar="PROVIDER", choices=sorted(p for p in SPECS if p != "ollama"),
                        help="print every model id these providers list for your key, then exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the registry's own log lines")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.CRITICAL)

    local = load_local_env(args.env_file)
    env: Mapping[str, str] = local
    if args.render_yaml:
        values, secrets = read_render_env(args.render_yaml)
        env = deploy_env(values, secrets, local)
        print(f"Using {args.render_yaml} (plain values) + local secrets:")
        for name in secrets:
            print(f"  {name}: {'set' if local.get(name) else 'NOT SET locally'}")

    if args.list:
        status = 0
        for pid in args.list:
            try:
                models = list_served(pid, env, factory)
            except (ConfigError, ValueError) as exc:
                print(f"{pid}: {exc}")
                status = 1
                continue
            except ProviderError as exc:
                print(f"{pid}: model list failed ({exc.kind}): {clean_error_body(exc.body or exc)}")
                status = 1
                continue
            print(f"{pid}: {len(models)} models")
            for model in models:
                print(f"  {model}")
        return status

    if not args.no_probe:
        print("Probing: one 1-token request per provider (a paid provider is billed a few tokens).")
    results, errors = check(env, probe=not args.no_probe, factory=factory)
    _print_results(results, errors)
    ok = healthy(results)
    print("Result: " + ("ok (a paid and a sample provider pass)" if ok else
                        "NOT ok: uploads or the sample would be unavailable (/api/health would say degraded)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
