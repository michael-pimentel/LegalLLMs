from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

request_logger = logging.getLogger("legalllms.requests")


class AgentLogger:
    """Appends one JSON record per decision / final answer / request to a JSONL
    file, so tool-call-vs-direct-answer behavior and per-request cost and
    latency can be analysed later.

    Privacy: NO question text, answer text, or document text is ever written
    here — only ids, counts, sizes and timings. (Questions contain deal details.)
    """

    def __init__(self, log_path: str | Path | None = None, verbose: bool = False) -> None:
        self.log_path = Path(log_path or os.getenv("AGENT_LOG_PATH", "./logs/agent_trace.jsonl"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

    def log_decision(
        self,
        *,
        provider: str,
        model: str,
        question: str,
        iteration: int,
        decision: str,
        tool_names: list[str] | None = None,
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "decision",
            "provider": provider,
            "model": model,
            "question_chars": len(question),
            "iteration": iteration,
            "decision": decision,
            "tool_names": tool_names or [],
        }
        self._write(record)
        if self.verbose:
            names = f" ({', '.join(tool_names)})" if tool_names else ""
            print(f"[agent] iter={iteration} provider={provider} decision={decision}{names}", file=sys.stderr)

    def log_final(
        self,
        *,
        provider: str,
        model: str,
        question: str,
        iterations: int,
        incomplete: bool,
        citation_count: int,
        abstained: bool = False,
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "final",
            "provider": provider,
            "model": model,
            "question_chars": len(question),
            "iterations": iterations,
            "incomplete": incomplete,
            "citation_count": citation_count,
            "abstained": abstained,
        }
        self._write(record)
        if self.verbose:
            print(
                f"[agent] final iterations={iterations} incomplete={incomplete} "
                f"citations={citation_count} abstained={abstained}",
                file=sys.stderr,
            )

    def log_request(
        self,
        *,
        owner: str,
        status: str,
        data_class: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        est_cost_usd: float,
        latency_ms: int,
        calls: int,
        failover: bool,
        iterations: int | None = None,
        abstained: bool = False,
    ) -> None:
        """One record per chat request: who, which provider/model actually served
        it, tokens in/out, estimated cost, latency. Also emitted as a normal log
        line so it shows up in the platform's log stream."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "request",
            "owner": owner,
            "status": status,
            "data_class": data_class,
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "est_cost_usd": round(est_cost_usd, 6),
            "latency_ms": latency_ms,
            "provider_calls": calls,
            "failover": failover,
            "iterations": iterations,
            "abstained": abstained,
        }
        self._write(record)
        request_logger.info("chat_request %s", json.dumps(record, sort_keys=True))

    def _write(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
