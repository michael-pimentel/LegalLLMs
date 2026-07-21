from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AgentLogger:
    """Appends one JSON record per decision/final-answer event to a JSONL file,
    so tool-call-vs-direct-answer behavior can be compared across providers later."""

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
            "question": question,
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
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "final",
            "provider": provider,
            "model": model,
            "question": question,
            "iterations": iterations,
            "incomplete": incomplete,
            "citation_count": citation_count,
        }
        self._write(record)
        if self.verbose:
            print(
                f"[agent] final iterations={iterations} incomplete={incomplete} citations={citation_count}",
                file=sys.stderr,
            )

    def _write(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
