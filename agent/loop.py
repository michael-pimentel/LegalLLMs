from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ingest.embed_store import ChromaIngestor
from providers.base import BaseLLMProvider
from tools import TOOL_SPECS, ToolExecutor

from .logging import AgentLogger
from .prompts import FORCE_ANSWER_NUDGE, SYSTEM_PROMPT, build_initial_message

MAX_TOOL_ITERATIONS = 5

_CITATION_LINE_RE = re.compile(r"(?im)^[ \t]*CITATIONS:[ \t]*(.*?)[ \t]*$")


@dataclass
class Citation:
    chunk_id: str
    parent_section: str


@dataclass
class ToolTraceEntry:
    iteration: int
    tool_name: str
    arguments: dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    citations: list[Citation]
    incomplete: bool
    iterations: int
    tool_trace: list[ToolTraceEntry] = field(default_factory=list)


def _extract_citations(text: str) -> tuple[str, list[str]]:
    match = _CITATION_LINE_RE.search(text)
    if not match:
        return text.strip(), []
    ids = [part.strip() for part in match.group(1).split(",") if part.strip()]
    clean_text = (text[: match.start()] + text[match.end():]).strip()
    return clean_text, ids


def _validate_citations(ids: list[str], ingestor: ChromaIngestor, owner: str) -> list[Citation]:
    """Cross-check every cited chunk_id against ChromaDB; silently drop ids the
    model hallucinated (or that belong to another owner) rather than surfacing
    a citation that doesn't exist for this caller."""
    citations: list[Citation] = []
    seen: set[str] = set()
    for chunk_id in ids:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = ingestor.get_chunk(chunk_id, owner=owner)
        if chunk is None:
            continue
        citations.append(Citation(chunk_id=chunk_id, parent_section=chunk["metadata"].get("parent_section", "")))
    return citations


class AgentLoop:
    """Retrieve -> decide -> tool-call -> answer loop with a bounded tool budget."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        ingestor: ChromaIngestor,
        *,
        owner: str,
        provider_name: str = "unknown",
        model_name: str = "unknown",
        max_iterations: int = MAX_TOOL_ITERATIONS,
        logger: AgentLogger | None = None,
    ) -> None:
        self.provider = provider
        self.ingestor = ingestor
        self.owner = owner
        self.executor = ToolExecutor(ingestor, owner)
        self.provider_name = provider_name
        self.model_name = model_name
        self.max_iterations = max_iterations
        self.logger = logger or AgentLogger()

    def ask(self, question: str, *, initial_top_k: int = 5) -> AgentResult:
        retrieved = self.ingestor.query(question, owner=self.owner, top_k=initial_top_k)
        messages: list[dict[str, Any]] = [{"role": "user", "content": build_initial_message(question, retrieved)}]
        trace: list[ToolTraceEntry] = []

        for iteration in range(self.max_iterations):
            response = self.provider.complete(messages, system_prompt=SYSTEM_PROMPT, tools=TOOL_SPECS)

            if not response.tool_calls:
                self._log_decision(question, iteration, "direct_answer")
                return self._finalize(question, response.text, trace, incomplete=False, iterations=iteration + 1)

            self._log_decision(question, iteration, "tool_call", [c.name for c in response.tool_calls])
            messages.append({"role": "assistant", "content": response.text, "tool_calls": response.tool_calls})
            for call in response.tool_calls:
                result = self.executor.dispatch(call.name, call.arguments)
                trace.append(ToolTraceEntry(iteration=iteration, tool_name=call.name, arguments=call.arguments))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        self._log_decision(question, self.max_iterations, "cap_reached")
        messages.append({"role": "user", "content": FORCE_ANSWER_NUDGE})
        response = self.provider.complete(messages, system_prompt=SYSTEM_PROMPT, tools=None)
        return self._finalize(question, response.text, trace, incomplete=True, iterations=self.max_iterations)

    def _log_decision(self, question: str, iteration: int, decision: str, tool_names: list[str] | None = None) -> None:
        self.logger.log_decision(
            provider=self.provider_name,
            model=self.model_name,
            question=question,
            iteration=iteration,
            decision=decision,
            tool_names=tool_names,
        )

    def _finalize(
        self,
        question: str,
        text: str,
        trace: list[ToolTraceEntry],
        *,
        incomplete: bool,
        iterations: int,
    ) -> AgentResult:
        clean_text, raw_ids = _extract_citations(text)
        citations = _validate_citations(raw_ids, self.ingestor, self.owner)
        self.logger.log_final(
            provider=self.provider_name,
            model=self.model_name,
            question=question,
            iterations=iterations,
            incomplete=incomplete,
            citation_count=len(citations),
        )
        return AgentResult(
            answer=clean_text,
            citations=citations,
            incomplete=incomplete,
            iterations=iterations,
            tool_trace=trace,
        )
