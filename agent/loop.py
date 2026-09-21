from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ingest.embed_store import ChromaIngestor
from providers.base import BaseLLMProvider, LLMResponse
from tools import TOOL_SPECS, ToolExecutor

from .logging import AgentLogger
from .prompts import EMPTY_ANSWER_NUDGE, FORCE_ANSWER_NUDGE, SYSTEM_PROMPT, build_initial_message

# Cap on tool-calling turns before the model is forced to answer. Together with
# the wall-clock deadline this is what keeps "it's not in the contract" answers
# (which naturally search a bit before giving up) inside ~30 seconds.
MAX_TOOL_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "3"))
DEFAULT_DEADLINE_SECONDS = float(os.getenv("AGENT_DEADLINE_SECONDS", "30"))

# A CITATIONS line, tolerant of the markdown models like to wrap it in:
#   CITATIONS: a, b      *CITATIONS:*      **CITATIONS:** a, b      **CITATIONS**: a
#   - CITATIONS: a       > citations: a    _CITATIONS:_ a
_CITATION_HEADER_RE = re.compile(
    r"^[ \t>]*(?:[-*•][ \t]+)?[*_`]*[ \t]*CITATIONS[ \t]*[*_`]*[ \t]*:[ \t]*[*_`]*[ \t]*(?P<ids>.*?)[ \t]*$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^[ \t]*[-*•][ \t]+(?P<item>\S.*?)[ \t]*$")
_ID_DECORATION = " \t*_`'\"[]()<>"

# "NOT IN CONTRACT" (the marker the prompt asks for) and close variants.
_ABSTAIN_MARKER_RE = re.compile(
    r"^\W*NOT[ _-]+IN[ _-]+(?:THE[ _-]+|THIS[ _-]+|YOUR[ _-]+)?(?:CONTRACT|AGREEMENT|DOCUMENTS?)\b\W*",
    re.IGNORECASE,
)
# Fallback for models that ignore the marker: a SHORT answer whose FIRST SENTENCE
# says the information isn't there. Deliberately narrow so a substantive answer
# that merely mentions a gap keeps its citations: only the first sentence counts,
# a contrastive opener ("The contract doesn't specify X, but ...") is a partial
# answer rather than an abstention, and long answers are never touched.
_ABSTAIN_PHRASES = (
    "not in this contract", "not in the contract", "not in your contract", "not found in",
    "does not contain", "doesn't contain", "do not contain", "does not include", "doesn't include",
    "does not specify", "doesn't specify", "does not mention", "doesn't mention",
    "does not address", "doesn't address", "does not say", "doesn't say", "does not appear", "doesn't appear",
    "could not find", "couldn't find", "cannot find", "can't find", "could not locate", "couldn't locate",
    "no clause", "no provision", "no mention", "no information", "no language",
    "not specified", "not mentioned", "not addressed", "is not addressed", "isn't addressed", "not covered",
)
_ABSTAIN_MAX_CHARS = 400
_FIRST_SENTENCE_RE = re.compile(r"(?<=[.!?])\s|\n")
_CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|except|whereas|while)\b", re.IGNORECASE)
_DEFAULT_ABSTAIN_TEXT = "This isn't covered in your contract."


class EmptyAnswerError(Exception):
    """The model returned no answer text, even after one retry."""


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
    abstained: bool = False


def _split_ids(raw: str) -> list[str]:
    # Comma/semicolon only: chunk ids can contain spaces (they embed the filename).
    parts = re.split(r"[,;]", raw)
    return [cleaned for part in parts if (cleaned := part.strip(_ID_DECORATION))]


def _extract_citations(text: str) -> tuple[str, list[str]]:
    """Pull every CITATIONS line (and bullet list under an empty one) out of the
    answer. Returns (answer text without them, chunk ids in order)."""
    lines = text.splitlines()
    kept: list[str] = []
    ids: list[str] = []
    found = False
    i = 0
    while i < len(lines):
        match = _CITATION_HEADER_RE.match(lines[i])
        if not match:
            kept.append(lines[i])
            i += 1
            continue
        found = True
        inline = _split_ids(match.group("ids"))
        ids.extend(inline)
        i += 1
        if not inline:
            # "CITATIONS:" followed by a bullet list of ids.
            while i < len(lines) and (bullet := _BULLET_RE.match(lines[i])):
                ids.extend(_split_ids(bullet.group("item")))
                i += 1
    if not found:
        return text.strip(), []
    return "\n".join(kept).strip(), ids


def _detect_abstention(answer: str) -> tuple[str, bool]:
    """(answer with any NOT IN CONTRACT marker removed, whether it abstains)."""
    marker = _ABSTAIN_MARKER_RE.match(answer)
    if marker:
        return (answer[marker.end():].strip() or _DEFAULT_ABSTAIN_TEXT), True
    if len(answer) <= _ABSTAIN_MAX_CHARS:
        first_sentence = _FIRST_SENTENCE_RE.split(answer.strip(), maxsplit=1)[0]
        if any(phrase in first_sentence.lower() for phrase in _ABSTAIN_PHRASES) and not _CONTRAST_RE.search(first_sentence):
            return answer, True
    return answer, False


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
    """Retrieve -> decide -> tool-call -> answer loop with a bounded tool budget
    and a wall-clock deadline."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        ingestor: ChromaIngestor,
        *,
        owner: str,
        provider_name: str = "unknown",
        model_name: str = "unknown",
        max_iterations: int = MAX_TOOL_ITERATIONS,
        deadline_seconds: float = DEFAULT_DEADLINE_SECONDS,
        should_stop: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        logger: AgentLogger | None = None,
    ) -> None:
        self.provider = provider
        self.ingestor = ingestor
        self.owner = owner
        self.executor = ToolExecutor(ingestor, owner)
        self.provider_name = provider_name
        self.model_name = model_name
        self.max_iterations = max_iterations
        self.deadline_seconds = deadline_seconds
        self.should_stop = should_stop
        self.clock = clock
        self.logger = logger or AgentLogger()

    def ask(self, question: str, *, initial_top_k: int = 5) -> AgentResult:
        started = self.clock()
        retrieved = self.ingestor.query(question, owner=self.owner, top_k=initial_top_k)
        messages: list[dict[str, Any]] = [{"role": "user", "content": build_initial_message(question, retrieved)}]
        trace: list[ToolTraceEntry] = []

        iterations_done = 0
        wrap_up_reason = "cap_reached"
        for iteration in range(self.max_iterations):
            if self.clock() - started >= self.deadline_seconds:
                wrap_up_reason = "deadline"
                break
            if self.should_stop is not None and self.should_stop():
                wrap_up_reason = "budget"
                break

            response = self.provider.complete(messages, system_prompt=SYSTEM_PROMPT, tools=TOOL_SPECS)

            if not response.tool_calls:
                self._log_decision(question, iteration, "direct_answer")
                return self._finalize(question, response, messages, trace, incomplete=False, iterations=iteration + 1)

            self._log_decision(question, iteration, "tool_call", [c.name for c in response.tool_calls])
            messages.append({"role": "assistant", "content": response.text, "tool_calls": response.tool_calls})
            for call in response.tool_calls:
                result = self.executor.dispatch(call.name, call.arguments)
                trace.append(ToolTraceEntry(iteration=iteration, tool_name=call.name, arguments=call.arguments))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            iterations_done = iteration + 1

        self._log_decision(question, iterations_done, wrap_up_reason)
        messages.append({"role": "user", "content": FORCE_ANSWER_NUDGE})
        response = self.provider.complete(messages, system_prompt=SYSTEM_PROMPT, tools=None)
        return self._finalize(question, response, messages, trace, incomplete=True, iterations=iterations_done)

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
        response: LLMResponse,
        messages: list[dict[str, Any]],
        trace: list[ToolTraceEntry],
        *,
        incomplete: bool,
        iterations: int,
    ) -> AgentResult:
        clean_text, raw_ids = _extract_citations(response.text)

        if not clean_text.strip():
            # Reasoning models can burn their whole output budget "thinking" and
            # return nothing; a transient glitch can too. One retry, then give up
            # loudly rather than show the user a blank answer.
            retry = self.provider.complete(
                messages + [{"role": "user", "content": EMPTY_ANSWER_NUDGE}],
                system_prompt=SYSTEM_PROMPT,
                tools=None,
            )
            clean_text, raw_ids = _extract_citations(retry.text)
            if not clean_text.strip():
                raise EmptyAnswerError("the model returned an empty answer twice")

        clean_text, abstained = _detect_abstention(clean_text)
        # An answer that says "it isn't in the contract" has nothing to cite;
        # attached chunks would only suggest support that isn't there.
        citations = [] if abstained else _validate_citations(raw_ids, self.ingestor, self.owner)

        self.logger.log_final(
            provider=self.provider_name,
            model=self.model_name,
            question=question,
            iterations=iterations,
            incomplete=incomplete,
            citation_count=len(citations),
            abstained=abstained,
        )
        return AgentResult(
            answer=clean_text,
            citations=citations,
            incomplete=incomplete,
            iterations=iterations,
            tool_trace=trace,
            abstained=abstained,
        )
