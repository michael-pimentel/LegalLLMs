"""Agent loop behavior added for answer quality: empty-answer retry, abstention,
bounded searching, and log privacy."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent.logging import AgentLogger
from agent.loop import AgentLoop, EmptyAnswerError, _detect_abstention
from agent.prompts import ABSTAIN_MARKER, EMPTY_ANSWER_NUDGE, FORCE_ANSWER_NUDGE
from providers.base import BaseLLMProvider, LLMResponse, ToolCall


class ScriptedProvider(BaseLLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, *, system_prompt=None, tools=None) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        return self._responses[len(self.calls) - 1]


class FakeIngestor:
    """One real chunk (so a citation to it validates) and a no-op retrieval."""

    def query(self, question, owner, top_k=5):
        return []

    def get_chunk(self, chunk_id, owner):
        if chunk_id == "u:doc:1":
            return {"chunk_id": chunk_id, "text": "The term is one year.", "metadata": {"parent_section": "Section 2 Term"}}
        return None

    def get_by_parent_section(self, parent_section, owner):
        return []


def search_call() -> LLMResponse:
    return LLMResponse("", [ToolCall("c1", "search_again_with_different_query", {"query": "x"})], "tool_use")


def loop(responses, tmp_path, **kwargs) -> tuple[AgentLoop, ScriptedProvider]:
    provider = ScriptedProvider(responses)
    agent = AgentLoop(provider, FakeIngestor(), owner="u", logger=AgentLogger(log_path=tmp_path / "trace.jsonl"), **kwargs)
    return agent, provider


# --- empty answers ------------------------------------------------------------------------

def test_an_empty_answer_is_retried_once_and_the_retry_is_used(tmp_path) -> None:
    agent, provider = loop([LLMResponse(""), LLMResponse("The term is one year.\nCITATIONS: u:doc:1")], tmp_path)

    result = agent.ask("What is the term?")

    assert result.answer == "The term is one year."
    assert [c.chunk_id for c in result.citations] == ["u:doc:1"]
    assert len(provider.calls) == 2
    assert provider.calls[1]["messages"][-1] == {"role": "user", "content": EMPTY_ANSWER_NUDGE}
    assert provider.calls[1]["tools"] is None  # the retry must produce an answer, not more tool calls


def test_an_answer_that_is_only_a_citations_line_counts_as_empty(tmp_path) -> None:
    agent, provider = loop([LLMResponse("CITATIONS: u:doc:1"), LLMResponse("The term is one year.\nCITATIONS: u:doc:1")], tmp_path)

    result = agent.ask("What is the term?")

    assert result.answer == "The term is one year."
    assert len(provider.calls) == 2


def test_two_empty_answers_raise_instead_of_returning_a_blank_answer(tmp_path) -> None:
    agent, provider = loop([LLMResponse(""), LLMResponse("   \n")], tmp_path)

    with pytest.raises(EmptyAnswerError):
        agent.ask("What is the term?")

    assert len(provider.calls) == 2  # exactly one retry, not a loop


def test_a_forced_final_answer_that_comes_back_empty_is_also_retried(tmp_path) -> None:
    agent, provider = loop([search_call(), search_call(), LLMResponse(""), LLMResponse("Best guess.\nCITATIONS:")], tmp_path, max_iterations=2)

    result = agent.ask("What is the term?")

    assert result.answer == "Best guess." and result.incomplete is True


# --- abstention ------------------------------------------------------------------------------

def test_the_not_in_contract_marker_marks_the_answer_as_an_abstention_and_drops_citations(tmp_path) -> None:
    text = f"{ABSTAIN_MARKER}\nI looked for a non-compete clause and found none.\nCITATIONS: u:doc:1"
    agent, _ = loop([LLMResponse(text)], tmp_path)

    result = agent.ask("What is the non-compete period?")

    assert result.abstained is True
    assert result.citations == []  # even though the model (wrongly) attached a real chunk
    assert result.answer == "I looked for a non-compete clause and found none."  # marker stripped


@pytest.mark.parametrize("first_line", [
    "NOT IN CONTRACT", "**NOT IN CONTRACT**", "Not in contract:", "NOT IN THIS CONTRACT.", "not in the agreement", "> NOT IN CONTRACT",
])
def test_marker_variants_are_recognized(first_line: str) -> None:
    text, abstained = _detect_abstention(f"{first_line}\nNo such clause exists.")

    assert abstained is True
    assert text == "No such clause exists."


def test_a_bare_marker_gets_a_default_explanation() -> None:
    text, abstained = _detect_abstention(ABSTAIN_MARKER)

    assert abstained is True
    assert "isn't covered" in text


@pytest.mark.parametrize("answer", [
    "The provided excerpts do not contain any language describing a non-compete clause.",
    "I could not find a guaranteed uptime percentage in the contract.",
    "The agreement doesn't specify an annual fee.",
    "There is no clause requiring cyber insurance.",
])
def test_a_short_answer_that_says_the_information_is_missing_is_treated_as_an_abstention(answer: str) -> None:
    """Models often ignore the marker instruction; the safety net is the phrasing."""
    _, abstained = _detect_abstention(answer)

    assert abstained is True


def test_a_long_answer_that_merely_mentions_a_gap_keeps_its_citations(tmp_path) -> None:
    """The heuristic must not eat citations from a substantive answer."""
    answer = (
        "Late payments accrue interest at 1.5 percent per month, and invoices are due within 30 days of "
        "the invoice date. The agreement does not specify a grace period, but it does say interest starts "
        "accruing the day after the due date. Disputed invoices must be raised in writing within the same "
        "30 day window or they are deemed accepted by the customer under the payment terms of the agreement. "
        "Payments made by wire transfer are treated as received on the day the funds clear."
    )
    assert len(answer) > 400
    agent, _ = loop([LLMResponse(f"{answer}\nCITATIONS: u:doc:1")], tmp_path)

    result = agent.ask("What are the payment terms?")

    assert result.abstained is False
    assert [c.chunk_id for c in result.citations] == ["u:doc:1"]


@pytest.mark.parametrize("answer", [
    # a caveat in a LATER sentence does not make a substantive answer an abstention
    "Late payments accrue interest at 1.5 percent per month. The agreement does not specify a grace period.",
    # a contrastive opener is a partial answer, not an abstention
    "The agreement does not specify a grace period, but interest accrues from the day after the due date.",
    "The contract doesn't mention arbitration fees; however, disputes go to binding AAA arbitration in San Francisco.",
])
def test_partial_answers_that_mention_a_gap_are_not_abstentions(answer: str) -> None:
    _, abstained = _detect_abstention(answer)

    assert abstained is False


def test_a_normal_answer_is_not_an_abstention(tmp_path) -> None:
    agent, _ = loop([LLMResponse("The term is one year.\nCITATIONS: u:doc:1")], tmp_path)

    result = agent.ask("What is the term?")

    assert result.abstained is False
    assert len(result.citations) == 1


def test_an_abstention_after_one_search_finishes_in_two_model_calls(tmp_path) -> None:
    """The shape of a healthy "not in the contract" answer: one rephrased search, then abstain."""
    agent, provider = loop([search_call(), LLMResponse(f"{ABSTAIN_MARKER}\nNo non-compete clause.")], tmp_path)

    result = agent.ask("What is the non-compete period?")

    assert result.abstained and result.iterations == 2 and result.incomplete is False
    assert len(provider.calls) == 2


# --- bounded searching -------------------------------------------------------------------------

def test_a_model_that_keeps_searching_is_forced_to_answer_at_the_iteration_cap(tmp_path) -> None:
    agent, provider = loop([search_call()] * 3 + [LLMResponse(f"{ABSTAIN_MARKER}\nNot there.")], tmp_path)

    result = agent.ask("What is the non-compete period?")

    assert result.incomplete is True and result.abstained is True
    assert len(provider.calls) == 4  # 3 tool turns + 1 forced answer: never an open-ended loop
    assert provider.calls[-1]["tools"] is None
    assert provider.calls[-1]["messages"][-1] == {"role": "user", "content": FORCE_ANSWER_NUDGE}


def test_the_default_iteration_cap_is_small_enough_for_a_30_second_abstention() -> None:
    from agent.loop import DEFAULT_DEADLINE_SECONDS, MAX_TOOL_ITERATIONS

    assert MAX_TOOL_ITERATIONS <= 3
    assert DEFAULT_DEADLINE_SECONDS <= 30


def test_the_wall_clock_deadline_forces_an_answer_before_the_next_tool_turn(tmp_path) -> None:
    now = [0.0]

    class SlowProvider(ScriptedProvider):
        def complete(self, messages, *, system_prompt=None, tools=None):
            now[0] += 20.0  # every model call "takes" 20 seconds
            return super().complete(messages, system_prompt=system_prompt, tools=tools)

    provider = SlowProvider([search_call(), search_call(), LLMResponse("Best guess.\nCITATIONS:")])
    agent = AgentLoop(
        provider, FakeIngestor(), owner="u", max_iterations=5, deadline_seconds=30.0, clock=lambda: now[0],
        logger=AgentLogger(log_path=tmp_path / "trace.jsonl"),
    )

    result = agent.ask("What is the term?")

    # t=0 search -> t=20 search -> t=40 is past the 30s deadline, so instead of a 3rd tool turn
    # (the cap is 5) the model is forced to answer.
    assert len(provider.calls) == 3
    assert result.incomplete is True and result.iterations == 2
    assert provider.calls[-1]["tools"] is None
    decisions = [json.loads(line).get("decision") for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert "deadline" in decisions and "cap_reached" not in decisions


def test_a_spent_token_ceiling_stops_searching_and_forces_an_answer(tmp_path) -> None:
    provider = ScriptedProvider([search_call(), LLMResponse("Best guess.\nCITATIONS:")])
    agent = AgentLoop(
        provider, FakeIngestor(), owner="u",
        should_stop=lambda: len(provider.calls) >= 1,  # "budget spent" after the first model call
        logger=AgentLogger(log_path=tmp_path / "trace.jsonl"),
    )

    result = agent.ask("What is the term?")

    assert result.incomplete is True and result.iterations == 1
    assert len(provider.calls) == 2
    assert provider.calls[-1]["tools"] is None


def test_the_deadline_already_passed_means_no_tool_turns_at_all(tmp_path) -> None:
    agent, provider = loop([LLMResponse("Best guess.\nCITATIONS:")], tmp_path, deadline_seconds=0.0)

    result = agent.ask("What is the term?")

    assert result.incomplete is True
    assert len(provider.calls) == 1 and provider.calls[0]["tools"] is None


# --- log privacy ---------------------------------------------------------------------------------

def test_logs_never_contain_the_question_text(tmp_path) -> None:
    secret_question = "Can Acme Corp terminate the Project Falcon NDA early?"
    agent, _ = loop([search_call(), LLMResponse("The term is one year.\nCITATIONS: u:doc:1")], tmp_path)

    agent.ask(secret_question)

    raw = (tmp_path / "trace.jsonl").read_text()
    assert "Acme" not in raw and "Falcon" not in raw and secret_question not in raw
    records = [json.loads(line) for line in raw.splitlines()]
    assert all("question" not in r for r in records)
    assert records[0]["question_chars"] == len(secret_question)  # only its size is kept


def test_request_records_carry_owner_provider_model_tokens_cost_and_latency(tmp_path) -> None:
    logger = AgentLogger(log_path=tmp_path / "trace.jsonl")

    logger.log_request(
        owner="user-123", status="ok", data_class="user", provider="anthropic", model="claude-test",
        input_tokens=1200, output_tokens=300, est_cost_usd=0.0081, latency_ms=2400, calls=2, failover=False,
    )

    record = json.loads((tmp_path / "trace.jsonl").read_text())
    assert record["owner"] == "user-123"
    assert (record["provider"], record["model"]) == ("anthropic", "claude-test")
    assert (record["input_tokens"], record["output_tokens"]) == (1200, 300)
    assert record["est_cost_usd"] == 0.0081 and record["latency_ms"] == 2400
    assert "question" not in record and "answer" not in record
