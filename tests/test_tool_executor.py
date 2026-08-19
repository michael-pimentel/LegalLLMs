from __future__ import annotations

import json

import pytest

from tools.executor import ToolExecutionError, ToolExecutor


class FakeIngestor:
    """Stands in for ChromaIngestor with an in-memory chunk store."""

    def __init__(self, chunks: dict[str, dict] | None = None, results: list[dict] | None = None) -> None:
        self._chunks = chunks or {}
        self._results = results or []
        self.query_calls: list[tuple[str, int]] = []

    def get_chunk(self, chunk_id: str, owner: str) -> dict | None:
        return self._chunks.get(chunk_id)

    def get_by_parent_section(self, parent_section: str, owner: str) -> list[dict]:
        return [c for c in self._chunks.values() if c["metadata"].get("parent_section") == parent_section]

    def query(self, question: str, owner: str, top_k: int = 5) -> list[dict]:
        self.query_calls.append((question, top_k))
        return self._results


def _chunk(chunk_id: str, text: str, parent_section: str) -> dict:
    return {"chunk_id": chunk_id, "text": text, "metadata": {"parent_section": parent_section}}


# --- fetch_parent_section ---------------------------------------------------

def test_fetch_parent_section_joins_siblings_sorted_by_chunk_id() -> None:
    ingestor = FakeIngestor(chunks={
        "doc:2": _chunk("doc:2", "Second half of the clause.", "Section 4.2"),
        "doc:1": _chunk("doc:1", "First half of the clause.", "Section 4.2"),
    })
    executor = ToolExecutor(ingestor, owner="test-user")

    result = json.loads(executor.dispatch("fetch_parent_section", {"chunk_id": "doc:1"}))

    assert result["parent_section"] == "Section 4.2"
    assert result["source_chunk_ids"] == ["doc:1", "doc:2"]
    assert result["text"] == "First half of the clause.\n\nSecond half of the clause."


def test_fetch_parent_section_sorts_numerically_not_lexicographically() -> None:
    ingestor = FakeIngestor(chunks={
        "doc:10": _chunk("doc:10", "Tenth clause.", "Section 1"),
        "doc:2": _chunk("doc:2", "Second clause.", "Section 1"),
    })
    executor = ToolExecutor(ingestor, owner="test-user")

    result = json.loads(executor.dispatch("fetch_parent_section", {"chunk_id": "doc:2"}))

    assert result["source_chunk_ids"] == ["doc:2", "doc:10"]
    assert result["text"] == "Second clause.\n\nTenth clause."


def test_fetch_parent_section_falls_back_to_the_chunk_itself_when_no_parent_section() -> None:
    ingestor = FakeIngestor(chunks={"doc:1": _chunk("doc:1", "Standalone clause.", "")})
    executor = ToolExecutor(ingestor, owner="test-user")

    result = json.loads(executor.dispatch("fetch_parent_section", {"chunk_id": "doc:1"}))

    assert result["source_chunk_ids"] == ["doc:1"]
    assert result["text"] == "Standalone clause."


def test_fetch_parent_section_unknown_chunk_id_returns_error_not_exception() -> None:
    executor = ToolExecutor(FakeIngestor(), owner="test-user")

    result = json.loads(executor.dispatch("fetch_parent_section", {"chunk_id": "missing"}))

    assert "error" in result


def test_fetch_parent_section_missing_argument_returns_error() -> None:
    executor = ToolExecutor(FakeIngestor(), owner="test-user")

    result = json.loads(executor.dispatch("fetch_parent_section", {}))

    assert "error" in result


# --- search_again_with_different_query --------------------------------------

def test_search_again_returns_results_and_defaults_top_k_to_five() -> None:
    ingestor = FakeIngestor(results=[
        {
            "chunk_id": "doc:1",
            "text": "Either party may terminate for cause.",
            "metadata": {"parent_section": "Article III Termination", "source": "doc.pdf"},
            "distance": 0.12,
        },
    ])
    executor = ToolExecutor(ingestor, owner="test-user")

    result = json.loads(executor.dispatch("search_again_with_different_query", {"query": "termination clause"}))

    assert ingestor.query_calls == [("termination clause", 5)]
    assert result["results"][0]["chunk_id"] == "doc:1"
    assert result["results"][0]["parent_section"] == "Article III Termination"


def test_search_again_passes_through_an_explicit_top_k() -> None:
    ingestor = FakeIngestor(results=[])
    executor = ToolExecutor(ingestor, owner="test-user")

    executor.dispatch("search_again_with_different_query", {"query": "renewal notice", "top_k": 3})

    assert ingestor.query_calls == [("renewal notice", 3)]


def test_search_again_missing_query_returns_error() -> None:
    executor = ToolExecutor(FakeIngestor(), owner="test-user")

    result = json.loads(executor.dispatch("search_again_with_different_query", {}))

    assert "error" in result


# --- dispatch routing ---------------------------------------------------

def test_dispatch_unknown_tool_name_raises() -> None:
    executor = ToolExecutor(FakeIngestor(), owner="test-user")

    with pytest.raises(ToolExecutionError):
        executor.dispatch("not_a_real_tool", {})
