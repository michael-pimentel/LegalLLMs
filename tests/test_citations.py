from __future__ import annotations

from agent.loop import Citation, _extract_citations, _validate_citations


class FakeIngestor:
    """Stands in for ChromaIngestor: only get_chunk is needed to validate citations."""

    def __init__(self, chunks: dict[str, dict]) -> None:
        self._chunks = chunks

    def get_chunk(self, chunk_id: str) -> dict | None:
        return self._chunks.get(chunk_id)


def _stored_chunk(parent_section: str) -> dict:
    return {"metadata": {"parent_section": parent_section}}


def test_extract_citations_strips_the_line_and_parses_ids() -> None:
    text = (
        "The insurer must respond within ten days.\n"
        "CITATIONS: sample_contract:1, sample_contract:2"
    )

    clean_text, ids = _extract_citations(text)

    assert clean_text == "The insurer must respond within ten days."
    assert ids == ["sample_contract:1", "sample_contract:2"]


def test_extract_citations_with_no_line_returns_text_unchanged_and_no_ids() -> None:
    text = "No citations line was produced here."

    clean_text, ids = _extract_citations(text)

    assert clean_text == text
    assert ids == []


def test_validate_citations_passes_a_valid_line_through_unchanged() -> None:
    ingestor = FakeIngestor({
        "sample_contract:1": _stored_chunk("Section 4.2 Claim Handling"),
        "sample_contract:2": _stored_chunk("Article III Termination"),
    })

    citations = _validate_citations(["sample_contract:1", "sample_contract:2"], ingestor)

    assert citations == [
        Citation(chunk_id="sample_contract:1", parent_section="Section 4.2 Claim Handling"),
        Citation(chunk_id="sample_contract:2", parent_section="Article III Termination"),
    ]


def test_validate_citations_drops_only_the_hallucinated_id() -> None:
    """A mix of a real and a made-up chunk_id must keep the real one, not
    discard the whole citation block because one entry didn't check out."""
    ingestor = FakeIngestor({
        "sample_contract:1": _stored_chunk("Section 4.2 Claim Handling"),
    })

    citations = _validate_citations(["sample_contract:1", "sample_contract:99"], ingestor)

    assert citations == [Citation(chunk_id="sample_contract:1", parent_section="Section 4.2 Claim Handling")]


def test_validate_citations_dedupes_repeated_ids() -> None:
    ingestor = FakeIngestor({"sample_contract:1": _stored_chunk("Section 4.2 Claim Handling")})

    citations = _validate_citations(["sample_contract:1", "sample_contract:1"], ingestor)

    assert len(citations) == 1
