from __future__ import annotations

import pytest

from agent.loop import Citation, _extract_citations, _validate_citations


class FakeIngestor:
    """Stands in for ChromaIngestor: only get_chunk is needed to validate citations."""

    def __init__(self, chunks: dict[str, dict]) -> None:
        self._chunks = chunks

    def get_chunk(self, chunk_id: str, owner: str) -> dict | None:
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

    citations = _validate_citations(["sample_contract:1", "sample_contract:2"], ingestor, "test-user")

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

    citations = _validate_citations(["sample_contract:1", "sample_contract:99"], ingestor, "test-user")

    assert citations == [Citation(chunk_id="sample_contract:1", parent_section="Section 4.2 Claim Handling")]


def test_validate_citations_dedupes_repeated_ids() -> None:
    ingestor = FakeIngestor({"sample_contract:1": _stored_chunk("Section 4.2 Claim Handling")})

    citations = _validate_citations(["sample_contract:1", "sample_contract:1"], ingestor, "test-user")

    assert len(citations) == 1


# --- adversarial stress cases ------------------------------------------------

def test_validate_citations_survives_a_larger_mixed_valid_invalid_batch() -> None:
    ingestor = FakeIngestor({
        "real:1": _stored_chunk("Section A"),
        "real:2": _stored_chunk("Section B"),
    })

    citations = _validate_citations(["real:1", "fake:99", "real:2", "fake:100"], ingestor, "test-user")

    assert [c.chunk_id for c in citations] == ["real:1", "real:2"]


def test_extract_citations_with_nothing_after_the_colon_returns_no_ids() -> None:
    for text in (
        "Answer text.\nCITATIONS:",
        "Answer text.\nCITATIONS:    ",
        "Answer text.\nCITATIONS: , , ,",
    ):
        clean_text, ids = _extract_citations(text)
        assert clean_text == "Answer text."
        assert ids == []


def test_extract_citations_ignores_a_malformed_keyword_and_leaves_text_untouched() -> None:
    """If the model doesn't hit the exact 'CITATIONS:' format (wrong keyword,
    wrong punctuation), nothing should crash and nothing should be stripped —
    the text is passed through as-is, just with zero citations recognized."""
    for text in (
        "Answer text.\nCitation: real:1",
        "Answer text.\nCITATIONS - real:1, real:2",
    ):
        clean_text, ids = _extract_citations(text)
        assert clean_text == text
        assert ids == []


def test_extract_citations_treats_space_separated_ids_as_one_malformed_id() -> None:
    """No comma between IDs means they're parsed as a single garbled token,
    which then just fails validation cleanly rather than crashing."""
    clean_text, ids = _extract_citations("Answer text.\nCITATIONS: real:1 real:2")
    assert clean_text == "Answer text."
    assert ids == ["real:1 real:2"]

    ingestor = FakeIngestor({"real:1": _stored_chunk("Section A"), "real:2": _stored_chunk("Section B")})
    assert _validate_citations(ids, ingestor, "test-user") == []


def test_extract_citations_is_case_insensitive_on_the_keyword() -> None:
    clean_text, ids = _extract_citations("Answer text.\ncitations: real:1")
    assert clean_text == "Answer text."
    assert ids == ["real:1"]


def test_extract_citations_strips_every_citations_line_and_merges_their_ids() -> None:
    """Previously only the first CITATIONS line was handled and a second one leaked
    into the visible answer (and its ids were lost). Both are now consumed."""
    text = "Answer text.\nCITATIONS: real:1\nSome trailing note.\nCITATIONS: real:2"

    clean_text, ids = _extract_citations(text)

    assert ids == ["real:1", "real:2"]
    assert clean_text == "Answer text.\nSome trailing note."
    assert "CITATIONS" not in clean_text


# --- format variants models actually produce -------------------------------------------

@pytest.mark.parametrize("line,expected_ids", [
    ("CITATIONS: a:1, b:2", ["a:1", "b:2"]),
    ("*CITATIONS:*", []),                        # the variant seen from a real model: bold, no ids
    ("*CITATIONS:* a:1, b:2", ["a:1", "b:2"]),
    ("**CITATIONS:** a:1, b:2", ["a:1", "b:2"]),
    ("**CITATIONS**: a:1", ["a:1"]),
    ("__CITATIONS:__ a:1", ["a:1"]),
    ("_CITATIONS:_ a:1", ["a:1"]),
    ("`CITATIONS:` a:1", ["a:1"]),
    ("- CITATIONS: a:1", ["a:1"]),
    ("> CITATIONS: a:1", ["a:1"]),
    ("Citations: a:1", ["a:1"]),
    ("citations: a:1", ["a:1"]),
    ("  CITATIONS:   a:1  ,  b:2  ", ["a:1", "b:2"]),
    ("CITATIONS: [a:1, b:2]", ["a:1", "b:2"]),   # bracketed
    ("CITATIONS: `a:1`, `b:2`", ["a:1", "b:2"]),  # backticked ids
    ("CITATIONS: **a:1**, b:2", ["a:1", "b:2"]),
    ("CITATIONS: a:1; b:2", ["a:1", "b:2"]),     # semicolons
    ("**CITATIONS: a:1, b:2**", ["a:1", "b:2"]),  # whole line bold
])
def test_extract_citations_accepts_markdown_decorated_variants(line: str, expected_ids: list[str]) -> None:
    clean_text, ids = _extract_citations(f"The term is one year.\n{line}")

    assert ids == expected_ids
    assert clean_text == "The term is one year."  # the line never leaks into the visible answer


def test_extract_citations_reads_a_bullet_list_under_an_empty_header() -> None:
    text = "The term is one year.\nCITATIONS:\n- a:1\n- b:2\n* c:3"

    clean_text, ids = _extract_citations(text)

    assert ids == ["a:1", "b:2", "c:3"]
    assert clean_text == "The term is one year."


def test_extract_citations_keeps_ids_that_contain_spaces_and_underscores() -> None:
    """Chunk ids embed the filename, so `My_Contract v2` is a legitimate id."""
    _, ids = _extract_citations("Answer.\nCITATIONS: 3f2a:My_Contract v2:4, 3f2a:other:1")

    assert ids == ["3f2a:My_Contract v2:4", "3f2a:other:1"]


def test_extract_citations_does_not_treat_the_word_in_prose_as_a_citation_line() -> None:
    text = "See the citations: section of the contract for details."

    clean_text, ids = _extract_citations(text)

    assert ids == []
    assert clean_text == text
