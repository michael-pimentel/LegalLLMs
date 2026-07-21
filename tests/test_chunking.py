from __future__ import annotations

from pathlib import Path

import pytest

from ingest.chunking import ContractChunker
from ingest.parse_documents import read_pdf

SAMPLE_CONTRACT = Path(__file__).resolve().parent.parent / "data" / "sample_contract.pdf"


@pytest.fixture(scope="module")
def sample_contract_text() -> str:
    return read_pdf(SAMPLE_CONTRACT)


def test_splits_sample_contract_on_its_section_and_article_headings(sample_contract_text: str) -> None:
    chunks = ContractChunker().chunk_text(sample_contract_text, source="sample_contract.pdf")

    assert len(chunks) == 3

    preamble, section, article = chunks
    assert preamble.parent_section is None
    assert "Insurance Services Agreement" in preamble.text
    assert preamble.metadata == {"source": "sample_contract.pdf"}

    assert section.parent_section == "Section 4.2 Claim Handling"
    assert "insurer shall investigate all covered claims" in section.text

    assert article.parent_section == "Article III Termination"
    assert "Either party may terminate this agreement" in article.text


def test_document_with_no_recognizable_headings_falls_back_to_one_chunk_without_erroring() -> None:
    """No section/article/part/clause/... keyword appears anywhere, so the
    chunker never finds a heading to split on. It should not raise and must
    not lose any text — today that means the whole document comes back as a
    single chunk with no parent_section, rather than being dropped."""
    text = (
        "This agreement is between two companies with ordinary obligations.\n\n"
        "It never uses any numbered or lettered heading markers anywhere.\n\n"
        "Neither company labeled any block of this text with formal markers."
    )

    chunks = ContractChunker().chunk_text(text, source="plain.txt")

    assert len(chunks) == 1
    assert chunks[0].parent_section is None
    assert chunks[0].section_path is None
    assert "ordinary obligations" in chunks[0].text
    assert "formal markers" in chunks[0].text
