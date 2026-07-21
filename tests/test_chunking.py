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


def test_short_headingless_document_still_produces_a_single_chunk() -> None:
    """No section/article/part/clause/... keyword appears anywhere, so the
    chunker never finds a heading to split on. It falls back to paragraph
    packing, but this document is well under max_chunk_tokens, so it should
    still come back as one chunk rather than being needlessly split."""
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


def test_long_headingless_document_falls_back_to_overlapping_paragraph_chunks() -> None:
    """A long headingless document must not come back as one giant chunk:
    it should be packed into multiple ~max_chunk_tokens-sized chunks, each
    overlapping the next by overlap_tokens words."""
    paragraphs = [
        f"This is filler sentence number {i} used only to pad out a long headingless "
        "contract body so the fallback chunker has enough words to split across more "
        "than one chunk when nothing in this text names a numbered heading at all."
        for i in range(1, 31)
    ]
    text = "\n\n".join(paragraphs)

    chunker = ContractChunker()
    chunks = chunker.chunk_text(text, source="plain.txt")

    assert len(chunks) > 1
    assert all(c.parent_section is None for c in chunks)

    for chunk in chunks:
        word_count = len(chunk.text.split())
        assert word_count <= chunker.max_chunk_tokens + chunker.overlap_tokens

    # Each chunk's tail is exactly the configured overlap carried into the next chunk.
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_tail = prev_chunk.text.split()[-chunker.overlap_tokens :]
        next_head = next_chunk.text.split()[: chunker.overlap_tokens]
        assert prev_tail == next_head
