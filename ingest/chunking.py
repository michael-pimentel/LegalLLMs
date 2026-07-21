from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Chunk:
    text: str
    source: str
    parent_section: str | None
    section_path: str | None
    metadata: dict[str, str] | None = None


class ContractChunker:
    """Chunk contracts by section and clause headings rather than fixed-size windows.

    If no heading is ever found (e.g. a plain-text document with no
    Section/Article/Clause/... markers), falls back to packing paragraphs
    into ~max_chunk_tokens-sized chunks with overlap_tokens of overlap
    between consecutive chunks, so a long headingless document doesn't come
    back as a single oversized chunk.
    """

    SECTION_PATTERN = re.compile(
        r"(?i)\b(?:section|article|part|clause|subsection|subclause|paragraph)\b[^\n]{0,80}"
    )
    HEADING_PATTERN = re.compile(r"(?im)^\s*(section|article|part|clause|subsection|subclause|paragraph)\s*(\d+(?:\.\d+)*)\s*[:.-]?\s*(.*)$")

    def __init__(self, max_chunk_tokens: int = 500, overlap_tokens: int = 50) -> None:
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens

    def chunk_text(self, text: str, source: str) -> List[Chunk]:
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        chunks: List[Chunk] = []
        current_section: str | None = None
        current_path: str | None = None
        buffer: List[str] = []
        found_heading = False

        def flush() -> None:
            if not buffer:
                return
            body = "\n".join(buffer).strip()
            if body:
                chunks.append(
                    Chunk(
                        text=body,
                        source=source,
                        parent_section=current_section,
                        section_path=current_path,
                        metadata={"source": source},
                    )
                )

        for line in lines:
            heading_match = self.HEADING_PATTERN.match(line)
            if heading_match:
                flush()
                current_section = line.strip()
                current_path = line.strip()
                buffer = [line.strip()]
                found_heading = True
                continue

            if self.SECTION_PATTERN.search(line) and len(line.split()) <= 12:
                flush()
                current_section = line.strip()
                current_path = line.strip()
                buffer = [line.strip()]
                found_heading = True
                continue

            buffer.append(line)

        flush()

        if found_heading:
            return chunks

        return self._chunk_by_paragraph(text, source)

    def _chunk_by_paragraph(self, text: str, source: str) -> List[Chunk]:
        """No tokenizer is available in this codebase, so "tokens" here are
        approximated as whitespace-split words — close enough for sizing
        chunks, not meant to match the embedding model's own tokenization."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        if not paragraphs:
            return []

        # Pre-split any single paragraph that alone exceeds the budget, so it
        # can't blow past max_chunk_tokens on its own further down.
        pieces: List[str] = []
        for paragraph in paragraphs:
            words = paragraph.split()
            if len(words) <= self.max_chunk_tokens:
                pieces.append(paragraph)
                continue
            for start in range(0, len(words), self.max_chunk_tokens):
                pieces.append(" ".join(words[start : start + self.max_chunk_tokens]))

        chunks: List[Chunk] = []
        current_words: List[str] = []
        for piece in pieces:
            piece_words = piece.split()
            if current_words and len(current_words) + len(piece_words) > self.max_chunk_tokens:
                chunks.append(self._paragraph_chunk(current_words, source))
                overlap = current_words[-self.overlap_tokens :] if self.overlap_tokens else []
                current_words = overlap + piece_words
            else:
                current_words.extend(piece_words)

        if current_words:
            chunks.append(self._paragraph_chunk(current_words, source))

        return chunks

    def _paragraph_chunk(self, words: List[str], source: str) -> Chunk:
        return Chunk(
            text=" ".join(words),
            source=source,
            parent_section=None,
            section_path=None,
            metadata={"source": source},
        )
