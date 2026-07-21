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
    """Chunk contracts by section and clause headings rather than fixed-size windows."""

    SECTION_PATTERN = re.compile(
        r"(?i)\b(?:section|article|part|clause|subsection|subclause|paragraph)\b[^\n]{0,80}"
    )
    HEADING_PATTERN = re.compile(r"(?im)^\s*(section|article|part|clause|subsection|subclause|paragraph)\s*(\d+(?:\.\d+)*)\s*[:.-]?\s*(.*)$")

    def chunk_text(self, text: str, source: str) -> List[Chunk]:
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        chunks: List[Chunk] = []
        current_section: str | None = None
        current_path: str | None = None
        buffer: List[str] = []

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
                continue

            if self.SECTION_PATTERN.search(line) and len(line.split()) <= 12:
                flush()
                current_section = line.strip()
                current_path = line.strip()
                buffer = [line.strip()]
                continue

            buffer.append(line)

        flush()
        return chunks
