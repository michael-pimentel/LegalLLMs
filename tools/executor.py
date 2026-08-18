from __future__ import annotations

import json
from typing import Any

from ingest.embed_store import ChromaIngestor


class ToolExecutionError(Exception):
    pass


class ToolExecutor:
    """Dispatches agent tool calls against a ChromaIngestor-backed collection,
    scoped to a single owner so tool calls can never read another user's data."""

    def __init__(self, ingestor: ChromaIngestor, owner: str) -> None:
        self.ingestor = ingestor
        self.owner = owner

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "fetch_parent_section":
            return self._fetch_parent_section(arguments)
        if name == "search_again_with_different_query":
            return self._search_again(arguments)
        raise ToolExecutionError(f"Unknown tool: {name}")

    def _fetch_parent_section(self, arguments: dict[str, Any]) -> str:
        chunk_id = arguments.get("chunk_id")
        if not chunk_id:
            return json.dumps({"error": "chunk_id is required"})

        chunk = self.ingestor.get_chunk(chunk_id, owner=self.owner)
        if chunk is None:
            return json.dumps({"error": f"No chunk found with chunk_id={chunk_id!r}"})

        parent_section = chunk["metadata"].get("parent_section", "")
        siblings = self.ingestor.get_by_parent_section(parent_section, owner=self.owner) if parent_section else [chunk]
        if not siblings:
            siblings = [chunk]

        def _sort_key(c: dict) -> tuple[str, int, str]:
            cid = c.get("chunk_id", "")
            if ":" in cid:
                prefix, suffix = cid.rsplit(":", 1)
                if suffix.isdigit():
                    return (prefix, int(suffix), cid)
            return ("", 0, cid)

        siblings.sort(key=_sort_key)
        full_text = "\n\n".join(s["text"] for s in siblings)
        return json.dumps({
            "parent_section": parent_section,
            "source_chunk_ids": [s["chunk_id"] for s in siblings],
            "text": full_text,
        })

    def _search_again(self, arguments: dict[str, Any]) -> str:
        query = arguments.get("query")
        if not query:
            return json.dumps({"error": "query is required"})
        top_k = arguments.get("top_k") or 5
        results = self.ingestor.query(query, owner=self.owner, top_k=int(top_k))
        return json.dumps({
            "results": [
                {
                    "chunk_id": r["chunk_id"],
                    "text": r["text"],
                    "parent_section": r["metadata"].get("parent_section", ""),
                    "source": r["metadata"].get("source", ""),
                    "distance": r["distance"],
                }
                for r in results
            ]
        })
