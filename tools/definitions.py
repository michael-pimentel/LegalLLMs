from __future__ import annotations

from providers.base import ToolSpec

FETCH_PARENT_SECTION = ToolSpec(
    name="fetch_parent_section",
    description=(
        "Fetch the full text of the parent section that a previously retrieved "
        "chunk belongs to. Use this when a retrieved chunk looks relevant but "
        "seems truncated or you need the surrounding clause context to answer "
        "accurately."
    ),
    parameters={
        "type": "object",
        "properties": {
            "chunk_id": {
                "type": "string",
                "description": "The chunk_id of a chunk previously returned by search, whose parent section you want in full.",
            }
        },
        "required": ["chunk_id"],
    },
)

SEARCH_AGAIN_WITH_DIFFERENT_QUERY = ToolSpec(
    name="search_again_with_different_query",
    description=(
        "Run a new similarity search over the contract collection with a "
        "different, more targeted query string. Use this when the original "
        "retrieved chunks don't contain enough information to answer the "
        "question."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A new search query, phrased differently from the original question, to find better-matching chunks.",
            },
            "top_k": {
                "type": "integer",
                "description": "Number of results to return (default 5).",
            },
        },
        "required": ["query"],
    },
)

TOOL_SPECS: list[ToolSpec] = [FETCH_PARENT_SECTION, SEARCH_AGAIN_WITH_DIFFERENT_QUERY]
