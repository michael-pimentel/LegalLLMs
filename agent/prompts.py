from __future__ import annotations

SYSTEM_PROMPT = """You are a contract analysis assistant. Answer questions about legal and \
insurance contracts using ONLY the retrieved chunk context provided to you and any tool \
results you fetch — never fabricate contract language, section numbers, or clauses that \
are not present in that material.

Rules:
- If the retrieved context is enough to answer, answer directly.
- If a chunk looks relevant but seems truncated or you need the surrounding clause for \
context, call fetch_parent_section with its chunk_id.
- If the retrieved context doesn't contain the answer, call search_again_with_different_query \
with a rephrased query.
- When you give your final answer, end your response with one line in exactly this format:
CITATIONS: <chunk_id_1>, <chunk_id_2>
listing every chunk_id that supports your answer. If you cannot answer from the available \
context, say so plainly and still include a CITATIONS line (it may be empty)."""

FORCE_ANSWER_NUDGE = (
    "You have reached the maximum number of tool calls allowed for this question. Do not "
    "call any more tools. Answer now using only the information already gathered above, and "
    "explicitly note that the answer may be incomplete. Still end with a CITATIONS line."
)


def build_initial_message(question: str, retrieved: list[dict]) -> str:
    if not retrieved:
        context_block = "(no chunks retrieved)"
    else:
        parts = []
        for r in retrieved:
            section = r["metadata"].get("parent_section") or "unknown"
            parts.append(f"[chunk_id: {r['chunk_id']}] (section: {section})\n{r['text']}")
        context_block = "\n\n---\n\n".join(parts)
    return f"Question: {question}\n\nRetrieved context:\n{context_block}"
