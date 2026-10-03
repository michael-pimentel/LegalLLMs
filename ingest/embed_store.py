from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings

from .chunking import ContractChunker
from .parse_documents import iter_documents, read_text_from_path

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover - reported as EmbedderUnavailable, never worked around
    SentenceTransformer = None  # type: ignore

logger = logging.getLogger(__name__)


class EmbedderUnavailable(RuntimeError):
    """The local embedding model isn't loaded, or failed to embed.

    There is deliberately NO fallback: document text must never leave the server (no
    cloud embedding API), and a silent lower-quality embedding would quietly break
    retrieval. Callers turn this into 503 `embedder_unavailable`; /api/health reports it."""

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with",
    "by", "is", "are", "this", "that", "shall", "any", "be", "as", "at",
    "from", "it", "its", "will", "must", "not", "if", "such", "may", "into",
})


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS}


def _keyword_overlap_score(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    doc_tokens = _tokenize(text)
    if not doc_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


class ChromaIngestor:
    def __init__(self, persist_dir: str | Path | None = None, embedding_model: str = "all-MiniLM-L6-v2") -> None:
        self.persist_dir = Path(persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        # Chroma's anonymized usage telemetry is off in code, not only via the
        # ANONYMIZED_TELEMETRY env var (which defaults to on).
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(name="legal_contracts")
        self.chunker = ContractChunker()
        self.embedding_model = embedding_model
        self.embedder = None
        if SentenceTransformer is None:
            logger.error(
                "EMBEDDER UNAVAILABLE: sentence-transformers is not installed; uploads and "
                "questions will fail with 503 embedder_unavailable."
            )
        else:
            try:
                self.embedder = SentenceTransformer(embedding_model)
            except Exception as exc:
                logger.error(
                    "EMBEDDER UNAVAILABLE: could not load the local model '%s' (%s); uploads "
                    "and questions will fail with 503 embedder_unavailable.",
                    embedding_model,
                    exc,
                )
                self.embedder = None

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Local model only. Raises EmbedderUnavailable instead of falling back."""
        if self.embedder is None:
            raise EmbedderUnavailable(f"the local embedding model '{self.embedding_model}' is not loaded")
        try:
            return self.embedder.encode(texts, convert_to_numpy=True).tolist()  # type: ignore[union-attr]
        except Exception as exc:
            logger.error("EMBEDDER FAILED: local encode() raised %s; no fallback, refusing to embed", type(exc).__name__)
            raise EmbedderUnavailable(f"the local embedding model failed: {type(exc).__name__}") from exc

    def embedder_healthy(self) -> bool:
        """For /api/health: the model is loaded AND embeds right now (a ~ms probe)."""
        try:
            self._embed_texts(["health check"])
            return True
        except EmbedderUnavailable:
            return False

    def _file_hash(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def ingest_file(self, file_path: str | Path, owner: str, force: bool = False, *, bundled: bool = False) -> int:
        """`bundled=True` marks the chunks as the app's own bundled sample
        contract (never set from user input). Routing uses it to decide whether
        a question may be sent to free-tier providers: only when EVERY chunk the
        owner has is bundled sample text."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        # Check if collection already contains this document (for this owner) with matching chunk counts
        existing = self.collection.get(
            where={"$and": [{"source": path.name}, {"owner": owner}]}, include=["metadatas"]
        )
        if existing and existing.get("ids") and not force:
            logger.info("Skipping unchanged file (already indexed): %s", path.name)
            return len(existing["ids"])

        text = read_text_from_path(path)
        chunks = self.chunker.chunk_text(text, source=str(path.name))
        if not chunks:
            return 0

        chunk_texts = [c.text for c in chunks]
        embeddings = self._embed_texts(chunk_texts)
        # Prefix with owner so ids stay unique across users uploading identically-named
        # files, and so a chunk id alone never resolves outside its owner's data.
        ids = [f"{owner}:{path.stem}:{idx}" for idx in range(len(chunks))]
        metadatas = [
            {
                "source": c.source,
                "parent_section": c.parent_section or "",
                "section_path": c.section_path or "",
                "owner": owner,
                "bundled": bool(bundled),
            }
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def ingest_folder(self, folder: str | Path, owner: str, force: bool = False) -> int:
        docs = iter_documents(Path(folder))
        if not docs:
            raise FileNotFoundError(f"No supported documents found in {folder}")

        total_chunks = 0
        for path in docs:
            total_chunks += self.ingest_file(path, owner=owner, force=force)
        return total_chunks

    def list_indexed_documents(self, owner: str) -> List[dict]:
        """Return distinct source documents this owner has indexed, and their chunk counts."""
        result = self.collection.get(where={"owner": owner}, include=["metadatas"])
        metas = result.get("metadatas", [])
        counts: dict[str, int] = {}
        for m in metas:
            src = m.get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return [{"source": src, "chunk_count": count} for src, count in counts.items()]


    def owner_summary(self, owner: str) -> tuple[int, int]:
        """(total chunks, chunks that are the bundled sample) for this owner.
        Chunks written before the `bundled` flag existed count as NOT bundled,
        so the default is always the stricter routing class."""
        result = self.collection.get(where={"owner": owner}, include=["metadatas"])
        metas = result.get("metadatas") or []
        return len(metas), sum(1 for m in metas if m.get("bundled") is True)

    def query(self, question: str, owner: str, top_k: int = 5, rrf_k: int = 10) -> List[dict]:
        """Hybrid retrieval: cast a wide vector-similarity net, then re-rank the
        candidates with Reciprocal Rank Fusion (RRF) over two signals — semantic
        distance and plain keyword overlap.

        Pure embedding similarity reliably loses exact-phrase / proper-noun
        queries (e.g. a specific clause title) once a chunk mixes many topics
        together (e.g. a table of contents listing 20+ unrelated titles) — the
        chunk's averaged embedding gets smeared across every topic in it, so no
        single title inside it scores well. Keyword overlap catches exactly the
        cases embedding similarity alone misses. RRF combines the two by rank
        position rather than raw score, which matters because the two signals
        live on incomparable scales — a naive weighted average of the raw
        scores lets one signal's scale dominate and effectively ignore the
        other; ranking sidesteps that entirely.
        """
        candidate_pool = max(top_k * 4, 20)
        embeddings = self._embed_texts([question])
        results = self.collection.query(
            query_embeddings=embeddings, n_results=candidate_pool, where={"owner": owner}
        )
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not ids:
            return []

        query_tokens = _tokenize(question)
        keyword_scores = [_keyword_overlap_score(query_tokens, doc) for doc in docs]

        n = len(ids)
        semantic_order = sorted(range(n), key=lambda i: distances[i])
        semantic_rank = {idx: rank for rank, idx in enumerate(semantic_order)}

        # Rank only candidates with actual keyword overlap; a zero-overlap
        # chunk gets no meaningful signal here and must not be allowed to
        # inherit a "tied for 3rd" rank purely from stable-sort ordering
        # (which mirrors the semantic-distance order docs already arrived
        # in) — that silently re-introduces the exact bias RRF exists to
        # cancel out. Zero overlap = worst possible standing on this axis.
        keyword_matches = sorted((i for i in range(n) if keyword_scores[i] > 0), key=lambda i: keyword_scores[i], reverse=True)
        keyword_rank = {idx: rank for rank, idx in enumerate(keyword_matches)}
        for i in range(n):
            keyword_rank.setdefault(i, n)

        rrf_scores = [
            1.0 / (rrf_k + semantic_rank[i]) + 1.0 / (rrf_k + keyword_rank[i])
            for i in range(n)
        ]

        ranked_indices = sorted(range(n), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        return [
            {"chunk_id": ids[i], "text": docs[i], "metadata": metas[i], "distance": distances[i]}
            for i in ranked_indices
        ]

    def get_chunk(self, chunk_id: str, owner: str) -> dict | None:
        result = self.collection.get(ids=[chunk_id], where={"owner": owner}, include=["documents", "metadatas"])
        ids = result.get("ids", [])
        if not ids:
            return None
        return {
            "chunk_id": ids[0],
            "text": result["documents"][0],
            "metadata": result["metadatas"][0],
        }

    def get_by_parent_section(self, parent_section: str, owner: str) -> List[dict]:
        if not parent_section:
            return []
        result = self.collection.get(
            where={"$and": [{"parent_section": parent_section}, {"owner": owner}]},
            include=["documents", "metadatas"],
        )
        out = []
        for chunk_id, document, metadata in zip(result.get("ids", []), result.get("documents", []), result.get("metadatas", [])):
            out.append({"chunk_id": chunk_id, "text": document, "metadata": metadata})
        return out

    def get_document_full_text(self, source_filename: str, owner: str) -> dict | None:
        """Retrieve all ordered chunks and full reconstructed text for a given source document."""
        result = self.collection.get(
            where={"$and": [{"source": source_filename}, {"owner": owner}]},
            include=["documents", "metadatas"],
        )
        ids = result.get("ids", [])
        if not ids:
            return None

        chunks = []
        for chunk_id, doc, meta in zip(ids, result.get("documents", []), result.get("metadatas", [])):
            chunks.append({
                "chunk_id": chunk_id,
                "text": doc,
                "parent_section": meta.get("parent_section", ""),
            })

        def _sort_key(c: dict) -> int:
            cid = c["chunk_id"]
            if ":" in cid:
                suffix = cid.rsplit(":", 1)[1]
                if suffix.isdigit():
                    return int(suffix)
            return 0

        chunks.sort(key=_sort_key)
        full_text = "\n\n".join(c["text"] for c in chunks)

        return {
            "source": source_filename,
            "total_chunks": len(chunks),
            "chunks": chunks,
            "full_text": full_text,
        }
