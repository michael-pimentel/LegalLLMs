from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from pathlib import Path
from typing import List

import chromadb

from .chunking import ContractChunker
from .parse_documents import iter_documents, read_text_from_path

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover - fallback for offline environments
    SentenceTransformer = None  # type: ignore

logger = logging.getLogger(__name__)


class ChromaIngestor:
    def __init__(self, persist_dir: str | Path | None = None, embedding_model: str = "all-MiniLM-L6-v2") -> None:
        self.persist_dir = Path(persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name="legal_contracts")
        self.chunker = ContractChunker()
        self.embedding_model = embedding_model
        self.embedder = None
        if SentenceTransformer is None:
            logger.warning(
                "sentence-transformers is not installed; falling back to a hash-based "
                "bag-of-words embedding. Retrieval quality will be significantly worse "
                "than the intended '%s' embeddings.",
                embedding_model,
            )
        else:
            try:
                self.embedder = SentenceTransformer(embedding_model)
            except Exception as exc:
                logger.warning(
                    "Failed to load sentence-transformers model '%s' (%s); falling back "
                    "to a hash-based bag-of-words embedding. Retrieval quality will be "
                    "significantly worse.",
                    embedding_model,
                    exc,
                )
                self.embedder = None

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self.embedder is not None:
            try:
                return self.embedder.encode(texts, convert_to_numpy=True).tolist()  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning(
                    "sentence-transformers encode() failed with model '%s' (%s); falling "
                    "back to a hash-based bag-of-words embedding for this batch.",
                    self.embedding_model,
                    exc,
                )
        return [self._hash_embedding(text) for text in texts]

    def _hash_embedding(self, text: str) -> List[float]:
        tokens = re.findall(r"[A-Za-z0-9]{2,}", text.lower())
        dim = 256
        vector = [0.0] * dim
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % dim
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return [0.0] * dim
        return [value / norm for value in vector]

    def ingest_folder(self, folder: str | Path) -> int:
        docs = iter_documents(Path(folder))
        if not docs:
            raise FileNotFoundError(f"No supported documents found in {folder}")

        count = 0
        for path in docs:
            text = read_text_from_path(path)
            chunks = self.chunker.chunk_text(text, source=str(path.name))
            for chunk in chunks:
                embeddings = self._embed_texts([chunk.text])
                self.collection.add(
                    ids=[f"{path.stem}:{count}"],
                    documents=[chunk.text],
                    embeddings=embeddings,
                    metadatas=[{
                        "source": chunk.source,
                        "parent_section": chunk.parent_section or "",
                        "section_path": chunk.section_path or "",
                    }],
                )
                count += 1
        return count

    def query(self, question: str, top_k: int = 5) -> List[dict]:
        embeddings = self._embed_texts([question])
        results = self.collection.query(query_embeddings=embeddings, n_results=top_k)
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        out = []
        for chunk_id, document, metadata, distance in zip(ids, docs, metas, distances):
            out.append({
                "chunk_id": chunk_id,
                "text": document,
                "metadata": metadata,
                "distance": distance,
            })
        return out

    def get_chunk(self, chunk_id: str) -> dict | None:
        result = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
        ids = result.get("ids", [])
        if not ids:
            return None
        return {
            "chunk_id": ids[0],
            "text": result["documents"][0],
            "metadata": result["metadatas"][0],
        }

    def get_by_parent_section(self, parent_section: str) -> List[dict]:
        if not parent_section:
            return []
        result = self.collection.get(where={"parent_section": parent_section}, include=["documents", "metadatas"])
        out = []
        for chunk_id, document, metadata in zip(result.get("ids", []), result.get("documents", []), result.get("metadatas", [])):
            out.append({"chunk_id": chunk_id, "text": document, "metadata": metadata})
        return out
