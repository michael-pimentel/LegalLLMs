from __future__ import annotations

import logging

from ingest import embed_store as embed_store_module
from ingest.embed_store import ChromaIngestor


def test_warns_with_load_error_when_sentence_transformers_model_fails_to_load(tmp_path, monkeypatch, caplog) -> None:
    load_error = OSError("could not reach huggingface.co to download model files")

    def _raise_on_load(model_name: str):
        raise load_error

    monkeypatch.setattr(embed_store_module, "SentenceTransformer", _raise_on_load)

    with caplog.at_level(logging.WARNING, logger=embed_store_module.logger.name):
        ingestor = ChromaIngestor(persist_dir=tmp_path / "chroma_db", embedding_model="all-MiniLM-L6-v2")

    assert ingestor.embedder is None

    messages = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("all-MiniLM-L6-v2" in msg and "could not reach huggingface.co" in msg for msg in messages)
