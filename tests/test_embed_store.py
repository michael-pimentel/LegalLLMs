from __future__ import annotations

import logging

import pytest

from ingest import embed_store as embed_store_module
from ingest.embed_store import ChromaIngestor, EmbedderUnavailable
from tests._stubs import hash_embedding


def test_a_model_that_fails_to_load_is_logged_loudly_and_never_worked_around(tmp_path, monkeypatch, caplog) -> None:
    def _raise_on_load(model_name: str):
        raise OSError("could not reach huggingface.co to download model files")

    monkeypatch.setattr(embed_store_module, "SentenceTransformer", _raise_on_load)

    with caplog.at_level(logging.WARNING, logger=embed_store_module.logger.name):
        ingestor = ChromaIngestor(persist_dir=tmp_path / "chroma_db", embedding_model="all-MiniLM-L6-v2")

    assert ingestor.embedder is None
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("EMBEDDER UNAVAILABLE" in m and "all-MiniLM-L6-v2" in m and "huggingface.co" in m for m in errors)
    with pytest.raises(EmbedderUnavailable):
        ingestor._embed_texts(["some contract text"])
    assert ingestor.embedder_healthy() is False


# --- embeddings never leave the server ----------------------------------------

class _FailingEmbedder:
    def encode(self, texts, convert_to_numpy=True):
        raise RuntimeError("CUDA out of memory (simulated)")


class _WorkingEmbedder:
    def encode(self, texts, convert_to_numpy=True):
        import numpy as np

        return np.array([hash_embedding(t) for t in texts])


def _ingestor_without_model(tmp_path, monkeypatch, embedder):
    """Built with a stub model class, so construction never loads (or checks for) the real
    model; the test then controls exactly what embedding does."""
    monkeypatch.setattr(embed_store_module, "SentenceTransformer", lambda name: embedder)
    return ChromaIngestor(persist_dir=tmp_path / "chroma_db", embedding_model="all-MiniLM-L6-v2")


@pytest.fixture
def no_network(monkeypatch):
    """Fails the test if anything tries an HTTP request or opens a socket, and puts
    cloud-embedding keys in the environment so a fallback would have had them."""
    attempts = []
    import socket

    import requests

    def refuse(*args, **kwargs):
        attempts.append(args[:2])
        raise AssertionError("network call attempted")

    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    for name in ("HF_TOKEN", "HF_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "test-key-not-real")
    return attempts


@pytest.mark.parametrize("embedder", [None, _FailingEmbedder()], ids=["not loaded", "encode fails"])
def test_a_broken_embedder_raises_with_no_fallback_and_no_network_call(tmp_path, monkeypatch, no_network, embedder) -> None:
    ingestor = _ingestor_without_model(tmp_path, monkeypatch, embedder)

    with pytest.raises(EmbedderUnavailable):
        ingestor._embed_texts(["Section 1 Term\nThe term is one year."])
    assert ingestor.embedder_healthy() is False
    assert no_network == []


def test_the_local_embedder_is_used_when_it_works(tmp_path, monkeypatch, no_network) -> None:
    ingestor = _ingestor_without_model(tmp_path, monkeypatch, _WorkingEmbedder())

    assert ingestor._embed_texts(["a"]) == [hash_embedding("a")]
    assert ingestor.embedder_healthy() is True
    assert no_network == []


def test_chroma_telemetry_is_off_in_the_client_settings(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ANONYMIZED_TELEMETRY", raising=False)  # off without relying on the env var

    ingestor = ChromaIngestor(persist_dir=tmp_path / "chroma_db", embedding_model="all-MiniLM-L6-v2")

    assert ingestor.client.get_settings().anonymized_telemetry is False


# --- hybrid (RRF) retrieval ---------------------------------------------------

class _FakeCollection:
    """Stands in for the ChromaDB collection so `query()`'s hybrid re-ranking
    can be tested against a fixed, fabricated semantic-distance ordering."""

    def __init__(self, ids: list[str], documents: list[str], metadatas: list[dict], distances: list[float]) -> None:
        self._ids = ids
        self._documents = documents
        self._metadatas = metadatas
        self._distances = distances

    def query(self, query_embeddings, n_results: int, where=None) -> dict:
        return {
            "ids": [self._ids[:n_results]],
            "documents": [self._documents[:n_results]],
            "metadatas": [self._metadatas[:n_results]],
            "distances": [self._distances[:n_results]],
        }


def _ingestor_with_fake_collection(tmp_path, monkeypatch, **fake_collection_kwargs) -> ChromaIngestor:
    ingestor = ChromaIngestor(persist_dir=tmp_path / "chroma_db", embedding_model="all-MiniLM-L6-v2")
    monkeypatch.setattr(ingestor, "_embed_texts", lambda texts: [[0.0]])
    ingestor.collection = _FakeCollection(**fake_collection_kwargs)
    return ingestor


def test_query_surfaces_a_full_keyword_match_despite_the_worst_semantic_rank(tmp_path, monkeypatch) -> None:
    """Regression test for a real production bug: a chunk that mixes many
    unrelated topics together (e.g. a table of contents listing 20+ document
    titles) gets a smeared, unfocused embedding, so pure semantic-distance
    ranking buries it below completely unrelated chunks even when it's the
    only chunk containing every query term. RRF must recover it within
    top_k by combining semantic rank with keyword-overlap rank."""
    ingestor = _ingestor_with_fake_collection(
        tmp_path,
        monkeypatch,
        ids=["unrelated:1", "unrelated:2", "unrelated:3", "target:1"],
        documents=[
            "Section 12 Assignment. Neither party may assign this agreement.",
            "Section 13 Notices. All notices must be sent in writing.",
            "Section 1 Definitions. Confidential Information means any data.",
            "Transmittal - Resolution of Necessity, item 26 of the exhibit index.",
        ],
        metadatas=[{"source": "a.txt"}, {"source": "a.txt"}, {"source": "a.txt"}, {"source": "b.pdf"}],
        distances=[1.50, 1.55, 1.60, 1.75],  # target is the worst semantic match of the four
    )

    results = ingestor.query("Transmittal Resolution of Necessity", owner="test-user", top_k=2)

    assert "target:1" in [r["chunk_id"] for r in results]


def test_query_keeps_pure_semantic_order_when_no_chunk_has_keyword_overlap(tmp_path, monkeypatch) -> None:
    """Sanity check: when nothing in the candidate pool shares a query
    keyword, hybrid ranking must not scramble the semantic-distance order
    (every candidate ties at the same worst keyword rank, so distance alone
    should still decide the outcome)."""
    ingestor = _ingestor_with_fake_collection(
        tmp_path,
        monkeypatch,
        ids=["a:1", "a:2", "a:3"],
        documents=[
            "Payment terms and invoice due dates for this agreement.",
            "Confidentiality obligations surviving termination of this agreement.",
            "Governing law and venue for disputes under this agreement.",
        ],
        metadatas=[{"source": "a.txt"}] * 3,
        distances=[1.0, 1.2, 1.4],
    )

    results = ingestor.query("liability cap for indemnification claims", owner="test-user", top_k=3)

    assert [r["chunk_id"] for r in results] == ["a:1", "a:2", "a:3"]


# --- owner (multi-tenant) isolation -------------------------------------------

def test_owner_scoping_prevents_cross_user_access(tmp_path, monkeypatch) -> None:
    """The core property this multi-tenancy change exists for: two different
    owners can upload identically-named files into the same collection
    without colliding, and neither owner's query/list/fetch calls can ever
    surface the other owner's chunks — even by guessing a chunk id."""
    ingestor = ChromaIngestor(persist_dir=tmp_path / "chroma_db", embedding_model="all-MiniLM-L6-v2")
    # Avoid any model dependency in tests: a deterministic hash embedding stands in.
    monkeypatch.setattr(ingestor, "_embed_texts", lambda texts: [hash_embedding(t) for t in texts])

    alice_dir = tmp_path / "alice"
    alice_dir.mkdir()
    alice_file = alice_dir / "contract.txt"
    alice_file.write_text("Alpha Corp confidentiality agreement. The term of this agreement is two years.")

    bob_dir = tmp_path / "bob"
    bob_dir.mkdir()
    bob_file = bob_dir / "contract.txt"
    bob_file.write_text("Bravo LLC master services agreement. Payment is due within thirty days.")

    ingestor.ingest_file(alice_file, owner="alice")
    ingestor.ingest_file(bob_file, owner="bob")

    # Same filename for both owners must not collide or merge.
    assert len(ingestor.list_indexed_documents(owner="alice")) == 1
    assert len(ingestor.list_indexed_documents(owner="bob")) == 1

    alice_results = ingestor.query("agreement", owner="alice", top_k=10)
    assert alice_results
    assert all(r["chunk_id"].startswith("alice:") for r in alice_results)
    assert all("Bravo LLC" not in r["text"] for r in alice_results)

    bob_chunk_id = ingestor.query("agreement", owner="bob", top_k=10)[0]["chunk_id"]

    # Alice can never read Bob's chunk, even if she somehow learned its id.
    assert ingestor.get_chunk(bob_chunk_id, owner="alice") is None
    assert ingestor.get_chunk(bob_chunk_id, owner="bob") is not None

    assert ingestor.get_document_full_text("contract.txt", owner="alice")["full_text"].startswith("Alpha Corp")
    assert ingestor.get_document_full_text("contract.txt", owner="bob")["full_text"].startswith("Bravo LLC")
