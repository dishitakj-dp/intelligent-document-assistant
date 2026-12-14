"""Automated tests for embeddings, ChromaDB storage, retrieval, and session isolation."""

from __future__ import annotations

import hashlib
import math
import chromadb
from chromadb.config import Settings
import pytest

from document_processor import DocumentProcessor
from embedding_manager import EmbeddingManager
from vector_store import VectorStoreManager


class DeterministicMockModel:
    """Fast deterministic embedding stub for unit tests (simulates 4D semantic vectors)."""

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [
                1.0 if any(k in lower for k in ("vacation", "leave", "pto", "holiday")) else 0.05,
                1.0 if any(k in lower for k in ("password", "security", "mfa", "encrypt")) else 0.05,
                1.0 if any(k in lower for k in ("revenue", "budget", "quarter", "finance")) else 0.05,
                0.2 + (int(hashlib.md5(lower.encode()).hexdigest()[:2], 16) / 2550.0),
            ]
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec))
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _make_shared_client() -> chromadb.ClientAPI:
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


def test_embedding_manager_real_model_generates_normalized_vectors() -> None:
    manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
    assert manager.is_loaded is False

    vectors = manager.embed_texts(
        [
            "Employees receive 20 days of paid time off annually.",
            "Multi-factor authentication is mandatory for VPN access.",
        ]
    )
    assert manager.is_loaded is True
    assert len(vectors) == 2
    assert len(vectors[0]) == 384

    norm = math.sqrt(sum(x * x for x in vectors[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-3)

    query_vec = manager.embed_query("How many PTO days do employees get?")
    assert len(query_vec) == 384


def test_vector_store_indexing_deduplication_and_retrieval() -> None:
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=40)
    doc = processor.process_file(
        "handbook.txt",
        (
            b"Paid Time Off Policy: Full-time employees receive 20 days of PTO per year.\n\n"
            b"Security Policy: All laptops must use disk encryption and hardware MFA."
        ),
    )

    emb_manager = EmbeddingManager(model=DeterministicMockModel())
    store = VectorStoreManager(
        session_id="session-alpha",
        embedding_manager=emb_manager,
        client=_make_shared_client(),
    )

    added_first = store.add_document(doc)
    added_second = store.add_document(doc)

    assert added_first == len(doc.chunks)
    assert added_second == 0
    assert store.get_chunk_count() == len(doc.chunks)

    results = store.similarity_search("How many days of PTO or vacation do staff get?", top_k=2)
    assert len(results) >= 1
    assert results[0].document_name == "handbook.txt"
    assert "PTO" in results[0].text or "Paid Time Off" in results[0].text
    assert results[0].similarity_score > 0.5


def test_session_isolation_prevents_cross_session_retrieval() -> None:
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=40)
    doc_a = processor.process_file(
        "secret_project_a.txt",
        b"Project Apollo budget is 5 million dollars for Q4.",
    )
    doc_b = processor.process_file(
        "policy_b.txt",
        b"Employees must rotate passwords every 90 days for security.",
    )

    shared_client = _make_shared_client()
    emb_manager = EmbeddingManager(model=DeterministicMockModel())

    store_a = VectorStoreManager("session-user-a", emb_manager, client=shared_client)
    store_b = VectorStoreManager("session-user-b", emb_manager, client=shared_client)
    store_a.clear_session()
    store_b.clear_session()

    store_a.add_document(doc_a)
    store_b.add_document(doc_b)

    results_b = store_b.similarity_search("Project Apollo budget", top_k=5)
    assert all(chunk.document_name != "secret_project_a.txt" for chunk in results_b)
    assert store_b.get_indexed_documents()[0]["document_name"] == "policy_b.txt"

    results_a = store_a.similarity_search("password security", top_k=5)
    assert all(chunk.document_name != "policy_b.txt" for chunk in results_a)

    store_a.clear_session()
    assert store_a.get_chunk_count() == 0
    assert store_b.get_chunk_count() == len(doc_b.chunks)


def test_empty_query_raises_or_returns_empty_cleanly() -> None:
    emb_manager = EmbeddingManager(model=DeterministicMockModel())
    store = VectorStoreManager("session-empty", emb_manager, client=_make_shared_client())
    store.clear_session()

    assert store.similarity_search("   ") == []
    assert store.similarity_search("anything") == []
    with pytest.raises(ValueError):
        emb_manager.embed_query("   ")
