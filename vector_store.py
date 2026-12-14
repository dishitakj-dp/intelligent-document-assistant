"""ChromaDB vector storage, semantic similarity search, and session isolation.

Each user session gets a dedicated ChromaDB collection AND a `session_id` metadata
filter so documents from separate sessions can never leak across queries.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Optional

import chromadb
from chromadb.config import Settings

from document_processor import ProcessedDocument
from embedding_manager import EmbeddingManager


class VectorStoreError(Exception):
    """Raised when a vector store operation fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Represents a retrieved document chunk with source metadata and similarity score."""

    text: str
    document_name: str
    page_number: Optional[int]
    chunk_index: int
    similarity_score: float
    doc_hash: str


def _build_collection_name(session_id: str) -> str:
    """Create a deterministic, Chroma-safe collection name scoped to a session."""
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
    return f"ida_{digest}"


class VectorStoreManager:
    """Manages session-isolated ChromaDB storage and similarity retrieval."""

    def __init__(
        self,
        session_id: str,
        embedding_manager: EmbeddingManager,
        client: Optional[chromadb.ClientAPI] = None,
        persist_directory: Optional[str] = None,
    ) -> None:
        if not session_id or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        self.session_id = session_id.strip()
        self.embedding_manager = embedding_manager
        self.collection_name = _build_collection_name(self.session_id)

        try:
            if client is not None:
                self._client = client
            elif persist_directory:
                self._client = chromadb.PersistentClient(
                    path=persist_directory,
                    settings=Settings(anonymized_telemetry=False),
                )
            else:
                self._client = chromadb.EphemeralClient(
                    settings=Settings(anonymized_telemetry=False),
                )

            self._collection = self._get_or_create_collection()
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB vector store: {exc}"
            ) from exc

    def _get_or_create_collection(self) -> chromadb.Collection:
        """Retrieve or create the session-scoped cosine similarity collection."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "session_id": self.session_id},
        )

    def has_document(self, doc_hash: str) -> bool:
        """Check whether a document hash is already indexed in this session."""
        if not doc_hash:
            return False
        existing = self._collection.get(
            where={"$and": [{"session_id": self.session_id}, {"doc_hash": doc_hash}]},
            limit=1,
            include=[],
        )
        return bool(existing and existing.get("ids"))

    def add_document(self, document: ProcessedDocument) -> int:
        """Embed and store a processed document's chunks if not already indexed.

        Returns:
            Number of newly stored chunks (0 if the document was already indexed).
        """
        if not document.chunks:
            return 0

        if self.has_document(document.doc_hash):
            return 0

        texts = [chunk.text for chunk in document.chunks]
        embeddings = self.embedding_manager.embed_texts(texts)
        ids = [f"{document.doc_hash}_{chunk.chunk_index}" for chunk in document.chunks]
        metadatas = [chunk.to_metadata(self.session_id) for chunk in document.chunks]

        try:
            self._collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            return len(texts)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to index '{document.document_name}' into ChromaDB: {exc}"
            ) from exc

    def add_documents(
        self, documents: list[ProcessedDocument]
    ) -> tuple[int, int]:
        """Index multiple documents, skipping unchanged duplicates.

        Returns:
            Tuple of (newly_indexed_docs_count, newly_added_chunks_count).
        """
        docs_added = 0
        chunks_added = 0
        for doc in documents:
            added = self.add_document(doc)
            if added > 0:
                docs_added += 1
                chunks_added += added
        return docs_added, chunks_added

    def similarity_search(
        self,
        query: str,
        top_k: int = 4,
        min_similarity: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve the most semantically relevant chunks for the current session."""
        if not query or not query.strip():
            return []

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        total_chunks = self.get_chunk_count()
        if total_chunks == 0:
            return []

        n_results = min(top_k, total_chunks)
        query_embedding = self.embedding_manager.embed_query(query)

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"session_id": self.session_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Semantic search failed: {exc}") from exc

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for text, meta, distance in zip(documents, metadatas, distances):
            if not meta or meta.get("session_id") != self.session_id:
                continue

            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            if similarity < min_similarity:
                continue

            has_page = bool(meta.get("has_page", False))
            raw_page = int(meta.get("page_number", 0))
            page_number = raw_page if has_page and raw_page > 0 else None

            retrieved.append(
                RetrievedChunk(
                    text=text,
                    document_name=str(meta.get("document_name", "Unknown")),
                    page_number=page_number,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    similarity_score=round(similarity, 4),
                    doc_hash=str(meta.get("doc_hash", "")),
                )
            )

        retrieved.sort(key=lambda item: item.similarity_score, reverse=True)
        return retrieved

    def get_chunk_count(self) -> int:
        """Return total number of chunks stored for this session."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count stored chunks: {exc}") from exc

    def get_indexed_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for all documents indexed in this session."""
        if self.get_chunk_count() == 0:
            return []

        records = self._collection.get(
            where={"session_id": self.session_id},
            include=["metadatas"],
        )
        metadatas = records.get("metadatas") or []

        by_hash: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            doc_hash = str(meta.get("doc_hash", ""))
            if doc_hash not in by_hash:
                by_hash[doc_hash] = {
                    "document_name": str(meta.get("document_name", "Unknown")),
                    "file_type": str(meta.get("file_type", "")),
                    "doc_hash": doc_hash,
                    "chunk_count": 0,
                }
            by_hash[doc_hash]["chunk_count"] += 1

        return list(by_hash.values())

    def delete_document(self, doc_hash: str) -> None:
        """Delete all chunks belonging to a specific document in this session."""
        if not doc_hash:
            return
        self._collection.delete(
            where={"$and": [{"session_id": self.session_id}, {"doc_hash": doc_hash}]}
        )

    def clear_session(self) -> None:
        """Remove all documents and chunks associated with this session."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()
