"""Local semantic embedding generation using Sentence Transformers.

Models are lazy-loaded on first use so application startup stays fast and
memory is only allocated when embeddings are actually requested.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence


class EmbeddingError(Exception):
    """Raised when embedding model initialization or inference fails."""


class EmbeddingManager:
    """Manages lazy initialization and batched encoding via Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        model: Optional[Any] = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        self.model_name = model_name.strip()
        self.device = device
        self._model: Optional[Any] = model

    @property
    def is_loaded(self) -> bool:
        """Return True once the underlying SentenceTransformer model is initialized."""
        return self._model is not None

    def get_model(self) -> Any:
        """Lazy-load and return the SentenceTransformer model instance."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                kwargs: dict[str, Any] = {}
                if self.device:
                    kwargs["device"] = self.device
                try:
                    # Prefer local cache first so cached models load instantaneously offline
                    self._model = SentenceTransformer(
                        self.model_name, local_files_only=True, **kwargs
                    )
                except Exception:
                    self._model = SentenceTransformer(self.model_name, **kwargs)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        """Generate L2-normalized dense embeddings for a sequence of texts."""
        if not texts:
            return []

        cleaned_texts = [text.strip() for text in texts]
        if any(not text for text in cleaned_texts):
            raise ValueError("Cannot generate embeddings for empty text items.")

        try:
            model = self.get_model()
            vectors = model.encode(
                cleaned_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [
                vector.tolist() if hasattr(vector, "tolist") else list(vector)
                for vector in vectors
            ]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate document embeddings: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate a single L2-normalized embedding vector for a user query."""
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        embeddings = self.embed_texts([query.strip()], batch_size=1)
        return embeddings[0]
