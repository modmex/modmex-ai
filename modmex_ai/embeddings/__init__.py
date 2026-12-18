"""Text embeddings: words as vectors, for search by meaning."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

__all__ = ["EmbeddingProvider"]


class EmbeddingProvider(ABC):
    """Turns texts into vectors; texts that mean the same land close, across languages.

    Vectors from different models (or dimensions) are not comparable: an index
    built with one provider is searched with the same one.
    """

    #: Length of every vector this provider returns.
    dimensions: int

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the order given (an empty list for no texts)."""
