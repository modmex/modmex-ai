from __future__ import annotations

import os
from collections.abc import Sequence

from modmex_ai.embeddings import EmbeddingProvider
from modmex_ai.errors import ProviderError
from modmex_ai.http import HttpClient

#: Inputs per request the embeddings endpoint accepts.
BATCH = 2048


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embeddings (``/v1/embeddings``), sync, batched.

    Texts are cut to ``max_characters`` (the model reads about 8,191 tokens) and
    an empty text is sent as one space, so every text gets its vector.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        max_characters: int = 8000,
        base_url: str = "https://api.openai.com/v1",
        http_client: HttpClient | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.dimensions = dimensions
        self.max_characters = max_characters
        self.base_url = base_url.rstrip("/")
        self.http_client = http_client or HttpClient()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            vectors += self._batch(texts[start:start + BATCH])
        return vectors

    def _batch(self, texts: Sequence[str]) -> list[list[float]]:
        response = self.http_client.post_json(
            f"{self.base_url}/embeddings",
            headers=self._headers(),
            data={
                "model": self.model,
                "input": [text[: self.max_characters] or " " for text in texts],
                "dimensions": self.dimensions,
            },
        )
        body = response.body
        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise ProviderError("OpenAI embeddings response did not include one vector per text")
        ordered = sorted(rows, key=lambda row: row["index"])
        return [row["embedding"] for row in ordered]

    def _headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
