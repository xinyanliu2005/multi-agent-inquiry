"""Gemini embeddings for the store's semantic index (past-conversation summaries).

Documents and queries use different task types, as Gemini recommends for retrieval.
Truncated outputs (768 of 3,072 dims) aren't unit length, so vectors are normalized here;
the store compares them by cosine similarity.
"""

from __future__ import annotations

import math
from typing import Any

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings


def _unit(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class GeminiEmbeddings(Embeddings):
    def __init__(self, *, api_key: str, model: str, dims: int) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dims = dims

    def _config(self, task: str) -> types.EmbedContentConfig:
        return types.EmbedContentConfig(task_type=task, output_dimensionality=self._dims)

    @staticmethod
    def _vectors(resp: Any) -> list[list[float]]:
        return [_unit(list(e.values or [])) for e in resp.embeddings or []]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.aio.models.embed_content(
            model=self._model, contents=list(texts), config=self._config("RETRIEVAL_DOCUMENT")
        )
        return self._vectors(resp)

    async def aembed_query(self, text: str) -> list[float]:
        resp = await self._client.aio.models.embed_content(
            model=self._model, contents=[text], config=self._config("RETRIEVAL_QUERY")
        )
        return self._vectors(resp)[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.models.embed_content(
            model=self._model, contents=list(texts), config=self._config("RETRIEVAL_DOCUMENT")
        )
        return self._vectors(resp)

    def embed_query(self, text: str) -> list[float]:
        resp = self._client.models.embed_content(
            model=self._model, contents=[text], config=self._config("RETRIEVAL_QUERY")
        )
        return self._vectors(resp)[0]


def index_config(settings: Any, embeddings: Embeddings | None) -> dict[str, Any] | None:
    """Store index config: only the `search_text` field is embedded (episodes carry it;
    health record and weight log items don't, so their writes cost no embedding call)."""
    if embeddings is None:
        return None
    return {"dims": settings.embedding_dims, "embed": embeddings, "fields": ["search_text"]}
