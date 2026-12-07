"""Gemini embeddings for the store's semantic index (past-conversation summaries).

One task type (RETRIEVAL_DOCUMENT) for both stored summaries and search queries. Gemini
recommends RETRIEVAL_QUERY for queries, but LangGraph's AsyncPostgresStore embeds search
queries with `aembed_documents` (langgraph-checkpoint-postgres 3.2.x), so production can't
use a separate query type; using the document type in `aembed_query` too makes the
in-memory store (tests) score exactly like production, where MIN_SCORE was calibrated.
Measured 2026-11-24: with asymmetric types the same pairs scored ~0.15 lower.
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
    def __init__(self, *, model: str, dims: int, **client_args: Any) -> None:
        """`client_args` go to `genai.Client`: `api_key=...` for the Gemini API, or
        `vertexai=True, project=..., location=...` for Vertex AI (same model, same
        vectors, so the 0.77 cutoff carries over; see Settings.genai_client_args)."""
        self._client = genai.Client(**client_args)
        self._model = model
        self._dims = dims

    @classmethod
    def from_settings(cls, settings: Any) -> GeminiEmbeddings:
        return cls(
            model=settings.embedding_model,
            dims=settings.embedding_dims,
            **settings.genai_client_args(),
        )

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
        return (await self.aembed_documents([text]))[0]  # see module docstring

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.models.embed_content(
            model=self._model, contents=list(texts), config=self._config("RETRIEVAL_DOCUMENT")
        )
        return self._vectors(resp)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]  # see module docstring


def index_config(settings: Any, embeddings: Embeddings | None) -> dict[str, Any] | None:
    """Store index config: only the `search_text` field is embedded (episodes carry it;
    health record and weight log items don't, so their writes cost no embedding call)."""
    if embeddings is None:
        return None
    return {"dims": settings.embedding_dims, "embed": embeddings, "fields": ["search_text"]}
