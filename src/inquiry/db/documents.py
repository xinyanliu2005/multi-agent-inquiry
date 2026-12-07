"""Documents repository (app-owned table). Every user-facing query is scoped by user_id.

The PDF bytes live here because Gemini Files API uploads expire after 48 hours; the
latest upload is cached in file_uri / file_name / file_expires_at and refreshed on demand.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, LiteralString, Protocol

from pydantic import BaseModel

from inquiry.db.pool import Pool


class Document(BaseModel):
    id: uuid.UUID
    user_id: str
    session_id: uuid.UUID | None
    filename: str
    sha256: str
    pages: int | None
    mime_type: str
    status: str  # processing | ready | failed
    error: str | None
    file_uri: str | None
    file_name: str | None
    file_expires_at: datetime | None
    created_at: datetime
    processed_at: datetime | None
    content: bytes | None = None  # only loaded when asked for


_COLUMNS: LiteralString = (
    "id, user_id, session_id, filename, sha256, pages, mime_type, status, error, "
    "file_uri, file_name, file_expires_at, created_at, processed_at"
)


class DocumentRepo(Protocol):
    async def create(
        self,
        *,
        user_id: str,
        session_id: uuid.UUID | None,
        filename: str,
        sha256: str,
        pages: int,
        content: bytes,
    ) -> Document: ...
    async def get(
        self, user_id: str, doc_id: uuid.UUID, *, with_content: bool = False
    ) -> Document | None: ...
    async def list_for_user(
        self, user_id: str, session_id: uuid.UUID | None = None, limit: int = 100
    ) -> list[Document]: ...
    async def set_file(
        self, doc_id: uuid.UUID, *, uri: str, name: str, expires_at: datetime | None
    ) -> None: ...
    async def set_status(
        self, doc_id: uuid.UUID, status: str, error: str | None = None
    ) -> None: ...
    async def delete(self, user_id: str, doc_id: uuid.UUID) -> Document | None: ...


class PgDocumentRepo:
    def __init__(self, pool: Pool) -> None:
        self.pool = pool

    async def create(
        self,
        *,
        user_id: str,
        session_id: uuid.UUID | None,
        filename: str,
        sha256: str,
        pages: int,
        content: bytes,
    ) -> Document:
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO documents (id, user_id, session_id, filename, sha256, pages,"
                    f" content) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING {_COLUMNS}",
                    (uuid.uuid4(), user_id, session_id, filename, sha256, pages, content),
                )
            ).fetchone()
        assert row is not None
        return Document.model_validate(row)

    async def get(
        self, user_id: str, doc_id: uuid.UUID, *, with_content: bool = False
    ) -> Document | None:
        cols: LiteralString = f"{_COLUMNS}, content" if with_content else _COLUMNS
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"SELECT {cols} FROM documents WHERE id = %s AND user_id = %s",
                    (doc_id, user_id),
                )
            ).fetchone()
        return Document.model_validate(row) if row else None

    async def list_for_user(
        self, user_id: str, session_id: uuid.UUID | None = None, limit: int = 100
    ) -> list[Document]:
        sql: LiteralString = f"SELECT {_COLUMNS} FROM documents WHERE user_id = %s"
        params: tuple[Any, ...] = (user_id,)
        if session_id is not None:
            sql += " AND session_id = %s"
            params += (session_id,)
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(sql + " ORDER BY created_at DESC LIMIT %s", (*params, limit))
            ).fetchall()
        return [Document.model_validate(r) for r in rows]

    async def set_file(
        self, doc_id: uuid.UUID, *, uri: str, name: str, expires_at: datetime | None
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE documents SET file_uri = %s, file_name = %s, file_expires_at = %s"
                " WHERE id = %s",
                (uri, name, expires_at, doc_id),
            )

    async def set_status(self, doc_id: uuid.UUID, status: str, error: str | None = None) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE documents SET status = %s, error = %s, processed_at = now() WHERE id = %s",
                (status, error, doc_id),
            )

    async def delete(self, user_id: str, doc_id: uuid.UUID) -> Document | None:
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"DELETE FROM documents WHERE id = %s AND user_id = %s RETURNING {_COLUMNS}",
                    (doc_id, user_id),
                )
            ).fetchone()
        return Document.model_validate(row) if row else None
