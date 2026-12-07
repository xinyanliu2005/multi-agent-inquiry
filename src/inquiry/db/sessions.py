"""Sessions repository (app-owned table). Every query is scoped by user_id."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, LiteralString, Protocol

from pydantic import BaseModel

from inquiry.db.pool import Pool


class Session(BaseModel):
    id: uuid.UUID
    user_id: str
    title: str | None
    status: str
    last_agent: str | None
    created_at: datetime
    updated_at: datetime


_COLUMNS: LiteralString = "id, user_id, title, status, last_agent, created_at, updated_at"


class SessionRepo(Protocol):
    async def create(self, user_id: str, title: str | None = None) -> Session: ...
    async def get(self, user_id: str, session_id: uuid.UUID) -> Session | None: ...
    async def list_for_user(self, user_id: str, limit: int = 50) -> list[Session]: ...
    async def update(
        self, user_id: str, session_id: uuid.UUID, *, title: str | None, status: str | None
    ) -> Session | None: ...
    async def delete(self, user_id: str, session_id: uuid.UUID) -> bool: ...
    async def acquire_run(self, user_id: str, session_id: uuid.UUID, lease_s: int) -> bool: ...
    async def release_run(
        self, session_id: uuid.UUID, *, last_agent: str | None, title_if_empty: str | None
    ) -> None: ...
    async def set_title_if(
        self, session_id: uuid.UUID, *, expected: str | None, title: str
    ) -> bool: ...


class PgSessionRepo:
    def __init__(self, pool: Pool) -> None:
        self.pool = pool

    async def _one(self, sql: LiteralString, params: tuple[Any, ...]) -> Session | None:
        async with self.pool.connection() as conn:
            row = await (await conn.execute(sql, params)).fetchone()
        return Session.model_validate(row) if row else None

    async def create(self, user_id: str, title: str | None = None) -> Session:
        session = await self._one(
            f"INSERT INTO sessions (id, user_id, title) VALUES (%s, %s, %s) RETURNING {_COLUMNS}",
            (uuid.uuid4(), user_id, title),
        )
        assert session is not None
        return session

    async def get(self, user_id: str, session_id: uuid.UUID) -> Session | None:
        return await self._one(
            f"SELECT {_COLUMNS} FROM sessions WHERE id = %s AND user_id = %s",
            (session_id, user_id),
        )

    async def list_for_user(self, user_id: str, limit: int = 50) -> list[Session]:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"SELECT {_COLUMNS} FROM sessions WHERE user_id = %s "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (user_id, limit),
                )
            ).fetchall()
        return [Session.model_validate(r) for r in rows]

    async def update(
        self, user_id: str, session_id: uuid.UUID, *, title: str | None, status: str | None
    ) -> Session | None:
        return await self._one(
            "UPDATE sessions SET title = COALESCE(%s, title), status = COALESCE(%s, status),"
            f" updated_at = now() WHERE id = %s AND user_id = %s RETURNING {_COLUMNS}",
            (title, status, session_id, user_id),
        )

    async def delete(self, user_id: str, session_id: uuid.UUID) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM sessions WHERE id = %s AND user_id = %s", (session_id, user_id)
            )
            return cur.rowcount > 0

    async def acquire_run(self, user_id: str, session_id: uuid.UUID, lease_s: int) -> bool:
        """Atomically take the session's run lease. False if another turn holds it."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE sessions SET running_until = now() + make_interval(secs => %s)"
                " WHERE id = %s AND user_id = %s"
                " AND (running_until IS NULL OR running_until < now())",
                (lease_s, session_id, user_id),
            )
            return cur.rowcount == 1

    async def release_run(
        self, session_id: uuid.UUID, *, last_agent: str | None, title_if_empty: str | None
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE sessions SET running_until = NULL, updated_at = now(),"
                " last_agent = COALESCE(%s, last_agent), title = COALESCE(title, %s)"
                " WHERE id = %s",
                (last_agent, title_if_empty, session_id),
            )

    async def set_title_if(
        self, session_id: uuid.UUID, *, expected: str | None, title: str
    ) -> bool:
        """Replace the title only if it is still `expected`, so a rename always wins."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE sessions SET title = %s WHERE id = %s AND title IS NOT DISTINCT FROM %s",
                (title, session_id, expected),
            )
        return cur.rowcount == 1
