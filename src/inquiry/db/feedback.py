"""Ratings of individual replies (app table `feedback`). User-facing queries are scoped by
user_id; `quality()` aggregates across users and is for admins only (route-enforced)."""

from __future__ import annotations

import uuid
from typing import Any, Protocol

from inquiry.db.pool import Pool

REASONS = ("wrong", "unsafe", "unclear", "not_relevant", "other")


class FeedbackRepo(Protocol):
    async def upsert(
        self,
        *,
        user_id: str,
        session_id: uuid.UUID,
        message_key: str,
        agent: str | None,
        rating: int,
        reason: str,
        comment: str,
        excerpt: str,
    ) -> None: ...
    async def delete(self, user_id: str, session_id: uuid.UUID, message_key: str) -> bool: ...
    async def for_session(self, user_id: str, session_id: uuid.UUID) -> dict[str, int]: ...
    async def for_user(self, user_id: str) -> list[dict[str, Any]]: ...
    async def quality(self, days: int) -> dict[str, Any]: ...


class PgFeedbackRepo:
    def __init__(self, pool: Pool) -> None:
        self.pool = pool

    async def upsert(
        self,
        *,
        user_id: str,
        session_id: uuid.UUID,
        message_key: str,
        agent: str | None,
        rating: int,
        reason: str,
        comment: str,
        excerpt: str,
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO feedback (user_id, session_id, message_key, agent, rating, reason,"
                " comment, excerpt) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (user_id, session_id, message_key) DO UPDATE SET"
                " rating = EXCLUDED.rating, reason = EXCLUDED.reason, comment = EXCLUDED.comment,"
                " agent = EXCLUDED.agent, excerpt = EXCLUDED.excerpt, updated_at = now()",
                (user_id, session_id, message_key, agent, rating, reason, comment, excerpt),
            )

    async def delete(self, user_id: str, session_id: uuid.UUID, message_key: str) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM feedback WHERE user_id = %s AND session_id = %s AND message_key = %s",
                (user_id, session_id, message_key),
            )
        return cur.rowcount > 0

    async def for_session(self, user_id: str, session_id: uuid.UUID) -> dict[str, int]:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT message_key, rating FROM feedback"
                    " WHERE user_id = %s AND session_id = %s",
                    (user_id, session_id),
                )
            ).fetchall()
        return {r["message_key"]: r["rating"] for r in rows}

    async def for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Every rating this patient gave (for their data export)."""
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT session_id, message_key, agent, rating, reason, comment, excerpt,"
                    " created_at, updated_at FROM feedback WHERE user_id = %s"
                    " ORDER BY created_at",
                    (user_id,),
                )
            ).fetchall()
        return [
            {**r, "session_id": str(r["session_id"]), "rating": "up" if r["rating"] > 0 else "down",
             "created_at": r["created_at"].isoformat(), "updated_at": r["updated_at"].isoformat()}
            for r in rows
        ]  # fmt: skip

    async def quality(self, days: int) -> dict[str, Any]:
        since = "updated_at >= now() - make_interval(days => %s)"
        async with self.pool.connection() as conn:
            by_agent = await (
                await conn.execute(
                    "SELECT coalesce(agent, 'unknown') AS agent, count(*) AS rated,"
                    " count(*) FILTER (WHERE rating = 1) AS helpful"
                    f" FROM feedback WHERE {since} GROUP BY 1 ORDER BY 2 DESC",
                    (days,),
                )
            ).fetchall()
            reasons = await (
                await conn.execute(
                    "SELECT reason, count(*) AS n FROM feedback"
                    f" WHERE rating = -1 AND {since} GROUP BY 1 ORDER BY 2 DESC",
                    (days,),
                )
            ).fetchall()
            recent = await (
                await conn.execute(
                    "SELECT agent, reason, comment, excerpt, updated_at FROM feedback"
                    f" WHERE rating = -1 AND {since} ORDER BY updated_at DESC LIMIT 20",
                    (days,),
                )
            ).fetchall()
        rated = sum(r["rated"] for r in by_agent)
        helpful = sum(r["helpful"] for r in by_agent)
        return {
            "days": days,
            "rated": rated,
            "helpful": helpful,
            "by_agent": [dict(r) for r in by_agent],
            "reasons": [dict(r) for r in reasons],
            "recent_not_helpful": [
                {**dict(r), "updated_at": r["updated_at"].isoformat()} for r in recent
            ],
        }
