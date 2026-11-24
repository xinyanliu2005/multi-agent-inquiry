"""Per-user rate limits in Postgres: one atomic upsert per request, fixed windows.

Counters live in a table rather than process memory so that several API workers (and
restarts) share them. Fixed windows allow up to 2x the limit across a window boundary,
which is fine for protecting a free-tier model quota. Old windows are swept occasionally.
Until real auth (Phase 6), user ids come from a dev header, so these limits protect the
quota from accidents, not from someone rotating ids on purpose.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Protocol

from inquiry.db.pool import Pool


@dataclass(frozen=True)
class Limit:
    bucket: str  # e.g. "turns:min"
    hits: int  # allowed per window; 0 disables
    window_s: int


class RateLimiter(Protocol):
    async def hit(self, user_id: str, limit: Limit) -> int | None:
        """Count one request. None if allowed, else seconds until the window resets."""
        ...


class PgRateLimiter:
    def __init__(self, pool: Pool, *, sweep_probability: float = 0.01) -> None:
        self.pool = pool
        self.sweep_probability = sweep_probability

    async def hit(self, user_id: str, limit: Limit) -> int | None:
        if limit.hits <= 0:
            return None
        now = time.time()
        start = now - now % limit.window_s
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "INSERT INTO rate_limits (user_id, bucket, window_start, hits)"
                    " VALUES (%s, %s, to_timestamp(%s), 1)"
                    " ON CONFLICT (user_id, bucket, window_start)"
                    " DO UPDATE SET hits = rate_limits.hits + 1 RETURNING hits",
                    (user_id, limit.bucket, start),
                )
            ).fetchone()
            if random.random() < self.sweep_probability:
                await conn.execute(
                    "DELETE FROM rate_limits WHERE window_start < now() - interval '2 days'"
                )
        hits = row["hits"] if row else 0
        if hits > limit.hits:
            return max(1, int(start + limit.window_s - now) + 1)
        return None
