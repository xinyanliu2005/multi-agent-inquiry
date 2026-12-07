"""Per-model request counts and learned free-tier quotas (app table `model_usage`).

The LLM client reports every attempt (`request`) and every 429 (`limited`). A 429 tells
us, in its google.rpc details, whether the quota is per day, its limit, and how long until
it resets (RetryInfo). Recording that in Postgres lets every API worker, and a restarted
one, skip a model whose daily quota is gone until it resets, instead of each worker
rediscovering it with failed calls. Writes are fire-and-forget tasks so a model call never
waits on the database.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from inquiry.db.pool import Pool

log = logging.getLogger(__name__)
PACIFIC = ZoneInfo("America/Los_Angeles")  # Google's daily quotas reset at midnight PT


def quota_day(now: datetime | None = None) -> date:
    return (now or datetime.now(UTC)).astimezone(PACIFIC).date()


class UsageRecorder(Protocol):
    def request(self, model: str) -> None: ...
    def limited(
        self, model: str, *, per_day: bool, limit: int | None, retry_after_s: float | None
    ) -> None: ...


class PgModelUsage:
    def __init__(self, pool: Pool) -> None:
        self.pool = pool
        self._tasks: set[asyncio.Task[None]] = set()

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def request(self, model: str) -> None:
        self._spawn(self._bump(model, requests=1))

    def limited(
        self, model: str, *, per_day: bool, limit: int | None, retry_after_s: float | None
    ) -> None:
        until = None
        if per_day:
            until = datetime.now(UTC) + timedelta(seconds=retry_after_s or 0)
            if not retry_after_s:  # no RetryInfo: until the next Pacific midnight
                tomorrow = quota_day() + timedelta(days=1)
                until = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=PACIFIC)
        self._spawn(self._bump(model, limited=1, limit=limit if per_day else None, until=until))

    async def _bump(
        self,
        model: str,
        *,
        requests: int = 0,
        limited: int = 0,
        limit: int | None = None,
        until: datetime | None = None,
    ) -> None:
        try:
            async with self.pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO model_usage (day, model, requests, rate_limited, daily_limit,"
                    " exhausted_until) VALUES (%s, %s, %s, %s, %s, %s)"
                    " ON CONFLICT (day, model) DO UPDATE SET"
                    " requests = model_usage.requests + EXCLUDED.requests,"
                    " rate_limited = model_usage.rate_limited + EXCLUDED.rate_limited,"
                    " daily_limit = COALESCE(EXCLUDED.daily_limit, model_usage.daily_limit),"
                    " exhausted_until = GREATEST(model_usage.exhausted_until,"
                    " EXCLUDED.exhausted_until), updated_at = now()",
                    (quota_day(), model, requests, limited, limit, until),
                )
        except Exception:  # metrics must never break a turn
            log.warning("model_usage write failed model=%s", model, exc_info=True)

    async def exhausted(self) -> dict[str, datetime]:
        """Models whose daily quota is gone, and when it resets."""
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT model, max(exhausted_until) AS until FROM model_usage"
                    " WHERE exhausted_until > now() GROUP BY model"
                )
            ).fetchall()
        return {r["model"]: r["until"] for r in rows}

    async def today(self) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT model, requests, rate_limited, daily_limit, exhausted_until"
                    " FROM model_usage WHERE day = %s ORDER BY requests DESC",
                    (quota_day(),),
                )
            ).fetchall()
        return [
            {
                **r,
                "exhausted_until": r["exhausted_until"].isoformat()
                if r["exhausted_until"]
                else None,
            }
            for r in rows
        ]

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.wait(set(self._tasks), timeout=5)
