"""The one AsyncConnectionPool per process, shared by the saver, the store and app queries."""

from __future__ import annotations

import time
from typing import Any, cast
from weakref import WeakKeyDictionary

from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from inquiry.config import Settings

Pool = AsyncConnectionPool[AsyncConnection[DictRow]]

# Exactly what AsyncPostgresSaver.from_conn_string uses internally:
# - autocommit: the saver/store manage their own statements; setup() runs DDL
#   (CREATE INDEX CONCURRENTLY) that cannot run inside a transaction block.
# - prepare_threshold=0: prepare every statement on first use (NOT "disable"; that is None).
#   Behind PgBouncer in transaction mode, run PgBouncer >= 1.21 with max_prepared_statements.
# - dict_row: the saver and store read rows as dicts.
CONNECTION_KWARGS: dict[str, Any] = {
    "autocommit": True,
    "prepare_threshold": 0,
    "row_factory": dict_row,
}


# Checking a connection on checkout costs a server round trip, and checking every one
# meant 19 checks per turn (measured 2026-12-02; the saver checks out a connection per
# write): ~19 ms more per turn at a 1 ms network RTT to a hosted database. A connection
# that went back to the pool moments ago is all but certainly alive; one idle for a while
# is the kind a server timeout or failover breaks, so only those are checked (0.1 checks
# per turn under steady use).
CHECK_AFTER_IDLE_S = 30.0
_returned_at: WeakKeyDictionary[Any, float] = WeakKeyDictionary()


async def _mark_returned(conn: AsyncConnection[Any]) -> None:
    """`reset` hook: runs when a connection goes back to the pool."""
    _returned_at[conn] = time.monotonic()


async def _check_if_idle(conn: AsyncConnection[Any]) -> None:
    """`check` hook: runs on checkout; raises if a long-idle connection is dead."""
    if time.monotonic() - _returned_at.get(conn, 0.0) >= CHECK_AFTER_IDLE_S:
        await AsyncConnectionPool.check_connection(cast(Any, conn))


def create_pool(settings: Settings) -> Pool:
    """Create (but do not open) the pool. Open it in the FastAPI lifespan."""
    return AsyncConnectionPool[AsyncConnection[DictRow]](
        conninfo=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        kwargs=CONNECTION_KWARGS,
        # Detect dead connections on checkout, for connections idle long enough to die.
        check=cast(Any, _check_if_idle),
        reset=cast(Any, _mark_returned),
        max_idle=300,
        max_lifetime=1800,
        timeout=settings.db_pool_timeout_s,
        open=False,
        name="inquiry",
    )


async def health(pool: Pool) -> dict[str, Any]:
    async with pool.connection() as conn:
        await conn.execute("SELECT 1")
    return {"db": "ok", "pool": pool.get_stats()}
