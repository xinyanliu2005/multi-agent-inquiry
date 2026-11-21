"""The one AsyncConnectionPool per process, shared by the saver, the store and app queries."""

from __future__ import annotations

from typing import Any, cast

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


def create_pool(settings: Settings) -> Pool:
    """Create (but do not open) the pool. Open it in the FastAPI lifespan."""
    return AsyncConnectionPool[AsyncConnection[DictRow]](
        conninfo=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        kwargs=CONNECTION_KWARGS,
        # Detect dead connections on checkout (typed for TupleRow; works for any row type).
        check=cast(Any, AsyncConnectionPool.check_connection),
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
