"""Apply app migrations (migrations/*.sql) and run the LangGraph saver/store setup.

    uv run python -m inquiry.db.migrate

Run this once per deploy, not at worker boot: setup() takes DDL locks.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import LiteralString, cast

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from inquiry.config import Settings, get_settings
from inquiry.db.pool import Pool, create_pool

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"


def _load_migrations(migrations_dir: Path) -> list[tuple[str, str]]:
    return [(p.name, p.read_text(encoding="utf-8")) for p in sorted(migrations_dir.glob("*.sql"))]


async def apply_app_migrations(pool: Pool, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    applied_now: list[str] = []
    migrations = _load_migrations(migrations_dir)  # small files, read once up front
    async with pool.connection() as conn:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS app_migrations ("
            " name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        rows = await (await conn.execute("SELECT name FROM app_migrations")).fetchall()
        done = {r["name"] for r in rows}
        for name, sql in migrations:
            if name in done:
                continue
            async with conn.transaction():
                # prepare=False + no params -> simple query protocol, which allows
                # several statements in one string.
                await conn.execute(cast(LiteralString, sql), prepare=False)  # trusted repo file
                await conn.execute("INSERT INTO app_migrations (name) VALUES (%s)", (name,))
            applied_now.append(name)
            log.info("applied migration %s", name)
    return applied_now


async def _no_embed(texts: list[str]) -> list[list[float]]:
    raise RuntimeError("setup never embeds")


async def migrate(settings: Settings) -> None:
    pool = create_pool(settings)
    await pool.open(wait=True)
    try:
        applied = await apply_app_migrations(pool)
        await AsyncPostgresSaver(pool).setup()
        index = {"dims": settings.embedding_dims, "embed": _no_embed, "fields": ["search_text"]}
        await AsyncPostgresStore(pool, index=index).setup()  # type: ignore[arg-type]
        print(f"app migrations applied: {applied or 'none (up to date)'}; saver/store setup ok")
    finally:
        await pool.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(migrate(get_settings()))


if __name__ == "__main__":
    main()
