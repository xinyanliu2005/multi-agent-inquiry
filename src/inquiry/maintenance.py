"""Background upkeep, started in the API lifespan.

- Every 5 minutes: read which models' daily quotas are exhausted (any worker may have hit
  the 429) and skip them in this worker's chain until they reset.
- Every 6 hours: prune the checkpoints of conversations inactive for
  `CHECKPOINT_PRUNE_DAYS` (30) to their latest one, with LangGraph's own
  `aprune(keep_latest)`. A thread keeps its full conversation (the latest checkpoint holds
  every message); what goes is the per-step history, which grows faster than the
  conversation (measured: about 0.9 MB of checkpoints per 20 turns). Cost: "Try again" and
  the checkpoint history aren't available on a pruned conversation. A Postgres advisory
  lock keeps two workers from pruning at once (aprune isn't safe to run concurrently on
  one thread).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

log = logging.getLogger(__name__)

QUOTA_REFRESH_S = 300.0
PRUNE_EVERY_S = 6 * 3600.0
PRUNE_BATCH = 200
PRUNE_LOCK = 7_355_608  # advisory lock key for pruning


async def refresh_quotas(usage: Any, client: Any) -> int:
    exhausted = await usage.exhausted()
    for model, until in exhausted.items():
        client.mark_exhausted(model, until)
    return len(exhausted)


async def prune_inactive(pool: Any, checkpointer: Any, days: int) -> int:
    """Prune up to PRUNE_BATCH inactive conversations. Returns how many were pruned."""
    if days <= 0:
        return 0
    async with pool.connection() as conn:
        row = await (
            await conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (PRUNE_LOCK,))
        ).fetchone()
        if not row or not row["ok"]:
            return 0
        try:
            rows = await (
                await conn.execute(
                    "SELECT id FROM sessions WHERE updated_at < now() - make_interval(days => %s)"
                    " AND (running_until IS NULL OR running_until < now())"
                    " AND (pruned_at IS NULL OR pruned_at < updated_at)"
                    " ORDER BY updated_at LIMIT %s",
                    (days, PRUNE_BATCH),
                )
            ).fetchall()
            ids = [str(r["id"]) for r in rows]
            if ids:
                await checkpointer.aprune(ids, strategy="keep_latest")
                await conn.execute(
                    "UPDATE sessions SET pruned_at = now() WHERE id = ANY(%s::uuid[])", (ids,)
                )
                log.info("pruned checkpoints of %d inactive conversations", len(ids))
            return len(ids)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (PRUNE_LOCK,))


async def maintenance_loop(deps: Any) -> None:
    since_prune = PRUNE_EVERY_S - 2 * QUOTA_REFRESH_S  # first prune 10 min after start
    while True:
        try:
            if deps.model_usage is not None and hasattr(deps.llm, "mark_exhausted"):
                await refresh_quotas(deps.model_usage, deps.llm)
            if since_prune >= PRUNE_EVERY_S:
                since_prune = 0.0
                await prune_inactive(
                    deps.pool, deps.checkpointer, deps.settings.checkpoint_prune_days
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            task = asyncio.current_task()
            if task is not None and task.cancelling():  # an error while being cancelled
                raise asyncio.CancelledError from None
            log.warning("maintenance pass failed", exc_info=True)
        await asyncio.sleep(QUOTA_REFRESH_S)
        since_prune += QUOTA_REFRESH_S
