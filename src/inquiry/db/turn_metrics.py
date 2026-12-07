"""Per-turn performance numbers (app table `turn_metrics`) for the admin view.

One row per completed turn: which AI role answered, which model, wall time, model calls,
and token counts. Numbers only, never text (invariant 16); rows are deleted with their
session. `performance()` aggregates across patients and is admin-only (route-enforced).
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from inquiry.db.pool import Pool

log = logging.getLogger(__name__)


def turn_numbers(meta: Sequence[dict[str, Any]], fallback_models: Sequence[str]) -> dict[str, Any]:
    """Sum the usage of this turn's model messages (message_meta entries after the
    patient's latest message)."""
    start = max((i for i, m in enumerate(meta) if m.get("kind") == "user"), default=-1)
    turn = list(meta[start + 1 :])
    usage = [m.get("usage") or {} for m in turn if m.get("kind") == "model"]
    models = [u["model"] for u in usage if u.get("model")]
    return {
        "calls": len(usage) + sum(1 for m in turn if m.get("kind") == "fallback"),
        "model": models[-1] if models else None,
        "prompt_tokens": sum(u.get("prompt", 0) for u in usage),
        "cached_tokens": sum(u.get("cached", 0) for u in usage),
        "output_tokens": sum(u.get("out", 0) for u in usage),
        "thinking_tokens": sum(u.get("thoughts", 0) for u in usage),
        # A fallback model answered (or the turn ended with a canned reply).
        "fallback": any(m in fallback_models for m in models)
        or any(m.get("kind") == "fallback" for m in turn),
    }


class PgTurnMetrics:
    def __init__(self, pool: Pool) -> None:
        self.pool = pool

    async def record(
        self, session_id: uuid.UUID, agent: str | None, ms: int, numbers: dict[str, Any]
    ) -> None:
        try:
            async with self.pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO turn_metrics (session_id, agent, model, ms, calls, prompt_tokens,"
                    " cached_tokens, output_tokens, thinking_tokens, fallback, first_token_ms)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        session_id,
                        agent,
                        numbers["model"],
                        ms,
                        numbers["calls"],
                        numbers["prompt_tokens"],
                        numbers["cached_tokens"],
                        numbers["output_tokens"],
                        numbers["thinking_tokens"],
                        numbers["fallback"],
                        numbers.get("first_token_ms"),
                    ),
                )
        except Exception:  # metrics must never break a turn
            log.warning("turn_metrics write failed session=%s", session_id, exc_info=True)

    async def performance(self, days: int) -> dict[str, Any]:
        since = "created_at >= now() - make_interval(days => %s)"
        async with self.pool.connection() as conn:
            by_agent = await (
                await conn.execute(
                    "SELECT agent, count(*) AS turns,"
                    " percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) AS p50_ms,"
                    " percentile_cont(0.95) WITHIN GROUP (ORDER BY ms) AS p95_ms,"
                    " percentile_cont(0.5) WITHIN GROUP (ORDER BY first_token_ms)"
                    " AS p50_first_token_ms,"
                    " percentile_cont(0.95) WITHIN GROUP (ORDER BY first_token_ms)"
                    " AS p95_first_token_ms,"
                    " avg(calls) AS calls, avg(prompt_tokens) AS prompt_tokens,"
                    " sum(cached_tokens)::float / nullif(sum(prompt_tokens), 0) AS cached_share,"
                    " avg(thinking_tokens) AS thinking_tokens, avg(output_tokens) AS output_tokens,"
                    " avg(fallback::int) AS fallback_share"
                    f" FROM turn_metrics WHERE {since} GROUP BY agent ORDER BY turns DESC",
                    (days,),
                )
            ).fetchall()
            by_model = await (
                await conn.execute(
                    "SELECT model, count(*) AS turns,"
                    " percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) AS p50_ms"
                    f" FROM turn_metrics WHERE {since} AND model IS NOT NULL"
                    " GROUP BY model ORDER BY turns DESC",
                    (days,),
                )
            ).fetchall()

        def clean(row: dict[str, Any]) -> dict[str, Any]:
            return {
                k: (round(float(v), 3) if isinstance(v, float | Decimal) else v)
                for k, v in row.items()
            }

        return {
            "days": days,
            "by_agent": [clean(dict(r)) for r in by_agent],
            "by_model": [clean(dict(r)) for r in by_model],
        }
