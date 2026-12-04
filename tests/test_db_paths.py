"""Cheaper database paths (2026-12-02): connection checks only after idle, and one weights
query for the weight overview's three lookups."""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any, cast

from inquiry.db import pool as pool_mod
from inquiry.nutrition.log import latest_by, set_weight, weight_on_or_before, weights_until


async def test_only_long_idle_connections_are_checked(monkeypatch):
    checked: list[Any] = []

    async def fake_check(conn: Any) -> None:
        checked.append(conn)

    monkeypatch.setattr(pool_mod.AsyncConnectionPool, "check_connection", staticmethod(fake_check))

    class Conn:  # weak-referenceable stand-in
        pass

    fresh, idle, unknown = cast(Any, Conn()), cast(Any, Conn()), cast(Any, Conn())
    await pool_mod._mark_returned(fresh)
    await pool_mod._mark_returned(idle)
    pool_mod._returned_at[idle] = time.monotonic() - pool_mod.CHECK_AFTER_IDLE_S - 1
    for conn in (fresh, idle, unknown):
        await pool_mod._check_if_idle(conn)
    assert checked == [idle, unknown]  # never-returned connections are checked too


async def test_one_weights_query_answers_every_lookup(store):
    today = date(2026, 11, 30)
    for days_ago, kg in ((20, 71.0), (9, 70.4), (2, 70.0)):
        await set_weight(store, "u1", today - timedelta(days=days_ago), kg)
    await set_weight(store, "u2", today, 99.0)
    weights = await weights_until(store, "u1", today)
    assert [kg for _, kg in weights] == [71.0, 70.4, 70.0]  # oldest first, caller's only
    assert latest_by(weights, today) == (today - timedelta(days=2), 70.0)
    assert latest_by(weights, today - timedelta(days=7)) == (today - timedelta(days=9), 70.4)
    assert latest_by(weights, today - timedelta(days=30)) is None
    assert await weight_on_or_before(store, "u1", today - timedelta(days=7)) == (
        today - timedelta(days=9),
        70.4,
    )
