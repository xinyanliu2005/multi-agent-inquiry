"""Load test: many patients chatting at once through the real API, graph, and Postgres, with
a scripted model that answers after a realistic delay (no Gemini calls, no quota).

    uv run python evals/loadtest.py --users 40 --turns 3 --pool 5 --latency 1.5

It measures what the app itself adds (routing, checkpoints, store reads, the run lease, the
connection pool) under concurrency: per-turn latency, errors, and pool pressure. Model
latency is simulated, so real-world turns add Gemini's own time on top. Needs the docker
db (migrated). Test users are deleted afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any

import httpx

from inquiry.api.main import create_app
from inquiry.config import Settings
from inquiry.llm.client import ModelTurn

# Which turn a model call belongs to. Set by the simulated patient before each request; the
# request (and the background task running the turn) inherit it, so the scripted model can
# record the time it spent on each turn and the report can subtract it.
TURN: ContextVar[str] = ContextVar("turn", default="")
MODEL_S: dict[str, float] = {}
CALLS: dict[str, int] = {}


class ScriptedLLM:
    """Answers every call after `latency` seconds (± 30%), like a busy but healthy model."""

    configured = False  # no after-turn titles or summaries

    def __init__(self, latency: float) -> None:
        self.latency = latency

    async def _wait(self, share: float = 1.0) -> None:
        seconds = self.latency * share * random.uniform(0.7, 1.3)
        key = TURN.get()
        MODEL_S[key] = MODEL_S.get(key, 0.0) + seconds
        CALLS[key] = CALLS.get(key, 0) + 1
        await asyncio.sleep(seconds)

    async def stream_turn(self, *, on_text: Callable[[str], None], **_: Any) -> ModelTurn:
        await self._wait()
        text = "Thanks. How long has this been going on?"
        on_text(text)
        content = {"role": "model", "parts": [{"text": text}]}
        return ModelTurn(content=content, finish_reason="STOP", outcome="ok", model="scripted")

    async def generate_json(self, *, schema: Any, **_: Any) -> Any:
        await self._wait(0.3)  # the router: a short call
        return schema.model_validate({"agent": "inquiry", "risk_level": "low", "reason": "x"})

    async def generate_text(self, **_: Any) -> str:
        await self._wait()
        return "ok"

    async def upload_file(self, **_: Any) -> Any:
        raise NotImplementedError

    async def delete_file(self, name: str) -> None:
        return None


async def patient(
    client: httpx.AsyncClient,
    turns: int,
    latencies: list[float],
    errors: list[str],
    overheads: list[float],
) -> str:
    user = f"load-{uuid.uuid4().hex[:8]}"
    hdr = {"X-User-Id": user}
    sid = (await client.post("/api/sessions", json={}, headers=hdr)).json()["id"]
    for n in range(turns):
        key = f"{user}:{n}"
        TURN.set(key)
        started = time.monotonic()
        r = await client.post(
            f"/api/sessions/{sid}/chat", json={"text": f"My knee hurts ({n})"}, headers=hdr
        )
        events = [line[7:] for line in r.text.splitlines() if line.startswith("event: ")]
        if r.status_code != 200 or "done" not in events or "error" in events:
            errors.append(f"{r.status_code} {events[-1:]}")
        else:
            took = time.monotonic() - started
            latencies.append(took)
            overheads.append(took - MODEL_S.get(key, 0.0))
    return user


def pct(values: Sequence[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


async def main(users: int, turns: int, pool: int, latency: float) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key=None,
        db_pool_min_size=1,
        db_pool_max_size=pool,
        rate_turns_per_min=0,
        rate_turns_per_day=0,
    )
    app = create_app(settings, llm=ScriptedLLM(latency))  # type: ignore[arg-type]
    latencies: list[float] = []
    errors: list[str] = []
    overheads: list[float] = []
    peak: dict[str, Any] = {}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://load", timeout=120) as c:

            async def watch() -> None:
                while True:
                    stats = (await c.get("/healthz")).json()["pool"]
                    for k in ("pool_size", "requests_waiting"):
                        peak[k] = max(peak.get(k, 0), stats.get(k, 0))
                    await asyncio.sleep(0.2)

            watcher = asyncio.create_task(watch())
            started = time.monotonic()
            ids = await asyncio.gather(
                *(patient(c, turns, latencies, errors, overheads) for _ in range(users))
            )
            elapsed = time.monotonic() - started
            watcher.cancel()
            for runs in [app.state.deps.runs]:
                if runs:
                    await asyncio.wait(set(runs), timeout=30)
            for user in ids:  # clean up the test users' conversations
                hdr = {"X-User-Id": user}
                for s in (await c.get("/api/sessions", headers=hdr)).json():
                    await c.delete(f"/api/sessions/{s['id']}", headers=hdr)

    total = users * turns
    print(
        json.dumps(
            {
                "users": users,
                "turns_per_user": turns,
                "pool_max": pool,
                "model_latency_s": latency,
                "turns_ok": len(latencies),
                "errors": len(errors),
                "error_samples": errors[:3],
                "wall_s": round(elapsed, 1),
                "turns_per_s": round(total / elapsed, 1),
                "latency_s": {
                    "p50": round(statistics.median(latencies), 2) if latencies else None,
                    "p95": round(pct(latencies, 0.95), 2) if latencies else None,
                    "max": round(max(latencies), 2) if latencies else None,
                },
                # Turn time minus the simulated model time of that same turn: what the app
                # (API, graph, Postgres, pool waits) adds, per turn.
                "app_overhead_s": {
                    "p50": round(statistics.median(overheads), 3) if overheads else None,
                    "p95": round(pct(overheads, 0.95), 3) if overheads else None,
                },
                "model_calls_per_turn": round(sum(CALLS.values()) / max(len(CALLS), 1), 2),
                "pool_peak": {
                    "connections": peak.get("pool_size"),
                    "waiting": peak.get("requests_waiting"),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=40)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--latency", type=float, default=1.5, help="simulated model seconds per call")
    a = p.parse_args()
    asyncio.run(main(a.users, a.turns, a.pool, a.latency))
