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

from _serve import serve
from inquiry.api.main import create_app
from inquiry.config import Settings
from inquiry.llm.client import ModelTurn

# Which turn a model call belongs to. The simulated patient sends it as a header; a wrapper
# around the app sets it for the request, the background task running the turn inherits it,
# and the scripted model records the time it spent on each turn so the report can subtract it.
TURN: ContextVar[str] = ContextVar("turn", default="")
MODEL_S: dict[str, float] = {}
CALLS: dict[str, int] = {}


def with_turn(app: Any) -> Any:
    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            for k, v in scope["headers"]:
                if k == b"x-load-turn":
                    TURN.set(v.decode())
        await app(scope, receive, send)

    return wrapped


class ScriptedLLM:
    """Answers every call after `latency` seconds (± 30%), like a busy but healthy model."""

    configured = False  # no after-turn titles or summaries
    files_api = True

    def __init__(self, latency: float) -> None:
        self.latency = latency

    async def _wait(self, share: float = 1.0, *, call: bool = True) -> None:
        seconds = self.latency * share * random.uniform(0.7, 1.3)
        key = TURN.get()
        MODEL_S[key] = MODEL_S.get(key, 0.0) + seconds
        CALLS[key] = CALLS.get(key, 0) + call
        await asyncio.sleep(seconds)

    async def stream_turn(self, *, on_text: Callable[[str], None], **_: Any) -> ModelTurn:
        # Like a real model: most of the time passes before the first word (queueing and
        # thinking), then the text streams in a few chunks.
        await self._wait(0.7)
        text = "Thanks. How long has this been going on?"
        words = text.split(" ")
        for i in range(0, len(words), 3):
            on_text(" ".join(words[i : i + 3]) + " ")
            await self._wait(0.1, call=False)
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
    first_words: list[float],
) -> str:
    user = f"load-{uuid.uuid4().hex[:8]}"
    hdr = {"X-User-Id": user}
    sid = (await client.post("/api/sessions", json={}, headers=hdr)).json()["id"]
    for n in range(turns):
        key = f"{user}:{n}"
        started = time.monotonic()
        events: list[str] = []
        first: float | None = None
        async with client.stream(
            "POST",
            f"/api/sessions/{sid}/chat",
            json={"text": f"My knee hurts ({n})"},
            headers={**hdr, "X-Load-Turn": key},
        ) as r:
            async for line in r.aiter_lines():
                if line.startswith("event: "):
                    events.append(line[7:])
                    if line == "event: token" and first is None:
                        first = time.monotonic() - started
            status = r.status_code
        if first is not None:
            first_words.append(first)
        if status != 200 or "done" not in events or "error" in events:
            errors.append(f"{status} {events[-1:]}")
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
    first_words: list[float] = []
    peak: dict[str, Any] = {}

    # Over a real socket: the in-process ASGI transport would buffer each stream (_serve.py).
    limits = httpx.Limits(max_connections=users + 10, max_keepalive_connections=users + 10)
    async with (
        serve(with_turn(app)) as url,
        httpx.AsyncClient(base_url=url, timeout=120, limits=limits) as c,
    ):

        async def watch() -> None:
            while True:
                stats = (await c.get("/healthz")).json()["pool"]
                for k in ("pool_size", "requests_waiting"):
                    peak[k] = max(peak.get(k, 0), stats.get(k, 0))
                await asyncio.sleep(0.2)

        watcher = asyncio.create_task(watch())
        started = time.monotonic()
        ids = await asyncio.gather(
            *(patient(c, turns, latencies, errors, overheads, first_words) for _ in range(users))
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
                # Request sent -> first streamed word of the reply arrives (the scripted model
                # spends 70% of its time before the first word, like a real one).
                "first_word_s": {
                    "p50": round(statistics.median(first_words), 2) if first_words else None,
                    "p95": round(pct(first_words, 0.95), 2) if first_words else None,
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
