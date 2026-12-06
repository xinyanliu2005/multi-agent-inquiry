"""Time to the first visible word, per AI role, on live turns (needs GEMINI_API_KEY and the db).

    uv run python evals/run_first_word.py [--rounds 2] [--delay 3]

Each prompt starts a new conversation through the real API, graph and Gemini, served by
Uvicorn on a local port (an in-process transport would buffer the stream; see _serve.py).
For each turn it prints when the route was decided, when the first word arrived and when the
reply finished, as the browser sees them, and the server's own `first_token_ms` from
`turn_metrics`. The test user is deleted afterwards. About two model calls per prompt.
Synthetic prompts only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import defaultdict

import httpx

from _serve import serve
from inquiry.api.main import create_app
from inquiry.config import get_settings

USER = "eval-first-word"
PROMPTS: list[tuple[str, str]] = [
    ("general", "Hi! What can you help me with?"),
    ("knowledge", "What causes migraines?"),
    ("inquiry", "I've had a sore throat for two days"),
    ("nutrition", "Plan my meals for tomorrow"),
]


async def one_turn(c: httpx.AsyncClient, agent: str, text: str) -> dict:
    hdr = {"X-User-Id": USER}
    sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
    body: dict = {"text": text}
    if agent == "nutrition":  # the "Plan tomorrow" button names the Coach
        body["agent"] = "nutrition"
    started = time.perf_counter()
    out: dict = {"session": sid, "agent": agent, "route": None, "first": None}
    async with c.stream("POST", f"/api/sessions/{sid}/chat", json=body, headers=hdr) as r:
        event = ""
        async for line in r.aiter_lines():
            now = time.perf_counter() - started
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                if event == "route" and out["route"] is None:
                    out["route"] = now
                    out["agent"] = json.loads(line[6:]).get("agent") or agent
                elif event == "token" and out["first"] is None:
                    out["first"] = now
                elif event == "error":
                    out["error"] = line[6:]
    out["done"] = time.perf_counter() - started
    return out


async def main(args: argparse.Namespace) -> None:
    settings = get_settings().model_copy(update={"auth_mode": "dev"})
    app = create_app(settings)
    turns: list[dict] = []
    async with serve(app) as url, httpx.AsyncClient(base_url=url, timeout=180) as c:
        for _ in range(args.rounds):
            for agent, text in PROMPTS:
                t = await one_turn(c, agent, text)
                turns.append(t)
                fmt = lambda v: f"{v:5.1f}s" if v is not None else "   - "  # noqa: E731
                print(
                    f"{t['agent']:9s} routed {fmt(t['route'])}  first word {fmt(t['first'])}  "
                    f"done {fmt(t['done'])}" + (f"  ERROR {t['error']}" if "error" in t else "")
                )
                await asyncio.sleep(args.delay)
        runs = app.state.deps.runs
        if runs:
            await asyncio.wait(set(runs), timeout=60)
        async with app.state.deps.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT session_id::text AS sid, first_token_ms, ms FROM turn_metrics "
                    "WHERE session_id = ANY(%s::uuid[])",
                    ([t["session"] for t in turns],),
                )
            ).fetchall()
        server = {r["sid"]: r for r in rows}
        bye = {"confirm": "DELETE"}
        await c.request("DELETE", "/api/me", headers={"X-User-Id": USER}, json=bye)

    by_agent: dict[str, list[dict]] = defaultdict(list)
    for t in turns:
        by_agent[t["agent"]].append(t)
    print("\nmedians per role (browser view; server first_token_ms in brackets)")
    for agent, ts in by_agent.items():

        def med(k: str, ts: list[dict] = ts) -> float:
            return statistics.median(x[k] for x in ts if x[k] is not None)

        srv = [server[x["session"]]["first_token_ms"] for x in ts if x["session"] in server]
        srv = [v for v in srv if v is not None]
        srv_s = f"[{statistics.median(srv) / 1000:.1f}s]" if srv else "[-]"
        print(
            f"  {agent:9s} routed {med('route'):.1f}s  first word {med('first'):.1f}s {srv_s}  "
            f"done {med('done'):.1f}s  (n={len(ts)})"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--delay", type=float, default=3.0, help="seconds between turns")
    asyncio.run(main(p.parse_args()))
