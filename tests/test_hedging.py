"""Hedged requests: a backup model starts alongside a slow one, and the first to start
answering wins (2026-11-28). The real SDK over httpx.MockTransport, with streams whose
first chunk arrives after a chosen delay."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from inquiry.graph.supervisor import RouteDecision
from inquiry.llm.client import HEDGE_FLOOR_S, SLOW_COOLDOWN_S, GeminiClient


def chunk(text: str, *, last: bool = False) -> bytes:
    cand: dict[str, Any] = {"content": {"role": "model", "parts": [{"text": text}]}}
    if last:
        cand["finishReason"] = "STOP"
    return f"data: {json.dumps({'candidates': [cand]})}\r\n\r\n".encode()


class Delayed(httpx.AsyncByteStream):
    """An SSE stream (or a JSON body) that starts after `delay` seconds."""

    def __init__(self, delay: float, body: list[bytes]) -> None:
        self.delay, self.body = delay, body

    async def __aiter__(self):
        await asyncio.sleep(self.delay)
        for piece in self.body:
            yield piece


def model_of(request: httpx.Request) -> str:
    return str(request.url).split("/models/")[1].split(":")[0]


def client(delays: dict[str, float], seen: list[str], **kw: Any) -> GeminiClient:
    def handle(request: httpx.Request) -> httpx.Response:
        model = model_of(request)
        seen.append(model)
        delay = delays[model]
        if ":streamGenerateContent" in str(request.url):
            body = [chunk(f"{model} part 1 "), chunk(f"{model} part 2", last=True)]
            headers = {"content-type": "text/event-stream"}
        else:
            route = json.dumps({"agent": "inquiry", "risk_level": "low", "reason": model})
            reply = {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": route}]},
                        "finishReason": "STOP",
                    }
                ]
            }
            body, headers = [json.dumps(reply).encode()], {"content-type": "application/json"}
        return httpx.Response(200, stream=Delayed(delay, body), headers=headers)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    options: dict[str, Any] = {"hedge_after_s": 0.2, "first_chunk_timeout_s": 5.0, **kw}
    return GeminiClient(
        api_key="k",
        http_client=http,
        retry_attempts=1,
        fallback_models=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        **options,
    )


async def stream(c: GeminiClient, shown: list[str]):
    return await c.stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=shown.append,
    )


async def test_a_queued_model_is_raced_and_the_backup_answers_quickly():
    seen: list[str] = []
    shown: list[str] = []
    c = client({"gemini-3.8-flash": 30.0, "gemini-3.5-flash-lite": 0.05}, seen)
    started = time.perf_counter()
    turn = await asyncio.wait_for(stream(c, shown), timeout=5)
    elapsed = time.perf_counter() - started
    assert turn.model == "gemini-3.5-flash-lite"
    assert elapsed < 1.0  # hedge at 0.2 s + backup 0.05 s, not the 5 s first-chunk deadline
    assert "".join(shown) == "gemini-3.5-flash-lite part 1 gemini-3.5-flash-lite part 2"
    assert seen == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    # The slow loser goes to the back of the chain for a while: no race next turn.
    assert c.chain("gemini-3.8-flash")[0] == "gemini-3.5-flash-lite"
    assert c._cooldown_until["gemini-3.8-flash"] - time.monotonic() > SLOW_COOLDOWN_S - 5


async def test_a_model_that_starts_in_time_is_not_raced():
    seen: list[str] = []
    c = client({"gemini-3.8-flash": 0.05, "gemini-3.5-flash-lite": 0.05}, seen)
    turn = await stream(c, [])
    assert turn.model == "gemini-3.8-flash" and seen == ["gemini-3.8-flash"]


async def test_when_both_start_only_the_first_streams_text():
    """The primary is raced at 0.2 s but starts at 0.3 s, before the backup (0.2 + 0.3 s):
    the primary wins, and the backup never shows a word."""
    seen: list[str] = []
    shown: list[str] = []
    c = client({"gemini-3.8-flash": 0.3, "gemini-3.5-flash-lite": 0.3}, seen)
    turn = await stream(c, shown)
    assert turn.model == "gemini-3.8-flash"
    assert seen == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]  # raced...
    assert all(t.startswith("gemini-3.8-flash") for t in shown)  # ...but one voice
    assert c.chain("gemini-3.8-flash")[-1] == "gemini-3.5-flash-lite"  # the loser cools


async def test_non_streamed_calls_are_raced_on_the_whole_reply():
    seen: list[str] = []
    c = client({"gemini-3.5-flash-lite": 30.0, "gemini-3.1-flash-lite": 0.05}, seen)
    started = time.perf_counter()
    decision = await asyncio.wait_for(
        c.generate_json(
            label="supervisor",
            model="gemini-3.5-flash-lite",
            system="s",
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            schema=RouteDecision,
            thinking="low",
        ),
        timeout=5,
    )
    assert decision.reason == "gemini-3.1-flash-lite"
    assert time.perf_counter() - started < 1.0


async def test_hedging_can_be_switched_off():
    seen: list[str] = []
    c = client(
        {"gemini-3.8-flash": 30.0, "gemini-3.5-flash-lite": 0.05},
        seen,
        hedge_after_s=0,
        first_chunk_timeout_s=0.6,
    )
    started = time.perf_counter()
    turn = await asyncio.wait_for(stream(c, []), timeout=5)
    assert turn.model == "gemini-3.5-flash-lite"
    assert time.perf_counter() - started >= 0.6  # waited out the first-chunk deadline


def test_the_delay_is_learned_per_model_and_kind():
    c = GeminiClient(api_key="k", hedge_after_s=8.0, first_chunk_timeout_s=30.0)
    assert c.hedge_delay("gemini-3.8-flash", "stream") == 8.0  # no data: the default
    for s in (4.0, 5.0, 5.5, 6.0, 7.0, 6.5, 5.0, 4.5, 6.0, 8.0):
        c._record_start("gemini-3.8-flash", "stream", s)
    learned = c.hedge_delay("gemini-3.8-flash", "stream")
    assert 8.0 < learned < 11.0  # 1.25 x the 90th percentile (~7.9 s)
    assert c.hedge_delay("gemini-3.8-flash", "call") == 8.0  # separate per kind
    for _ in range(5):
        c._record_start("gemini-3.5-flash-lite", "call", 0.4)
    assert c.hedge_delay("gemini-3.5-flash-lite", "call") == HEDGE_FLOOR_S  # floor
    for _ in range(10):
        c._record_start("slow", "stream", 60.0)
    assert c.hedge_delay("slow", "stream") == 30.0  # capped at the first-chunk deadline


@pytest.mark.parametrize("hedge_after_s", [0.2, 0])
async def test_a_fast_503_still_falls_back_at_once(hedge_after_s: float):
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(model_of(request))
        if model_of(request) == "gemini-3.8-flash":
            return httpx.Response(
                503,
                json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}},
            )
        return httpx.Response(
            200,
            stream=Delayed(0, [chunk("ok", last=True)]),
            headers={"content-type": "text/event-stream"},
        )

    c = GeminiClient(
        api_key="k",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        retry_attempts=1,
        fallback_models=["gemini-3.5-flash-lite"],
        hedge_after_s=hedge_after_s,
    )
    started = time.perf_counter()
    turn = await stream(c, [])
    assert turn.model == "gemini-3.5-flash-lite" and time.perf_counter() - started < 0.5
    assert seen == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
