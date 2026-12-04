"""Quota-aware cooldowns: a 429 says whether a quota is per day, its limit, and when it
resets; the client rests that model until then and reports it (2026-11-29)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from inquiry.db.turn_metrics import turn_numbers
from inquiry.llm.client import GeminiClient, quota_of

DAILY_429 = {
    "error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "message": "You exceeded your current quota",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaMetric": "generativelanguage.googleapis.com/"
                        "generate_content_free_tier_requests",
                        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        "quotaDimensions": {"model": "gemini-3.6-flash", "location": "global"},
                        "quotaValue": "20",
                    }
                ],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "69063s"},
        ],
    }
}
MINUTE_429 = {
    "error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "message": "per minute",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                        "quotaValue": "10",
                    }
                ],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"},
        ],
    }
}


class Recorder:
    def __init__(self) -> None:
        self.requests: list[str] = []
        self.limits: list[tuple[str, bool, int | None, float | None]] = []

    def request(self, model: str) -> None:
        self.requests.append(model)

    def limited(
        self, model: str, *, per_day: bool, limit: int | None, retry_after_s: float | None
    ) -> None:
        self.limits.append((model, per_day, limit, retry_after_s))


def client(body: dict[str, Any]) -> tuple[GeminiClient, Recorder]:
    def handle(request: httpx.Request) -> httpx.Response:
        if "gemini-3.8-flash" in str(request.url):
            return httpx.Response(429, json=body)
        reply = {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        data = f"data: {json.dumps({'candidates': [reply]})}\r\n\r\n"
        return httpx.Response(
            200, content=data.encode(), headers={"content-type": "text/event-stream"}
        )

    c = GeminiClient(
        api_key="k",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        retry_attempts=1,
        fallback_models=["gemini-3.5-flash-lite"],
    )
    rec = Recorder()
    c.attach_usage(rec)
    return c, rec


async def turn(c: GeminiClient):
    return await c.stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )


def test_the_429_details_are_read():
    class E(Exception):
        details = DAILY_429

    assert quota_of(E()) == (69063.0, True, 20)

    class M(Exception):
        details = MINUTE_429

    assert quota_of(M()) == (17.0, False, 10)
    assert quota_of(ValueError()) == (None, False, None)


async def test_a_spent_daily_quota_rests_the_model_until_it_resets():
    c, rec = client(DAILY_429)
    assert (await turn(c)).model == "gemini-3.5-flash-lite"
    rest = c._cooldown_until["gemini-3.8-flash"] - time.monotonic()
    assert 69000 < rest <= 69063  # until the reset, not the old 10 minutes
    assert rec.requests == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert rec.limits == [("gemini-3.8-flash", True, 20, 69063.0)]
    assert c.chain("gemini-3.8-flash")[0] == "gemini-3.5-flash-lite"


async def test_a_per_minute_limit_recovers_in_seconds():
    c, rec = client(MINUTE_429)
    await turn(c)
    rest = c._cooldown_until["gemini-3.8-flash"] - time.monotonic()
    assert 10 < rest <= 17
    assert rec.limits == [("gemini-3.8-flash", False, 10, 17.0)]


def test_another_workers_exhausted_model_is_skipped_here_too():
    c = GeminiClient(api_key="k", fallback_models=["gemini-3.5-flash-lite"])
    c.mark_exhausted("gemini-3.8-flash", datetime.now(UTC) + timedelta(hours=3))
    c.mark_exhausted("gemini-3.5-flash-lite", datetime.now(UTC) - timedelta(minutes=1))  # past
    assert c.chain("gemini-3.8-flash") == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_turn_numbers_sum_this_turns_calls_only():
    meta = [
        {"kind": "user"},
        {"kind": "model", "usage": {"prompt": 999, "out": 9, "model": "old"}},
        {"kind": "user"},
        {
            "kind": "model",
            "usage": {
                "prompt": 2000,
                "cached": 500,
                "out": 40,
                "thoughts": 300,
                "model": "gemini-3.8-flash",
            },
        },
        {"kind": "tool"},
        {
            "kind": "model",
            "usage": {
                "prompt": 2300,
                "out": 120,
                "thoughts": 200,
                "model": "gemini-3.5-flash-lite",
            },
        },
    ]
    n = turn_numbers(meta, ["gemini-3.5-flash-lite"])
    assert n == {
        "calls": 2,
        "model": "gemini-3.5-flash-lite",
        "prompt_tokens": 4300,
        "cached_tokens": 500,
        "output_tokens": 160,
        "thinking_tokens": 500,
        "fallback": True,
    }


async def test_a_model_at_its_learned_per_minute_limit_goes_to_the_back():
    c, _ = client(MINUTE_429)
    await turn(c)  # learns 10/min for gemini-3.8-flash and cools it for 17 s
    c._cooldown_until.clear()  # the cooldown is over...
    assert c.chain("gemini-3.8-flash")[0] == "gemini-3.8-flash"  # 1 sent, limit 10
    now = time.monotonic()
    c._sent["gemini-3.8-flash"].extend([now] * 9)  # ...but 10 sent this minute
    assert c.chain("gemini-3.8-flash") == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    c._sent["gemini-3.8-flash"].clear()
    c._sent["gemini-3.8-flash"].extend([now - 61] * 10)  # a minute ago: available again
    assert c.chain("gemini-3.8-flash")[0] == "gemini-3.8-flash"
