from __future__ import annotations

import asyncio
import uuid

from conftest import FakeLLM, ctx, text_turn, turn_input
from inquiry.api.streaming import start_turn


async def test_turn_completes_even_if_client_disconnects(graph, fake_llm: FakeLLM):
    fake_llm.route("general").reply("general", text_turn("完整的回答"))
    sid = uuid.uuid4()
    finished: list[str | None] = []
    runs: set[asyncio.Task[None]] = set()

    async def on_finish(agent: str | None, ms: int, first_token_ms: int | None) -> None:
        finished.append(agent)

    events = start_turn(
        graph=graph,
        graph_input=turn_input("你好"),
        session_id=sid,
        context=ctx(session=str(sid)),
        recursion_limit=25,
        runs=runs,
        on_finish=on_finish,
    )
    first = await anext(events)
    assert first.startswith("event: start")
    await events.aclose()  # the browser went away

    await asyncio.wait(runs, timeout=5)
    assert finished == ["general"]  # lease released
    state = await graph.aget_state({"configurable": {"thread_id": str(sid)}})
    assert state.values["messages"][-1]["parts"][0]["text"] == "完整的回答"


async def test_sse_stream_has_ordered_events(graph, fake_llm: FakeLLM):
    fake_llm.route("general").reply("general", text_turn("您好"))
    sid = uuid.uuid4()

    async def on_finish(agent: str | None, ms: int, first_token_ms: int | None) -> None:
        return None

    events = start_turn(
        graph=graph,
        graph_input=turn_input("你好"),
        session_id=sid,
        context=ctx(session=str(sid)),
        recursion_limit=25,
        runs=set(),
        on_finish=on_finish,
    )
    names = [chunk.split("\n", 1)[0].removeprefix("event: ") async for chunk in events]
    assert names == ["start", "route", "token", "done"]
