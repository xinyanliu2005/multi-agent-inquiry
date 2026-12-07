"""Run one graph turn in a background task and stream it to the client as SSE.

The graph runs in its own task, decoupled from the HTTP response: if the browser
disconnects mid-turn, the turn still finishes and is checkpointed, so a page refresh
shows the complete answer instead of a dangling user message.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from inquiry.graph.state import RunContext

log = logging.getLogger(__name__)

HEARTBEAT_S = 15.0
_SENTINEL = object()


def sse_event(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _drive(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    context: RunContext,
    queue: asyncio.Queue[Any],
    on_finish: Callable[[str | None, int, int | None], Awaitable[None]],
) -> None:
    agent: str | None = None
    started = time.monotonic()
    first_token_ms: int | None = None  # the first visible word: what the patient waits for
    try:
        async for mode, chunk in graph.astream(
            graph_input, config, context=context, stream_mode=["custom", "updates"]
        ):
            if mode == "custom":
                if first_token_ms is None and chunk.get("type") == "token" and chunk.get("text"):
                    first_token_ms = int((time.monotonic() - started) * 1000)
                await queue.put((chunk.get("type", "custom"), chunk))
                continue
            for node, update in chunk.items():
                if node == "__interrupt__":
                    await queue.put(("interrupt", [getattr(i, "value", i) for i in update]))
                elif isinstance(update, dict):
                    if update.get("route"):
                        await queue.put(("route", update["route"]))
                    agent = update.get("active_agent") or agent
        await queue.put(("done", {"agent": agent}))
        log.info(
            "turn done session=%s agent=%s ms=%d",
            context.session_id,
            agent,
            (time.monotonic() - started) * 1000,
        )
    except Exception as e:
        log.exception("turn failed session=%s", context.session_id)
        await queue.put(("error", {"message": "internal error", "type": type(e).__name__}))
    finally:
        try:
            await on_finish(agent, int((time.monotonic() - started) * 1000), first_token_ms)
        except Exception:
            log.exception("on_finish failed session=%s", context.session_id)
        await queue.put(_SENTINEL)


def start_turn(
    *,
    graph: Any,
    graph_input: Any,
    session_id: uuid.UUID,
    context: RunContext,
    recursion_limit: int,
    runs: set[asyncio.Task[None]],
    on_finish: Callable[[str | None, int, int | None], Awaitable[None]],
    checkpoint_id: str | None = None,
) -> AsyncGenerator[str]:
    queue: asyncio.Queue[Any] = asyncio.Queue()
    configurable = {"thread_id": str(session_id)}
    if checkpoint_id:  # regenerate: fork from this checkpoint instead of the thread's head
        configurable["checkpoint_id"] = checkpoint_id
    config = {"configurable": configurable, "recursion_limit": recursion_limit}
    task = asyncio.create_task(_drive(graph, graph_input, config, context, queue, on_finish))
    runs.add(task)
    task.add_done_callback(runs.discard)

    async def events() -> AsyncGenerator[str]:
        yield sse_event("start", {"session_id": str(session_id)})
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
            except TimeoutError:
                yield ": ping\n\n"  # keep proxies from closing an idle stream
                continue
            if item is _SENTINEL:
                return
            event, data = item
            yield sse_event(event, data)

    return events()
