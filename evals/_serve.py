"""Run the app on a real local port for the evals that time streaming.

httpx's in-process `ASGITransport` buffers the whole response before returning it, so an SSE
"first word" measured through it is really the end of the reply. Timing has to go through
Uvicorn and a socket, like a browser does.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn


@asynccontextmanager
async def serve(app: Any) -> AsyncIterator[str]:
    """Start Uvicorn (lifespan included) on a free port; yield its base URL."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():  # failed to start: surface the error
            await task
        await asyncio.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task
