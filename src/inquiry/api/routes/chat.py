"""Chat turns, streamed as Server-Sent Events.

POST /api/sessions/{id}/chat     run one turn for a new patient message
POST /api/sessions/{id}/resume   answer a pending consent prompt (interrupt) and continue

SSE events: start, route, token, replace, tool, error, interrupt, done.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from inquiry.api.deps import AppDeps, Deps, User
from inquiry.api.routes.sessions import owned, thread
from inquiry.api.streaming import start_turn
from inquiry.graph.state import RunContext

router = APIRouter(prefix="/api/sessions", tags=["chat"])


class ChatIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    attachments: list[uuid.UUID] = Field(default_factory=list, max_length=5)
    # Ask for a specialist directly (red flags still run first).
    agent: Literal["inquiry", "knowledge", "report", "nutrition", "general"] | None = None


class ResumeIn(BaseModel):
    approved: bool


def _title_from(text: str, limit: int = 40) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _sse(events: AsyncGenerator[str]) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _run(
    deps: AppDeps, user: str, session_id: uuid.UUID, graph_input: Any, title: str | None
) -> StreamingResponse:
    if not await deps.sessions.acquire_run(user, session_id, deps.settings.run_lease_s):
        raise HTTPException(409, "a turn is already running for this session")
    s = deps.settings
    context = RunContext(
        user_id=user,
        session_id=str(session_id),
        locale=s.locale,
        emergency_number=s.emergency_number,
        crisis_hotline=s.crisis_hotline,
    )

    async def on_finish(agent: str | None) -> None:
        await deps.sessions.release_run(session_id, last_agent=agent, title_if_empty=title)

    return _sse(
        start_turn(
            graph=deps.graph,
            graph_input=graph_input,
            session_id=session_id,
            context=context,
            recursion_limit=s.recursion_limit,
            runs=deps.runs,
            on_finish=on_finish,
        )
    )


@router.post("/{session_id}/chat")
async def chat(session_id: uuid.UUID, body: ChatIn, deps: Deps, user: User) -> StreamingResponse:
    session = await owned(deps, user, session_id)
    if session.status != "active":
        raise HTTPException(409, "session is archived")
    snapshot = await deps.graph.aget_state(thread(session_id))
    if snapshot.interrupts:
        raise HTTPException(409, "a confirmation is pending; answer it first")
    attachments = []
    for doc_id in dict.fromkeys(body.attachments):  # dedupe, keep order
        doc = await deps.documents.get(user, doc_id)
        if doc is None:
            raise HTTPException(404, "attached document not found")
        if doc.status != "ready":
            raise HTTPException(409, f"'{doc.filename}' is not ready yet (status: {doc.status})")
        attachments.append({"id": str(doc.id), "filename": doc.filename, "pages": doc.pages or 0})
    graph_input = {
        "turn_input": {"text": body.text, "attachments": attachments, "agent": body.agent}
    }
    return await _run(deps, user, session_id, graph_input, _title_from(body.text))


@router.post("/{session_id}/resume")
async def resume(
    session_id: uuid.UUID, body: ResumeIn, deps: Deps, user: User
) -> StreamingResponse:
    await owned(deps, user, session_id)
    snapshot = await deps.graph.aget_state(thread(session_id))
    if not snapshot.interrupts:
        raise HTTPException(409, "nothing is waiting for confirmation")
    return await _run(deps, user, session_id, Command(resume=body.approved), None)
