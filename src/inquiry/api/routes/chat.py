"""POST /api/sessions/{id}/chat: run one turn, streamed as Server-Sent Events.

SSE events: start, route, token, replace, tool, error, interrupt, done.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from inquiry.api.deps import Deps, User
from inquiry.api.routes.sessions import owned, thread
from inquiry.api.streaming import start_turn
from inquiry.graph.state import RunContext

router = APIRouter(prefix="/api/sessions", tags=["chat"])


class ChatIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    attachments: list[uuid.UUID] = Field(default_factory=list, max_length=5)


def _title_from(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 20 else text[:19] + "…"


@router.post("/{session_id}/chat")
async def chat(session_id: uuid.UUID, body: ChatIn, deps: Deps, user: User) -> StreamingResponse:
    session = await owned(deps, user, session_id)
    if session.status != "active":
        raise HTTPException(409, "session is archived")
    snapshot = await deps.graph.aget_state(thread(session_id))
    if snapshot.interrupts:
        raise HTTPException(409, "a confirmation is pending; answer it first")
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
        await deps.sessions.release_run(
            session_id, last_agent=agent, title_if_empty=_title_from(body.text)
        )

    events = start_turn(
        graph=deps.graph,
        graph_input={
            "turn_input": {"text": body.text, "attachments": [str(a) for a in body.attachments]}
        },
        session_id=session_id,
        context=context,
        recursion_limit=s.recursion_limit,
        runs=deps.runs,
        on_finish=on_finish,
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
