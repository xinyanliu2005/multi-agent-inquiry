"""Chat turns, streamed as Server-Sent Events.

POST /api/sessions/{id}/chat     run one turn for a new patient message
POST /api/sessions/{id}/resume   answer a pending consent prompt (interrupt) and continue

SSE events: start, route, token, replace, tool, error, interrupt, done.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from inquiry.api.deps import AppDeps, Deps, User, rate_limited
from inquiry.api.routes.sessions import owned, thread
from inquiry.api.streaming import start_turn
from inquiry.db.turn_metrics import turn_numbers
from inquiry.graph.state import RunContext
from inquiry.llm.client import LLMError
from inquiry.llm.history import render_for_ui
from inquiry.memory.episodes import (
    get_episode,
    make_title,
    memory_enabled,
    needs_summary,
    save_episode,
    summarize,
)

log = logging.getLogger(__name__)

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
    deps: AppDeps,
    user: str,
    session_id: uuid.UUID,
    graph_input: Any,
    title: str | None,
    *,
    checkpoint_id: str | None = None,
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

    async def on_finish(agent: str | None, ms: int, first_token_ms: int | None) -> None:
        await deps.sessions.release_run(session_id, last_agent=agent, title_if_empty=title)
        if deps.metrics is not None:
            values = (await deps.graph.aget_state(thread(session_id))).values or {}
            numbers = turn_numbers(values.get("message_meta", []), deps.settings.fallback_models)
            numbers["first_token_ms"] = first_token_ms
            await deps.metrics.record(session_id, agent, ms, numbers)
        if getattr(deps.llm, "configured", False):
            task = asyncio.create_task(after_turn(deps, user, session_id))
            deps.runs.add(task)  # shutdown waits for it like a turn
            task.add_done_callback(deps.runs.discard)

    return _sse(
        start_turn(
            graph=deps.graph,
            graph_input=graph_input,
            session_id=session_id,
            context=context,
            recursion_limit=s.recursion_limit,
            runs=deps.runs,
            on_finish=on_finish,
            checkpoint_id=checkpoint_id,
        )
    )


@router.post("/{session_id}/chat", dependencies=[rate_limited("turns")])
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


@router.post("/{session_id}/resume", dependencies=[rate_limited("turns")])
async def resume(
    session_id: uuid.UUID, body: ResumeIn, deps: Deps, user: User
) -> StreamingResponse:
    await owned(deps, user, session_id)
    snapshot = await deps.graph.aget_state(thread(session_id))
    if not snapshot.interrupts:
        raise HTTPException(409, "nothing is waiting for confirmation")
    return await _run(deps, user, session_id, Command(resume=body.approved), None)


async def last_turn_start(graph: Any, session_id: uuid.UUID) -> str | None:
    """The checkpoint where the latest turn was about to be routed: `next` is the
    supervisor and the patient's message is staged (`pending_turn`; compose appends it
    after routing). Threads from before compose existed appended it first, so a newest
    message from the patient counts too. A handoff re-entry has neither. Checkpoint ids
    are time-ordered, so this is the current turn even after earlier regenerations left
    other branches behind."""
    async for snap in graph.aget_state_history(thread(session_id), limit=300):
        values = snap.values or {}
        meta = values.get("message_meta") or []
        staged = bool(values.get("pending_turn"))
        legacy = bool(meta) and meta[-1].get("kind") == "user"
        if tuple(snap.next) == ("supervisor",) and (staged or legacy):
            return snap.config["configurable"]["checkpoint_id"]
    return None


@router.post("/{session_id}/regenerate", dependencies=[rate_limited("turns")])
async def regenerate(session_id: uuid.UUID, deps: Deps, user: User) -> StreamingResponse:
    """Answer the latest message again. The run forks from just before routing, so the new
    reply replaces the old one in the conversation (the old branch stays in checkpoint
    history). Side effects of the old reply, such as a confirmed save, are not undone."""
    await owned(deps, user, session_id)
    checkpoint_id = await last_turn_start(deps.graph, session_id)
    if checkpoint_id is None:
        raise HTTPException(409, "there is no answer to regenerate yet")
    return await _run(deps, user, session_id, None, None, checkpoint_id=checkpoint_id)


SUMMARY_RETRY_S = 20.0  # background work: nobody waits, so give a busy model a moment


async def after_turn(deps: AppDeps, user: str, session_id: uuid.UUID) -> None:
    """Background, after the run lease is released: give this conversation a real title
    once it has a health topic and refresh its summary; then catch up one other recent
    conversation whose summary is missing or stale (e.g. the model was down when it
    ended). Light-model calls; a failure only costs the nicety. Emergency-only
    conversations make no model call at all."""
    try:
        remember = await memory_enabled(deps.store, user)
        await _housekeep(deps, user, session_id, with_title=True, summarize_too=remember)
        if not remember:
            return  # the patient turned conversation memory off: titles only
        for other in await deps.sessions.list_for_user(user, limit=6):
            if other.id != session_id and await _housekeep(deps, user, other.id):
                break
    except Exception:
        log.warning("after-turn housekeeping failed session=%s", session_id, exc_info=True)


async def _housekeep(
    deps: AppDeps,
    user: str,
    session_id: uuid.UUID,
    *,
    with_title: bool = False,
    summarize_too: bool = True,
) -> bool:
    """Title (optionally) and summary for one conversation. True if it wrote a summary."""
    values = (await deps.graph.aget_state(thread(session_id))).values or {}
    ui = render_for_ui(values.get("messages", []), values.get("message_meta", []))
    replies = {m.get("agent") for m in ui if m["role"] == "assistant"}
    if not replies or replies <= {"emergency"}:
        return False
    session = await deps.sessions.get(user, session_id)
    if session is None:
        return False
    title = session.title
    if with_title and title in (None, _title_from(ui[0]["text"])):  # default: not renamed
        new = await make_title(deps.llm, deps.settings, ui)
        if new and await deps.sessions.set_title_if(session_id, expected=title, title=new):
            title = new
    if not summarize_too or not needs_summary(
        len(ui), await get_episode(deps.store, user, str(session_id))
    ):
        return False
    try:
        episode = await summarize(deps.llm, deps.settings, ui)
    except LLMError as e:
        if e.kind not in ("unavailable", "quota"):
            raise
        await asyncio.sleep(SUMMARY_RETRY_S)
        episode = await summarize(deps.llm, deps.settings, ui)
    await save_episode(
        deps.store,
        user,
        str(session_id),
        episode,
        title=title,
        agent=values.get("active_agent"),
        message_count=len(ui),
    )
    return True
