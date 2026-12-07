"""Session management: create, list, read (rendered), rename/archive, delete, history."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from inquiry.api.deps import AppDeps, Deps, User
from inquiry.db.sessions import Session
from inquiry.documents.pipeline import delete_document_everywhere
from inquiry.llm.history import render_for_ui, with_keys
from inquiry.memory.episodes import delete_episode

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class SessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=100)


class SessionPatch(BaseModel):
    title: str | None = Field(default=None, max_length=100)
    status: Literal["active", "archived"] | None = None


def thread(session_id: uuid.UUID) -> dict[str, Any]:
    return {"configurable": {"thread_id": str(session_id)}}


async def owned(deps: Deps, user: str, session_id: uuid.UUID) -> Session:
    """Ownership check before touching the graph (404, not 403, to avoid id probing)."""
    session = await deps.sessions.get(user, session_id)
    if session is None:
        raise HTTPException(404, "session not found")
    return session


@router.post("", status_code=201)
async def create_session(body: SessionCreate, deps: Deps, user: User) -> Session:
    return await deps.sessions.create(user, body.title)


@router.get("")
async def list_sessions(deps: Deps, user: User) -> list[Session]:
    return await deps.sessions.list_for_user(user)


@router.get("/{session_id}")
async def get_session(session_id: uuid.UUID, deps: Deps, user: User) -> dict[str, Any]:
    session = await owned(deps, user, session_id)
    snapshot = await deps.graph.aget_state(thread(session_id))
    values = snapshot.values or {}
    messages = with_keys(render_for_ui(values.get("messages", []), values.get("message_meta", [])))
    ratings = await deps.feedback.for_session(user, session_id) if deps.feedback else {}
    for m in messages:
        if m.get("key") in ratings:
            m["rating"] = "up" if ratings[m["key"]] > 0 else "down"
    return {
        "session": session.model_dump(mode="json"),
        "messages": messages,
        "pending_interrupts": [i.value for i in snapshot.interrupts],
    }


@router.patch("/{session_id}")
async def patch_session(
    session_id: uuid.UUID, body: SessionPatch, deps: Deps, user: User
) -> Session:
    session = await deps.sessions.update(user, session_id, title=body.title, status=body.status)
    if session is None:
        raise HTTPException(404, "session not found")
    return session


async def delete_conversation(deps: AppDeps, user: str, session_id: uuid.UUID) -> int:
    """Documents first (their Files API uploads and stored extractions), then checkpoints,
    the summary, and the row (documents and ratings cascade). Each step is retry-safe.
    Returns how many documents were removed."""
    docs = await deps.documents.list_for_user(user, session_id)
    for doc in docs:
        await delete_document_everywhere(doc, user_id=user, store=deps.store, llm=deps.llm)
    await deps.checkpointer.adelete_thread(str(session_id))
    await delete_episode(deps.store, user, str(session_id))
    await deps.sessions.delete(user, session_id)
    return len(docs)


@router.delete("/{session_id}", status_code=204)
async def delete_session(session_id: uuid.UUID, deps: Deps, user: User) -> Response:
    await owned(deps, user, session_id)
    await delete_conversation(deps, user, session_id)
    return Response(status_code=204)


@router.get("/{session_id}/checkpoints")
async def list_checkpoints(session_id: uuid.UUID, deps: Deps, user: User) -> list[dict[str, Any]]:
    await owned(deps, user, session_id)
    out: list[dict[str, Any]] = []
    async for snap in deps.graph.aget_state_history(thread(session_id), limit=100):
        meta = snap.metadata or {}
        out.append(
            {
                "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
                "step": meta.get("step"),
                "source": meta.get("source"),
                "next": list(snap.next),
                "created_at": snap.created_at,
                "messages": len((snap.values or {}).get("messages", [])),
            }
        )
    return out
