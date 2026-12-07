"""Rating replies, the doctor summary, and the answer-quality page.

POST   /api/sessions/{id}/feedback          {key, rating: up|down, reason?, comment?}
DELETE /api/sessions/{id}/feedback/{key}
POST   /api/sessions/{id}/visit-summary     -> {summary, html, generated_at}
GET    /api/me                              -> {user_id, is_admin}
GET    /api/admin/quality?days=             (admins only)
GET    /api/admin/performance?days=         (admins only) latency, calls, tokens, model quota
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from inquiry.api.deps import AppDeps, Deps, User, Who, is_admin, rate_limited
from inquiry.api.routes.sessions import owned, thread
from inquiry.llm.client import LLMError
from inquiry.llm.history import render_for_ui, with_keys
from inquiry.memory.long_term import clean_text
from inquiry.visit_summary import make_summary, render_html

log = logging.getLogger(__name__)
router = APIRouter(tags=["feedback"])


class FeedbackIn(BaseModel):
    key: str = Field(min_length=8, max_length=32)
    rating: Literal["up", "down"]
    reason: Literal["", "wrong", "unsafe", "unclear", "not_relevant", "other"] = ""
    comment: str = Field(default="", max_length=500)


async def keyed_messages(deps: AppDeps, session_id: uuid.UUID) -> list[dict[str, Any]]:
    values = (await deps.graph.aget_state(thread(session_id))).values or {}
    return with_keys(render_for_ui(values.get("messages", []), values.get("message_meta", [])))


def _repo(deps: AppDeps) -> Any:
    if deps.feedback is None:
        raise HTTPException(503, "feedback is not available")
    return deps.feedback


@router.post("/api/sessions/{session_id}/feedback")
async def rate(session_id: uuid.UUID, body: FeedbackIn, deps: Deps, user: User) -> dict[str, Any]:
    await owned(deps, user, session_id)
    reply = next(
        (m for m in await keyed_messages(deps, session_id) if m.get("key") == body.key), None
    )
    if reply is None:
        raise HTTPException(404, "that reply is not in this conversation")
    await _repo(deps).upsert(
        user_id=user,
        session_id=session_id,
        message_key=body.key,
        agent=reply.get("agent"),
        rating=1 if body.rating == "up" else -1,
        reason=body.reason if body.rating == "down" else "",
        comment=clean_text(body.comment) if body.rating == "down" else "",
        excerpt=reply["text"][:600],
    )
    return {"key": body.key, "rating": body.rating}


@router.delete("/api/sessions/{session_id}/feedback/{key}", status_code=204)
async def unrate(session_id: uuid.UUID, key: str, deps: Deps, user: User) -> Response:
    await owned(deps, user, session_id)
    if not await _repo(deps).delete(user, session_id, key):
        raise HTTPException(404, "no rating for that reply")
    return Response(status_code=204)


@router.post("/api/sessions/{session_id}/visit-summary", dependencies=[rate_limited("turns")])
async def visit_summary(session_id: uuid.UUID, deps: Deps, user: User) -> dict[str, Any]:
    await owned(deps, user, session_id)
    ui = await keyed_messages(deps, session_id)
    if len(ui) < 2:
        raise HTTPException(
            409, "Talk with your care team first; there's nothing to summarize yet."
        )
    docs = await deps.documents.list_for_user(user, session_id)
    ready = [str(d.id) for d in docs if d.status == "ready"]
    try:
        summary = await make_summary(deps.llm, deps.settings, deps.store, user, ui, ready)
    except LLMError as e:
        log.warning("visit summary failed kind=%s detail=%s", e.kind, e.detail)
        raise HTTPException(
            503, "Couldn't prepare the summary right now. Please try again in a minute."
        ) from None
    now = datetime.now(UTC)
    return {
        "summary": summary.model_dump(),
        "html": render_html(summary, generated=now),
        "generated_at": now.isoformat(),
    }


@router.get("/api/me")
async def me(deps: Deps, who: Who) -> dict[str, Any]:
    return {"user_id": who.user_id, "is_admin": is_admin(deps.settings, who)}


@router.get("/api/admin/quality")
async def quality(
    deps: Deps, who: Who, days: int = Query(default=30, ge=1, le=365)
) -> dict[str, Any]:
    if not is_admin(deps.settings, who):
        raise HTTPException(403, "admins only")
    return await _repo(deps).quality(days)


@router.get("/api/admin/performance")
async def performance(
    deps: Deps, who: Who, days: int = Query(default=7, ge=1, le=365)
) -> dict[str, Any]:
    """Per AI role: turns, p50/p95 latency, model calls, prompt/thinking/output tokens,
    the cached share of prompt tokens, how often a fallback model answered; per model:
    turns and latency; and today's requests per model against its learned daily quota."""
    if not is_admin(deps.settings, who):
        raise HTTPException(403, "admins only")
    out: dict[str, Any] = {"days": days, "by_agent": [], "by_model": [], "quota_today": []}
    if deps.metrics is not None:
        out |= await deps.metrics.performance(days)
    if deps.model_usage is not None:
        out["quota_today"] = await deps.model_usage.today()
    return out
