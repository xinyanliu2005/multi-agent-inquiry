"""Download or delete everything the app keeps about the patient.

GET    /api/me/export   one JSON file: conversations (as shown in the app), documents (with a
                        download link per PDF), ratings, and every long-term store item under
                        ("patients", user_id, ...), namespace by namespace
DELETE /api/me          {confirm: "DELETE"}: conversations (checkpoints, summaries, ratings),
                        documents (PDF bytes, Files API uploads, extractions), and every store
                        namespace. 409 while a reply is still being written.

The store dump walks namespaces by prefix, so a namespace added later is exported and
deleted without touching this file. Kept on purpose: `rate_limits` rows (an opaque user id,
a bucket and a count, no health data, swept after 2 days; deleting them would let anyone
reset their limits) and the sign-in account at the identity provider (Auth0), which the
patient manages there. Model provider copies follow the provider's retention (on the free
tier Google may keep prompts; see CLAUDE.md).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from inquiry.api.deps import AppDeps, Deps, User
from inquiry.api.routes.documents import public as public_document
from inquiry.api.routes.sessions import delete_conversation, thread
from inquiry.documents.pipeline import delete_document_everywhere
from inquiry.llm.history import render_for_ui

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/me", tags=["your data"])
PAGE = 500
LEASE_S = 120


class DeleteIn(BaseModel):
    confirm: Literal["DELETE"]


async def _namespaces(deps: AppDeps, user: str) -> list[tuple[str, ...]]:
    found: list[tuple[str, ...]] = []
    while batch := await deps.store.alist_namespaces(
        prefix=("patients", user), limit=100, offset=len(found)
    ):
        found += batch
        if len(batch) < 100:
            break
    return found


async def _items(deps: AppDeps, ns: tuple[str, ...]) -> list[Any]:
    out: list[Any] = []
    while batch := await deps.store.asearch(ns, limit=PAGE, offset=len(out)):
        out += batch
        if len(batch) < PAGE:
            break
    return out


@router.get("/export")
async def export(deps: Deps, user: User) -> Response:
    conversations = []
    for s in await deps.sessions.list_for_user(user, limit=100_000):
        snap = await deps.graph.aget_state(thread(s.id))
        values = snap.values or {}
        conversations.append(
            {
                **s.model_dump(mode="json", exclude={"user_id", "running_until"}),
                "messages": render_for_ui(
                    values.get("messages", []), values.get("message_meta", [])
                ),
            }
        )
    documents = await deps.documents.list_for_user(user, limit=100_000)
    store: dict[str, list[dict[str, Any]]] = {}
    for ns in await _namespaces(deps, user):
        store["/".join(ns[2:])] = [
            {
                "key": i.key,
                "value": i.value,
                "created_at": i.created_at.isoformat(),
                "updated_at": i.updated_at.isoformat(),
            }
            for i in await _items(deps, ns)
        ]
    bundle = {
        "format": "multi-agent-inquiry/export-v1",
        "exported_at": datetime.now(UTC).isoformat(),
        "user_id": user,
        "conversations": conversations,
        "documents": [
            {**public_document(d), "download": f"/api/documents/{d.id}/file"} for d in documents
        ],
        "ratings": await deps.feedback.for_user(user) if deps.feedback else [],
        "records": store,
    }
    log.info(
        "export conversations=%d documents=%d namespaces=%d",
        len(conversations),
        len(documents),
        len(store),
    )
    day = datetime.now(UTC).date().isoformat()
    return Response(
        json.dumps(bundle, ensure_ascii=False, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="my-health-data-{day}.json"'},
    )


@router.delete("")
async def delete_everything(body: DeleteIn, deps: Deps, user: User) -> dict[str, Any]:
    sessions = await deps.sessions.list_for_user(user, limit=100_000)
    taken: list[uuid.UUID] = []
    for s in sessions:  # no reply may be mid-write while its thread is deleted
        if not await deps.sessions.acquire_run(user, s.id, LEASE_S):
            for sid in taken:
                await deps.sessions.release_run(sid, last_agent=None, title_if_empty=None)
            raise HTTPException(409, "A reply is still being written. Try again in a minute.")
        taken.append(s.id)
    documents = 0
    for s in sessions:
        documents += await delete_conversation(deps, user, s.id)
    while batch := await deps.documents.list_for_user(user):  # reports not tied to a chat
        for doc in batch:
            await delete_document_everywhere(doc, user_id=user, store=deps.store, llm=deps.llm)
            await deps.documents.delete(user, doc.id)
            documents += 1
    items = 0
    for ns in await _namespaces(deps, user):
        while batch := await deps.store.asearch(ns, limit=PAGE):
            for item in batch:
                await deps.store.adelete(ns, item.key)
            items += len(batch)
    log.info(
        "account data deleted conversations=%d documents=%d items=%d",
        len(sessions),
        documents,
        items,
    )
    return {"conversations": len(sessions), "documents": documents, "records": items}
