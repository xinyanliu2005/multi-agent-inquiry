"""The patient's health record: what the AI care team knows about them, which they can
add to, edit, and remove. Facts confirmed in a conversation land here too.

GET    /api/me/record                all sections, in display order, with entries
POST   /api/me/record                add an entry {section, text} (one-value sections are replaced)
PATCH  /api/me/record/{entry_id}     edit an entry's text {text}
DELETE /api/me/record/{entry_id}     remove one entry
DELETE /api/me/record                remove everything
GET    /api/me/episodes              summaries of past conversations (deleting a
                                     conversation deletes its summary)
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from inquiry.api.deps import Deps, User
from inquiry.memory.episodes import recent_episodes
from inquiry.memory.long_term import (
    MAX_ENTRIES,
    MAX_TEXT,
    SECTION_LABELS,
    SECTIONS,
    SINGLE_VALUE,
    RecordFull,
    RecordSection,
    add_entry,
    clean_text,
    delete_entry,
    delete_record,
    list_entries,
    update_entry,
)

router = APIRouter(prefix="/api/me", tags=["health record"])


class EntryText(BaseModel):
    text: str = Field(max_length=MAX_TEXT)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = clean_text(v)
        if not v:
            raise ValueError("text must not be empty")
        return v


class NewEntry(EntryText):
    section: RecordSection


@router.get("/record")
async def get_record(deps: Deps, user: User) -> dict[str, Any]:
    entries = await list_entries(deps.store, user)
    return {
        "sections": [
            {
                "section": s,
                "label": SECTION_LABELS[s],
                "single": s in SINGLE_VALUE,
                "entries": [e.public() for e in entries if e.section == s],
            }
            for s in SECTIONS
        ],
        "count": len(entries),
        "max_entries": MAX_ENTRIES,
        "updated_at": max((e.updated_at for e in entries), default=None),
    }


@router.post("/record", status_code=201)
async def add(body: NewEntry, deps: Deps, user: User) -> dict[str, Any]:
    try:
        entry = await add_entry(deps.store, user, body.section, body.text, source="patient_entered")
    except RecordFull:
        raise HTTPException(409, f"Your health record is full ({MAX_ENTRIES} entries).") from None
    return entry.public()


@router.patch("/record/{entry_id}")
async def edit(entry_id: str, body: EntryText, deps: Deps, user: User) -> dict[str, Any]:
    entry = await update_entry(deps.store, user, entry_id, body.text)
    if entry is None:
        raise HTTPException(404, "entry not found")
    return entry.public()


@router.delete("/record/{entry_id}", status_code=204)
async def remove(entry_id: str, deps: Deps, user: User) -> Response:
    if not await delete_entry(deps.store, user, entry_id):
        raise HTTPException(404, "entry not found")
    return Response(status_code=204)


@router.delete("/record", status_code=204)
async def remove_all(deps: Deps, user: User) -> Response:
    await delete_record(deps.store, user)
    return Response(status_code=204)


@router.get("/episodes")
async def get_episodes(deps: Deps, user: User) -> list[dict[str, Any]]:
    episodes = await recent_episodes(deps.store, user, limit=50)
    keys = ("session_id", "title", "topic", "summary", "ended_at", "message_count")
    return [{k: e.get(k) for k in keys} for e in episodes]
