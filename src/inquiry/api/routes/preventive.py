"""Preventive care checklist (MyHealthfinder, HHS).

GET /api/me/preventive                 {profile, done, recommendations | null, error?}
PUT /api/me/preventive/profile         {age, sex, pregnant, sexually_active, tobacco_use}
PUT /api/me/preventive/items/{item_id} {done, on?, note?}: tick or untick an item
DELETE /api/me/preventive              the profile and every tick
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from inquiry.api.deps import Deps, User
from inquiry.memory.long_term import clean_text
from inquiry.preventive import (
    PreventiveError,
    PreventiveProfile,
    get_checklist,
    mark,
    preventive_ns,
    recommendations,
    save_profile,
)

router = APIRouter(prefix="/api/me/preventive", tags=["preventive care"])
_ID = re.compile(r"^\d{1,10}$")


class MarkIn(BaseModel):
    done: bool
    on: date | None = None
    note: str = Field(default="", max_length=200)


@router.get("")
async def overview(deps: Deps, user: User) -> dict[str, Any]:
    checklist = await get_checklist(deps.store, user)
    out: dict[str, Any] = {**checklist, "recommendations": None}
    if checklist["profile"]:
        try:
            profile = PreventiveProfile.model_validate(checklist["profile"])
            out["recommendations"] = await recommendations(profile)
        except PreventiveError:
            out["error"] = "MyHealthfinder isn't answering right now. Please try again later."
    return out


@router.put("/profile")
async def put_profile(body: PreventiveProfile, deps: Deps, user: User) -> dict[str, Any]:
    if body.sex == "male":
        body = body.model_copy(update={"pregnant": False})
    await save_profile(deps.store, user, body)
    return await overview(deps, user)


@router.put("/items/{item_id}")
async def put_item(item_id: str, body: MarkIn, deps: Deps, user: User) -> dict[str, Any]:
    if not _ID.match(item_id):
        raise HTTPException(404, "item not found")
    if body.on and body.on > date.today():
        raise HTTPException(422, "The date can't be in the future.")
    on = body.on.isoformat() if body.on else ""
    return await mark(deps.store, user, item_id, body.done, on, clean_text(body.note))


@router.delete("", status_code=204)
async def remove(deps: Deps, user: User) -> Response:
    await deps.store.adelete(preventive_ns(user), "checklist")
    return Response(status_code=204)
