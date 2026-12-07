"""The patient's privacy settings.

GET /api/me/settings   {conversation_memory}
PUT /api/me/settings   {conversation_memory}: turning it off deletes saved summaries
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from inquiry.api.deps import Deps, User
from inquiry.memory.episodes import memory_enabled, set_memory_enabled

router = APIRouter(prefix="/api/me", tags=["settings"])


class SettingsIn(BaseModel):
    conversation_memory: bool


@router.get("/settings")
async def get_settings_(deps: Deps, user: User) -> dict[str, Any]:
    return {"conversation_memory": await memory_enabled(deps.store, user)}


@router.put("/settings")
async def put_settings(body: SettingsIn, deps: Deps, user: User) -> dict[str, Any]:
    deleted = await set_memory_enabled(deps.store, user, body.conversation_memory)
    return {"conversation_memory": body.conversation_memory, "summaries_deleted": deleted}
