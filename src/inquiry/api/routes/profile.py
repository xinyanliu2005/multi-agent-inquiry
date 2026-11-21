"""What the assistant remembers about the current user, and how to forget it.

GET    /api/me/profile           list remembered facts
DELETE /api/me/profile/{field}   forget one fact
DELETE /api/me/profile           forget all profile facts
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Response

from inquiry.api.deps import Deps, User
from inquiry.memory.long_term import delete_profile, delete_profile_fact, list_profile

router = APIRouter(prefix="/api/me", tags=["profile"])


@router.get("/profile")
async def get_profile(deps: Deps, user: User) -> list[dict[str, Any]]:
    return [
        {k: r.get(k) for k in ("field", "label", "value", "source", "session_id", "updated_at")}
        for r in await list_profile(deps.store, user)
    ]


@router.delete("/profile/{field}", status_code=204)
async def forget_fact(field: str, deps: Deps, user: User) -> Response:
    if not await delete_profile_fact(deps.store, user, field):
        raise HTTPException(404, "nothing remembered for that field")
    return Response(status_code=204)


@router.delete("/profile", status_code=204)
async def forget_all(deps: Deps, user: User) -> Response:
    await delete_profile(deps.store, user)
    return Response(status_code=204)
