"""Lab results over time, built from the patient's stored report extractions.

GET /api/me/labs   {series: [{key, name, unit, points, low, high, latest, change, numeric}]}
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from inquiry.api.deps import Deps, User
from inquiry.labs import lab_series

router = APIRouter(prefix="/api/me/labs", tags=["lab results"])


@router.get("")
async def labs(deps: Deps, user: User) -> dict[str, Any]:
    return {"series": await lab_series(deps.store, user)}
