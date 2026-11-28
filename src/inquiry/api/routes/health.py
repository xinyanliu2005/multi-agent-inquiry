from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from inquiry.api.deps import Deps
from inquiry.db.pool import health

router = APIRouter()


@router.get("/healthz")
async def healthz(deps: Deps) -> JSONResponse:
    try:
        db = await health(deps.pool)
    except Exception as e:
        return JSONResponse({"status": "error", "db": type(e).__name__}, status_code=503)
    return JSONResponse(
        {
            "status": "ok",
            **db,
            "llm_configured": deps.llm.configured,
            "auth_mode": deps.settings.auth_mode,
            "active_turns": len(deps.runs),
        }
    )
