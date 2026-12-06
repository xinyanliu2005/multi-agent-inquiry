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


@router.get("/api/config")
async def public_config(deps: Deps) -> dict[str, object]:
    """What the React client needs before anyone signs in. Public by design: no secrets
    (an Auth0 SPA client id is public; PKCE stands in for a client secret)."""
    s = deps.settings
    return {
        "auth_mode": s.auth_mode,
        "oidc_issuer": s.oidc_issuer if s.auth_mode == "oidc" else "",
        "oidc_spa_client_id": s.oidc_spa_client_id if s.auth_mode == "oidc" else "",
        "emergency_number": s.emergency_number,
        "crisis_hotline": s.crisis_hotline,
        "max_upload_mb": s.max_upload_mb,
        "dev_default_user": s.dev_default_user if s.auth_mode == "dev" else "",
    }
