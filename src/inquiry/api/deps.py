"""Request dependencies: auth (dev header for now) and app-scoped singletons."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request

from inquiry.api.auth import AuthError, OidcVerifier, user_id_for
from inquiry.config import Settings
from inquiry.db.documents import DocumentRepo
from inquiry.db.feedback import FeedbackRepo
from inquiry.db.model_usage import PgModelUsage
from inquiry.db.ratelimit import Limit, RateLimiter
from inquiry.db.sessions import SessionRepo
from inquiry.db.turn_metrics import PgTurnMetrics

_USER_ID = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")


@dataclass
class AppDeps:
    settings: Settings
    graph: Any  # CompiledStateGraph
    sessions: SessionRepo
    documents: DocumentRepo
    checkpointer: Any
    store: Any  # AsyncPostgresStore (long-term memory)
    pool: Any
    llm: Any
    runs: set[Any]  # background turn tasks (kept referenced until done)
    limiter: RateLimiter | None = None
    verifier: OidcVerifier | None = None  # set when AUTH_MODE=oidc
    feedback: FeedbackRepo | None = None
    metrics: PgTurnMetrics | None = None  # per-turn performance (admin view)
    model_usage: PgModelUsage | None = None  # per-model requests and learned quotas


def get_deps(request: Request) -> AppDeps:
    return request.app.state.deps


Deps = Annotated[AppDeps, Depends(get_deps)]


@dataclass(frozen=True)
class Identity:
    user_id: str
    email: str | None = None  # oidc only, from the verified ID token
    email_verified: bool = False


async def _identify(deps: AppDeps, x_user_id: str | None, authorization: str | None) -> Identity:
    if deps.settings.auth_mode == "oidc":
        if deps.verifier is None:  # misconfiguration: fail closed
            raise HTTPException(503, "sign-in is not configured")
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
        try:
            claims = await deps.verifier.claims(token.strip())
        except AuthError:
            raise HTTPException(
                401,
                "Your sign-in has expired. Please sign in again.",
                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
            ) from None
        email = claims.get("email")
        return Identity(
            user_id=user_id_for(claims["iss"], claims["sub"]),
            email=email.lower() if isinstance(email, str) else None,
            email_verified=claims.get("email_verified") is True,
        )
    user = x_user_id or deps.settings.dev_default_user
    if not _USER_ID.match(user):
        raise HTTPException(400, "invalid X-User-Id")
    return Identity(user_id=user)


async def current_user(
    deps: Deps,
    x_user_id: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """The caller's user id. AUTH_MODE=oidc: from a verified Bearer ID token (see
    api/auth.py); the X-User-Id header is ignored. AUTH_MODE=dev: the X-User-Id header.
    user_id reaches the graph only through RunContext (invariant 7)."""
    return (await _identify(deps, x_user_id, authorization)).user_id


async def current_identity(
    deps: Deps,
    x_user_id: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> Identity:
    return await _identify(deps, x_user_id, authorization)


def is_admin(settings: Settings, who: Identity) -> bool:
    """Admins see the cross-patient answer-quality page. oidc: a verified email listed in
    ADMIN_EMAILS. dev: a user id listed in ADMIN_USERS."""
    if settings.auth_mode == "oidc":
        allowed = {e.strip().lower() for e in settings.admin_emails.split(",") if e.strip()}
        return bool(who.email and who.email_verified and who.email in allowed)
    return who.user_id in {u.strip() for u in settings.admin_users.split(",") if u.strip()}


User = Annotated[str, Depends(current_user)]
Who = Annotated[Identity, Depends(current_identity)]


def _limits(settings: Settings, group: str) -> list[Limit]:
    per_min = getattr(settings, f"rate_{group}_per_min", 0)
    per_day = getattr(settings, f"rate_{group}_per_day", 0)
    return [Limit(f"{group}:min", per_min, 60), Limit(f"{group}:day", per_day, 86_400)]


def rate_limited(group: str) -> Any:
    """Dependency: count this request against the caller's `group` limits (turns,
    uploads, estimates); 429 with Retry-After once one is exceeded."""

    async def check(deps: Deps, user: User) -> None:
        if deps.limiter is None:
            return
        for limit in _limits(deps.settings, group):
            retry = await deps.limiter.hit(user, limit)
            if retry is not None:
                wait = f"{retry} seconds" if retry < 120 else f"{round(retry / 3600, 1)} hours"
                raise HTTPException(
                    429,
                    f"You've reached the limit for now. Please try again in {wait}.",
                    headers={"Retry-After": str(retry)},
                )

    return Depends(check)
