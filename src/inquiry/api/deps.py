"""Request dependencies: auth (dev header for now) and app-scoped singletons."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request

from inquiry.config import Settings
from inquiry.db.documents import DocumentRepo
from inquiry.db.ratelimit import Limit, RateLimiter
from inquiry.db.sessions import SessionRepo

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


def get_deps(request: Request) -> AppDeps:
    return request.app.state.deps


Deps = Annotated[AppDeps, Depends(get_deps)]


async def current_user(deps: Deps, x_user_id: Annotated[str | None, Header()] = None) -> str:
    """DEV ONLY: trusts the X-User-Id header. Phase 6 replaces this with JWT validation.
    user_id reaches the graph only through RunContext (invariant 7)."""
    user = x_user_id or deps.settings.dev_default_user
    if not _USER_ID.match(user):
        raise HTTPException(400, "invalid X-User-Id")
    return user


User = Annotated[str, Depends(current_user)]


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
