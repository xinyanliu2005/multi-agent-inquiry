"""FastAPI app. The lifespan owns the process-wide singletons:
one connection pool (invariant 5), one saver + store, one compiled graph (invariant 6),
one LLM client.

    uv run uvicorn inquiry.api.main:app --reload
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from inquiry import preventive as myhealthfinder
from inquiry.api.auth import OidcVerifier
from inquiry.api.deps import AppDeps
from inquiry.api.routes import (
    account,
    chat,
    documents,
    feedback,
    health,
    labs,
    preventive,
    privacy,
    record,
    sessions,
    trackers,
    weight,
)
from inquiry.api.web import mount_web
from inquiry.config import Settings, get_settings
from inquiry.db.documents import PgDocumentRepo
from inquiry.db.feedback import PgFeedbackRepo
from inquiry.db.model_usage import PgModelUsage
from inquiry.db.pool import create_pool
from inquiry.db.ratelimit import PgRateLimiter
from inquiry.db.sessions import PgSessionRepo
from inquiry.db.turn_metrics import PgTurnMetrics
from inquiry.graph.builder import build_graph
from inquiry.llm.client import GeminiClient, LLMClient
from inquiry.llm.embeddings import GeminiEmbeddings, index_config
from inquiry.maintenance import maintenance_loop
from inquiry.observability import RequestIdMiddleware, configure_logging
from inquiry.tools import medlineplus

log = logging.getLogger(__name__)

SHUTDOWN_GRACE_S = 30.0


def create_app(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    verifier: OidcVerifier | None = None,
) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = create_pool(s)
        await pool.open(wait=True)
        checkpointer = AsyncPostgresSaver(pool)
        client = llm or GeminiClient.from_settings(s)
        embeddings = None
        if s.memory_search and s.llm_configured and llm is None:
            embeddings = GeminiEmbeddings.from_settings(s)
        store = AsyncPostgresStore(pool, index=index_config(s, embeddings))  # type: ignore[arg-type]
        if embeddings is not None:
            await store.setup()  # idempotent; adds the vector table on first start
        document_repo = PgDocumentRepo(pool)
        graph = build_graph(client, s, document_repo).compile(
            checkpointer=checkpointer, store=store
        )
        runs: set[asyncio.Task[None]] = set()
        usage = PgModelUsage(pool)
        if isinstance(client, GeminiClient):
            client.attach_usage(usage)
        app.state.deps = AppDeps(
            settings=s,
            graph=graph,
            sessions=PgSessionRepo(pool),
            documents=document_repo,
            checkpointer=checkpointer,
            store=store,
            pool=pool,
            llm=client,
            runs=runs,
            limiter=PgRateLimiter(pool),
            feedback=PgFeedbackRepo(pool),
            metrics=PgTurnMetrics(pool),
            model_usage=usage,
            verifier=verifier
            or (
                OidcVerifier(
                    issuer=s.oidc_issuer, audience=[s.oidc_client_id, s.oidc_spa_client_id]
                )
                if s.auth_mode == "oidc"
                else None
            ),
        )
        if not getattr(client, "configured", True):
            log.warning(
                "no Gemini credentials (GEMINI_API_KEY, or GEMINI_BACKEND=vertex with "
                "VERTEX_PROJECT): chat turns will return a config error"
            )
        if s.gemini_backend == "vertex" and s.max_upload_mb * 4 / 3 > 19:
            # Vertex takes PDFs inline (base64, +33%) in a request capped at 20 MB.
            log.warning(
                "MAX_UPLOAD_MB=%d is too large for inline PDFs on Vertex AI", s.max_upload_mb
            )
        upkeep = asyncio.create_task(maintenance_loop(app.state.deps))
        try:
            yield
        finally:
            upkeep.cancel()  # stop it before the pool closes under it
            with contextlib.suppress(asyncio.CancelledError):
                await upkeep
            await usage.drain()
            if runs:  # let in-flight turns finish and checkpoint before closing the pool
                await asyncio.wait(runs, timeout=SHUTDOWN_GRACE_S)
            aclose = getattr(client, "aclose", None)
            if aclose:
                await aclose()
            await medlineplus.aclose()
            await myhealthfinder.aclose()
            await pool.close()

    app = FastAPI(title="Multi-Agent Medical Inquiry Assistant", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestIdMiddleware)
    app.include_router(health.router)
    app.include_router(sessions.router)
    app.include_router(chat.router)
    app.include_router(record.router)
    app.include_router(weight.router)
    app.include_router(privacy.router)
    app.include_router(feedback.router)
    app.include_router(trackers.router)
    app.include_router(labs.router)
    app.include_router(preventive.router)
    app.include_router(account.router)
    app.include_router(documents.router)
    mount_web(app, s)
    return app


configure_logging()
app = create_app()
