"""Logging without patient data, plus request ids for following one request (and the turn
it starts) through the logs.

Rules (PHI-safe logging, Phase 6):
- App log lines carry ids, kinds, counts, and timings, never message text, record entries,
  report contents, or search terms.
- Third-party loggers that print request URLs (httpx: MedlinePlus URLs contain the search
  terms, which come from the patient's question) or bodies (the Gemini SDK at DEBUG) are
  held at WARNING.
- Every line carries the request id; background turn tasks inherit it (asyncio copies
  context variables into tasks), and responses echo it as X-Request-ID.
"""

from __future__ import annotations

import logging
import re
import uuid
from contextvars import ContextVar
from typing import Any

request_id: ContextVar[str] = ContextVar("request_id", default="-")

QUIET_LOGGERS = ("httpx", "httpx2", "httpcore", "google_genai", "google.genai", "urllib3")
_VALID_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(FORMAT))
    handler.addFilter(RequestIdFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


class RequestIdMiddleware:
    """Pure ASGI (no BaseHTTPMiddleware), so SSE streaming is untouched."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        rid = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex[:12]
        token = request_id.set(rid)

        async def send_with_id(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), (b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id.reset(token)
