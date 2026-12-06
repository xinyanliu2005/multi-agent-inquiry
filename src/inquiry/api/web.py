"""Serve the built React client (web/dist) at "/", next to the API.

Same origin as the API, so the browser needs no CORS and the client's requests carry no
cross-site risk. Mounted after every API route, so `/api/*` and `/healthz` always win. Not
built (`npm run build` in web/)? Nothing is mounted and the API runs as before.

Vite names built assets by content hash, so `/assets/*` can be cached for a year; the HTML
is revalidated on every load so a deploy shows at once. HTML responses carry a Content
Security Policy: scripts only from this origin (Vite emits no inline scripts), fonts and
stylesheets from Google Fonts, the MyHealthfinder logo, and, when sign-in is on, the
identity provider's origin for the token calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from inquiry.config import Settings

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


def content_security_policy(settings: Settings) -> str:
    idp = ""
    if settings.auth_mode == "oidc" and settings.oidc_issuer:
        u = urlparse(settings.oidc_issuer)
        idp = f" {u.scheme}://{u.netloc}"
    return "; ".join(
        [
            "default-src 'self'",
            "script-src 'self'",
            # React style props and the printable doctor summary (an escaped, server-made
            # page shown in a sandboxed srcdoc frame) use inline styles.
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
            "font-src https://fonts.gstatic.com",
            "img-src 'self' data: https://odphp.health.gov",
            f"connect-src 'self'{idp}",
            f"frame-src 'self'{idp}",
            "frame-ancestors 'none'",
            "base-uri 'none'",
            "form-action 'self'",
            "object-src 'none'",
        ]
    )


class WebFiles(StaticFiles):
    def __init__(self, *, directory: Path, csp: str) -> None:
        super().__init__(directory=directory, html=True)
        self._csp = csp

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        if path.startswith("assets/") and response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "no-cache"
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Content-Security-Policy"] = self._csp
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "same-origin"
        return response


def mount_web(app: FastAPI, settings: Settings) -> bool:
    dist = Path(settings.web_dist) if settings.web_dist else WEB_DIST
    if not (dist / "index.html").is_file():
        return False
    app.mount("/", WebFiles(directory=dist, csp=content_security_policy(settings)), name="web")
    return True
