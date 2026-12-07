"""The React client's server side: public config, serving web/dist, and its sign-in audience."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI

from inquiry.api.auth import AuthError, OidcVerifier
from inquiry.api.routes import health
from inquiry.api.web import content_security_policy, mount_web
from inquiry.config import Settings

ISSUER = "https://tenant.example.auth0.com/"


def settings(**kw: object) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[arg-type]


def app_with(s: Settings, dist: Path | None = None) -> FastAPI:
    app = FastAPI()
    app.state.deps = SimpleNamespace(settings=s)
    app.include_router(health.router)
    if dist is not None:
        mount_web(app, s.model_copy(update={"web_dist": str(dist)}))
    return app


async def get(app: FastAPI, path: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.get(path)


async def test_public_config_in_dev_and_oidc_mode():
    dev = (await get(app_with(settings()), "/api/config")).json()
    assert dev["auth_mode"] == "dev" and dev["dev_default_user"] == "dev-user"
    assert dev["oidc_issuer"] == "" and dev["emergency_number"] == "911"
    oidc = settings(
        auth_mode="oidc", oidc_issuer=ISSUER, oidc_client_id="web", oidc_spa_client_id="spa"
    )
    body = (await get(app_with(oidc), "/api/config")).json()
    assert body["oidc_issuer"] == ISSUER and body["oidc_spa_client_id"] == "spa"
    assert body["dev_default_user"] == ""  # nothing about dev mode leaks in oidc mode
    assert "oidc_client_id" not in body  # the Streamlit client's id isn't needed here


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>Patient Assistant</title>")
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)")
    return tmp_path


async def test_built_client_is_served_at_root_after_the_api(dist: Path):
    oidc = settings(auth_mode="oidc", oidc_issuer=ISSUER, oidc_client_id="web")
    app = app_with(oidc, dist)
    page = await get(app, "/")
    assert page.status_code == 200 and "Patient Assistant" in page.text
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "connect-src 'self' https://tenant.example.auth0.com" in csp  # token calls
    assert page.headers["cache-control"] == "no-cache"  # a deploy shows at once
    asset = await get(app, "/assets/index-abc123.js")
    assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert "content-security-policy" not in asset.headers
    config = await get(app, "/api/config")  # API routes win over the mount
    assert config.headers["content-type"].startswith("application/json")
    assert (await get(app, "/api/nope")).status_code == 404


async def test_nothing_is_mounted_without_a_build(tmp_path: Path):
    app = app_with(settings(), tmp_path)  # empty: no index.html
    assert (await get(app, "/")).status_code == 404
    assert (await get(app, "/api/config")).status_code == 200


def test_csp_in_dev_mode_names_no_identity_provider():
    csp = content_security_policy(settings())
    assert "connect-src 'self';" in csp and "auth0" not in csp


async def test_verifier_accepts_the_spa_audience_and_nothing_else():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    v = OidcVerifier(
        issuer=ISSUER, audience=["web", "", "spa"], key_resolver=lambda _t: key.public_key()
    )

    def tok(aud: str) -> str:
        now = int(time.time())
        claims = {"iss": ISSUER, "aud": aud, "sub": "auth0|1", "iat": now, "exp": now + 600}
        return jwt.encode(claims, key, algorithm="RS256")

    assert (await v.claims(tok("web")))["sub"] == "auth0|1"  # Streamlit's client
    assert (await v.claims(tok("spa")))["sub"] == "auth0|1"  # the React client
    with pytest.raises(AuthError):
        await v.claims(tok("someone-else"))
    with pytest.raises(ValueError):
        OidcVerifier(issuer=ISSUER, audience=["", ""])
