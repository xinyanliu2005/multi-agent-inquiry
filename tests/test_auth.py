"""Auth0 / OIDC: only RS256 ID tokens from our issuer, for our client, unexpired, pass;
user ids are opaque; dev mode keeps the X-User-Id header."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass, field
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

from inquiry.api.auth import AuthError, OidcVerifier, user_id_for
from inquiry.api.deps import current_user
from inquiry.config import Settings

ISSUER = "https://tenant.example.auth0.com/"
CLIENT = "client-abc"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def token(**overrides: Any) -> str:
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": CLIENT, "sub": "auth0|abc123", "iat": now, "exp": now + 600}
    signer = overrides.pop("signer", KEY)
    claims |= overrides
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, signer, algorithm="RS256")


verifier = OidcVerifier(issuer=ISSUER, audience=CLIENT, key_resolver=lambda _t: KEY.public_key())


async def test_a_valid_token_gives_an_opaque_stable_user_id():
    uid = await verifier.user_id(token())
    assert uid == user_id_for(ISSUER, "auth0|abc123") == await verifier.user_id(token())
    assert uid.startswith("u-") and "abc123" not in uid and "|" not in uid
    assert uid != await verifier.user_id(token(sub="google-oauth2|999"))


@pytest.mark.parametrize(
    "bad",
    [
        {"exp": int(time.time()) - 120},  # expired (beyond the 30 s leeway)
        {"aud": "someone-else"},
        {"iss": "https://evil.example.com/"},
        {"sub": None},  # required claim missing
        {"signer": OTHER},  # not signed by the issuer's key
    ],
)
async def test_tokens_that_are_not_ours_are_refused(bad: dict[str, Any]):
    with pytest.raises(AuthError):
        await verifier.user_id(token(**bad))


def forged(alg: str, secret: bytes | None) -> str:
    """Built by hand: PyJWT itself refuses to make these attack tokens."""
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": CLIENT, "sub": "x", "iat": now, "exp": now + 600}

    def b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

    signing_input = (
        f"{b64(json.dumps({'alg': alg, 'typ': 'JWT'}).encode())}.{b64(json.dumps(claims).encode())}"
    )
    sig = b64(hmac.new(secret, signing_input.encode(), hashlib.sha256).digest()) if secret else ""
    return f"{signing_input}.{sig}"


async def test_shared_secret_and_unsigned_tokens_are_refused():
    public_pem = KEY.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    hs256 = forged("HS256", public_pem)  # classic RS256 -> HS256 key confusion
    unsigned = forged("none", None)
    for t in (hs256, unsigned, "not-a-jwt"):
        with pytest.raises(AuthError):
            await verifier.user_id(t)


@dataclass
class FakeDeps:
    settings: Settings
    verifier: OidcVerifier | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def deps(mode: str) -> Any:
    s = Settings(_env_file=None, auth_mode=mode, gemini_api_key=None)  # type: ignore[call-arg]
    return FakeDeps(settings=s, verifier=verifier if mode == "oidc" else None)


async def test_oidc_mode_needs_a_bearer_token_and_ignores_the_dev_header():
    d = deps("oidc")
    assert await current_user(d, authorization=f"Bearer {token()}") == user_id_for(
        ISSUER, "auth0|abc123"
    )
    for kwargs in ({}, {"x_user_id": "dev-user"}, {"authorization": "Basic abc"}):
        with pytest.raises(HTTPException) as ei:
            await current_user(d, **kwargs)
        assert ei.value.status_code == 401
        assert (ei.value.headers or {}).get("WWW-Authenticate") == "Bearer"
    with pytest.raises(HTTPException) as ei:
        await current_user(d, authorization=f"Bearer {token(exp=int(time.time()) - 999)}")
    assert ei.value.status_code == 401 and "sign in again" in ei.value.detail


async def test_oidc_mode_without_a_verifier_fails_closed():
    d = deps("oidc")
    d.verifier = None
    with pytest.raises(HTTPException) as ei:
        await current_user(d, authorization=f"Bearer {token()}")
    assert ei.value.status_code == 503


async def test_dev_mode_keeps_the_header():
    assert await current_user(deps("dev"), x_user_id="it-123") == "it-123"


def test_oidc_mode_refuses_to_start_half_configured():
    with pytest.raises(ValueError):
        OidcVerifier(issuer="", audience=CLIENT)
