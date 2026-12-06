"""Who is calling.

AUTH_MODE=oidc (production): every request carries `Authorization: Bearer <ID token>`
issued by Auth0 (any OIDC provider works: it's configuration). The token must be signed
RS256 with a key from the issuer's JWKS, name our client as its audience, come from the
configured issuer, and be unexpired. HS256 and `none` are refused, so a token signed with
a guessed or leaked shared secret can't pass.

The user id is an opaque hash of (issuer, sub). Auth0 subjects look like
"auth0|64f…" or "google-oauth2|1098…"; hashing keeps them, and anything derived from an
email, out of store namespaces, URLs, and logs, and keeps accounts from different issuers
apart if the provider ever changes.

AUTH_MODE=dev: the X-User-Id header, for tests and local development only.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import jwt


class AuthError(Exception):
    """The token is missing, malformed, expired, or not ours. Never echoed to clients."""


def user_id_for(issuer: str, subject: str) -> str:
    return "u-" + hashlib.sha256(f"{issuer}\x00{subject}".encode()).hexdigest()[:32]


class OidcVerifier:
    def __init__(
        self,
        *,
        issuer: str,
        audience: str | Sequence[str],
        key_resolver: Callable[[str], Any] | None = None,
    ) -> None:
        # Each client (Streamlit's web app, the React single-page app) is its own Auth0
        # application, and an ID token's audience is the client that asked for it.
        audiences = [audience] if isinstance(audience, str) else list(audience)
        self.audience = [a for a in audiences if a]
        if not issuer or not self.audience:
            raise ValueError("OIDC_ISSUER and OIDC_CLIENT_ID are required when AUTH_MODE=oidc")
        self.issuer = issuer if issuer.endswith("/") else issuer + "/"
        self._jwks = jwt.PyJWKClient(
            self.issuer + ".well-known/jwks.json", cache_keys=True, lifespan=3600
        )
        self._resolve = key_resolver  # tests inject a local key

    async def _key(self, token: str) -> Any:
        if self._resolve is not None:
            return self._resolve(token)
        signing_key = await asyncio.to_thread(self._jwks.get_signing_key_from_jwt, token)
        return signing_key.key

    async def claims(self, token: str) -> dict[str, Any]:
        try:
            if jwt.get_unverified_header(token).get("alg") != "RS256":
                raise AuthError("unexpected alg")
            return jwt.decode(
                token,
                await self._key(token),
                algorithms=["RS256"],
                audience=self.audience,
                issuer=self.issuer,
                leeway=30,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except AuthError:
            raise
        except (jwt.PyJWTError, ValueError) as e:  # ValueError: malformed key material
            raise AuthError(type(e).__name__) from None

    async def user_id(self, token: str) -> str:
        claims = await self.claims(token)
        return user_id_for(claims["iss"], claims["sub"])
