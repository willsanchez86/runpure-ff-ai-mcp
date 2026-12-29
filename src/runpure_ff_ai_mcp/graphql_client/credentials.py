"""Where the MCP server gets its backend credential (spec section 5).

`LocalTestAccount` exists for Phases 3 to 5 only and is REMOVED IN PHASE 6, when token exchange replaces it.
"""

from __future__ import annotations

import time
from typing import Protocol

import jwt

LOCAL_ISSUER = "runpure-local-dev"
LOCAL_AUDIENCE = "runpure-ff-backend"
MIN_SECRET_BYTES = 32
TOKEN_LIFETIME_SECONDS = 240


class BackendCredentialSource(Protocol):
    """Gives the bearer token for one backend call."""

    def bearer_token(self) -> str:
        """Return a token that is valid now."""
        ...


class LocalTestAccount:
    """Signs a short-lived token for the one configured test account."""

    def __init__(self, secret: str, test_user_id: str) -> None:
        if len(secret.encode()) < MIN_SECRET_BYTES:
            raise ValueError(f"LOCAL_MCP_SECRET must be at least {MIN_SECRET_BYTES} bytes")
        if not test_user_id:
            raise ValueError("LOCAL_MCP_TEST_USER must name the test account")
        self._secret = secret
        self._test_user_id = test_user_id

    def __repr__(self) -> str:
        """Never show the secret."""
        return "LocalTestAccount(...)"

    def bearer_token(self) -> str:
        """Sign a fresh token."""
        now = int(time.time())
        claims = {
            "iss": LOCAL_ISSUER,
            "aud": LOCAL_AUDIENCE,
            "sub": self._test_user_id,
            "iat": now,
            "exp": now + TOKEN_LIFETIME_SECONDS,
        }
        return jwt.encode(claims, self._secret, algorithm="HS256")
