"""HS256 JWT verification — agents never run login, the host mints tokens.

Mirrors the ultrahelpdesk pattern so every agent shares one Principal contract.
The host (acme backend / partner panel / internal tooling) signs a short-lived
token asserting {tenant, sub, role}; the agent verifies the signature with the
shared secret and derives a Principal. No DB lookup, no session.
"""

from __future__ import annotations

from dataclasses import dataclass

import jwt
from fastapi import Depends, Header, HTTPException, status


@dataclass(frozen=True)
class Principal:
    sub: str
    tenant: str
    role: str
    name: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role in ("admin", "manager")


class AuthError(HTTPException):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)


def verify_token(
    token: str, *, secret: str, algorithms: list[str], audience: str | None
) -> Principal:
    """Decode + validate a host token. Raises AuthError (401) on any problem."""
    if not secret:
        raise AuthError("auth not configured")
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=algorithms,
            audience=audience,
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("token expired") from exc
    except jwt.PyJWTError as exc:
        raise AuthError("invalid token") from exc

    tenant = claims.get("tenant") or claims.get("iss")
    role = claims.get("role")
    if not tenant or not role:
        raise AuthError("token missing tenant/role")
    return Principal(
        sub=str(claims["sub"]), tenant=str(tenant), role=str(role), name=claims.get("name")
    )


def make_principal_dependency(settings):  # noqa: ANN001 - BaseAgentSettings
    """Build a FastAPI dependency bound to this agent's settings.

    Usage in an agent::

        current_principal = make_principal_dependency(settings)

        @app.get("/whoami")
        def whoami(p: Principal = Depends(current_principal)):
            return {"sub": p.sub, "tenant": p.tenant}
    """

    def _dep(authorization: str = Header(default="")) -> Principal:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise AuthError("missing bearer token")
        return verify_token(
            token,
            secret=settings.jwt_secret,
            algorithms=settings.jwt_algorithms,
            audience=settings.jwt_audience,
        )

    return _dep


def require_admin(principal: Principal) -> Principal:
    if not principal.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="admin required")
    return principal


__all__ = [
    "Principal",
    "AuthError",
    "verify_token",
    "make_principal_dependency",
    "require_admin",
    "Depends",
]
