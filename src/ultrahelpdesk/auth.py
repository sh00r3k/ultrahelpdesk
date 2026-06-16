"""Host-token verification — the entire trust model (architecture §1).

ultrahelpdesk has no login. The host mints a short-lived HS256 JWT signed with a
per-tenant secret; we verify it and derive a `Principal`. `tenant = iss`, and we
trust `role`/`sub` only after the signature checks out. This module is the single
gate where untrusted token bytes become a typed identity, so it must reject every
malformed/forged/expired token loudly rather than degrade.
"""

from __future__ import annotations

from typing import Protocol

import jwt

from .schemas import Principal, Role


class AuthError(Exception):
    """Any reason a token is not a trustworthy identity (401-shaped)."""


class TenantSecrets(Protocol):
    """Maps a tenant id (token `iss`) to its HMAC secret, or None if unknown."""

    def secret_for(self, tenant_id: str) -> str | None: ...


# Pin to HS256 only. Decoding with a symmetric key + an asymmetric `alg` (RS256)
# or `none` is the classic JWT confusion attack, so we never let PyJWT widen the
# allowed algorithms beyond this list.
_ALGORITHMS = ["HS256"]
_REQUIRED = ["exp", "iss", "sub", "role"]


def verify_host_token(
    token: str,
    secrets: TenantSecrets,
    *,
    leeway: int = 0,
    audience: str | None = None,
) -> Principal:
    """Verify a host JWT and return the derived Principal, else raise AuthError.

    We read the unverified `iss` first only to look up which secret to verify
    against — no claim is trusted until `jwt.decode` validates the signature,
    `exp`, and the presence of all required claims.

    `audience` is OPTIONAL (SEC-07): when set (from `settings.jwt_audience`) we
    pass it to `jwt.decode` and require the `aud` claim, so a token minted for a
    different service sharing the tenant secret is rejected. When None (default,
    and under the unit suite) audience is neither required nor checked — exactly
    the prior behaviour, so existing tokens stay valid.
    """
    try:
        iss = jwt.decode(token, options={"verify_signature": False}).get("iss")
    except jwt.InvalidTokenError as exc:
        raise AuthError(f"malformed token: {exc}") from exc

    if not iss or not isinstance(iss, str):
        raise AuthError("token missing iss claim")

    secret = secrets.secret_for(iss)
    if secret is None:
        raise AuthError(f"unknown tenant: {iss!r}")

    # Only require/validate `aud` when an audience is configured — keep it
    # optional so callers (and the unit suite) that mint audience-less tokens
    # are unaffected.
    require = [*_REQUIRED, "aud"] if audience is not None else _REQUIRED
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=_ALGORITHMS,
            leeway=leeway,
            audience=audience,
            options={"require": require},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("token expired") from exc
    except jwt.MissingRequiredClaimError as exc:
        raise AuthError(f"missing required claim: {exc.claim}") from exc
    except jwt.InvalidAudienceError as exc:
        raise AuthError(f"invalid audience: {exc}") from exc
    except jwt.InvalidAlgorithmError as exc:
        raise AuthError(f"disallowed algorithm: {exc}") from exc
    except jwt.InvalidTokenError as exc:
        # Bad signature, alg=none, RS256-with-HMAC-secret confusion, etc.
        raise AuthError(f"invalid token: {exc}") from exc

    try:
        role = Role(claims["role"])
    except ValueError as exc:
        raise AuthError(f"invalid role: {claims['role']!r}") from exc

    return Principal(
        tenant=iss,
        role=role,
        sub=str(claims["sub"]),
        name=claims.get("name"),
    )
