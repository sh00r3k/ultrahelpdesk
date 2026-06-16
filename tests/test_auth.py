"""Auth gate tests — every rejection path must raise AuthError, none silently pass.

Tokens are minted here with jwt.encode (the host's job in prod). The alg-confusion
case forges an RS256 token whose private key is unknown to us but whose *public*
key bytes equal our HMAC secret string — the attack `verify_host_token` must defeat
by refusing any algorithm other than HS256.
"""

from __future__ import annotations

import time

import jwt
import pytest

from ultrahelpdesk.auth import AuthError, TenantSecrets, verify_host_token
from ultrahelpdesk.schemas import Role

SECRET = "tenant-acme-secret-0123456789-abcdef-padding"
TENANT = "acme"


class FakeSecrets:
    """In-memory TenantSecrets: one known tenant."""

    def secret_for(self, tenant_id: str) -> str | None:
        return SECRET if tenant_id == TENANT else None


SECRETS: TenantSecrets = FakeSecrets()


def _mint(claims: dict, *, secret: str = SECRET, alg: str = "HS256") -> str:
    base = {"iss": TENANT, "sub": "user_1", "role": "user", "exp": int(time.time()) + 300}
    base.update(claims)
    return jwt.encode(base, secret, algorithm=alg)


def test_valid_user_token() -> None:
    p = verify_host_token(_mint({"role": "user", "name": "Alice"}), SECRETS)
    assert p.tenant == TENANT
    assert p.role is Role.user
    assert p.sub == "user_1"
    assert p.name == "Alice"


def test_valid_manager_token() -> None:
    p = verify_host_token(_mint({"role": "manager", "sub": "mgr_9"}), SECRETS)
    assert p.role is Role.manager
    assert p.sub == "mgr_9"
    assert p.name is None


def test_expired_token() -> None:
    tok = _mint({"exp": int(time.time()) - 10})
    with pytest.raises(AuthError, match="expired"):
        verify_host_token(tok, SECRETS)


def test_wrong_secret() -> None:
    tok = _mint({}, secret="not-the-real-secret-0123456789-abcdef-pad")
    with pytest.raises(AuthError, match="invalid token"):
        verify_host_token(tok, SECRETS)


def test_unknown_tenant() -> None:
    tok = _mint({"iss": "evilcorp"})
    with pytest.raises(AuthError, match="unknown tenant"):
        verify_host_token(tok, SECRETS)


def test_alg_none_rejected() -> None:
    # alg=none token: signed with no key. Must never be accepted.
    tok = jwt.encode(
        {"iss": TENANT, "sub": "user_1", "role": "user", "exp": int(time.time()) + 300},
        key=None,
        algorithm="none",
    )
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_rs256_alg_confusion_rejected() -> None:
    # Forge an RS256 token; attacker hopes we verify it as HMAC using the public
    # key bytes. We only allow HS256, so PyJWT rejects the alg outright.
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    tok = jwt.encode(
        {"iss": TENANT, "sub": "user_1", "role": "user", "exp": int(time.time()) + 300},
        priv,
        algorithm="RS256",
    )
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


@pytest.mark.parametrize("missing", ["exp", "sub", "role"])
def test_missing_required_claim(missing: str) -> None:
    base = {"iss": TENANT, "sub": "user_1", "role": "user", "exp": int(time.time()) + 300}
    del base[missing]
    tok = jwt.encode(base, SECRET, algorithm="HS256")
    with pytest.raises(AuthError, match="missing required claim"):
        verify_host_token(tok, SECRETS)


def test_missing_iss_claim() -> None:
    # No iss -> can't even pick a secret; rejected before signature check.
    tok = jwt.encode(
        {"sub": "user_1", "role": "user", "exp": int(time.time()) + 300},
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(AuthError, match="iss"):
        verify_host_token(tok, SECRETS)


def test_invalid_role_value() -> None:
    tok = _mint({"role": "admin"})
    with pytest.raises(AuthError, match="invalid role"):
        verify_host_token(tok, SECRETS)
