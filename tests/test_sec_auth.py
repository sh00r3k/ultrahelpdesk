"""Adversarial red-team for verify_host_token (host-JWT forgery & verification).

Every test here is an ATTACK. A passing test means the attack was rejected
(AuthError raised) -> the defense holds. A failing/erroring test means the
forged/malformed token was accepted -> a real vulnerability.

We probe beyond the happy-path suite: alg-confusion variants, alternate HMAC
algs (HS384/HS512), cross-tenant signing, signature tampering, empty/blank
claims, leeway abuse, and non-string token inputs.
"""

from __future__ import annotations

import time

import jwt
import pytest

from ultrahelpdesk.auth import AuthError, TenantSecrets, verify_host_token

SECRET_A = "tenant-acme-secret-0123456789-abcdef-padding"
SECRET_B = "tenant-beta-secret-9876543210-fedcba-padding"
TENANT_A = "acme"
TENANT_B = "beta"


class FakeSecrets:
    """Two known tenants, each with a distinct HMAC secret."""

    _map = {TENANT_A: SECRET_A, TENANT_B: SECRET_B}

    def secret_for(self, tenant_id: str) -> str | None:
        return self._map.get(tenant_id)


SECRETS: TenantSecrets = FakeSecrets()


def _claims(**over: object) -> dict:
    base = {
        "iss": TENANT_A,
        "sub": "user_1",
        "role": "user",
        "exp": int(time.time()) + 300,
    }
    base.update(over)
    return base


# --- alg=none variants -------------------------------------------------------


def test_alg_none_unsigned_rejected() -> None:
    tok = jwt.encode(_claims(), key=None, algorithm="none")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_alg_none_with_forged_signature_rejected() -> None:
    # Hand-craft a "none" token but append a bogus signature segment, mimicking
    # a naive verifier that strips the sig. Must still be rejected.
    import base64
    import json

    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()

    header = b64({"alg": "none", "typ": "JWT"})
    payload = b64(_claims())
    tok = f"{header}.{payload}.deadbeef"
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_alg_None_capitalized_rejected() -> None:
    # "None"/"NONE" capitalization tricks some parsers.
    import base64
    import json

    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()

    for variant in ("None", "NONE", "nOnE"):
        header = b64({"alg": variant, "typ": "JWT"})
        payload = b64(_claims())
        tok = f"{header}.{payload}."
        with pytest.raises(AuthError):
            verify_host_token(tok, SECRETS)


# --- alg-confusion (asymmetric forged, verified as HMAC) ---------------------


def test_rs256_token_with_secret_as_key_rejected() -> None:
    # Attacker signs HS256 using the *known* tenant secret but labels it RS256,
    # OR signs a real RS256. Either way only HS256 is allowed.
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    tok = jwt.encode(_claims(), priv, algorithm="RS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_hs256_token_relabeled_rs256_in_header() -> None:
    # Sign a valid HS256 token, then rewrite the header alg to RS256. PyJWT
    # pinned to HS256 must reject the algorithm before any key confusion.
    import base64
    import json

    good = jwt.encode(_claims(), SECRET_A, algorithm="HS256")
    h, p, s = good.split(".")
    new_header = (
        base64.urlsafe_b64encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
        .rstrip(b"=")
        .decode()
    )
    forged = f"{new_header}.{p}.{s}"
    with pytest.raises(AuthError):
        verify_host_token(forged, SECRETS)


# --- alternate symmetric algs (still wrong; must be pinned to HS256 only) ----


@pytest.mark.parametrize("alg", ["HS384", "HS512"])
def test_other_hmac_algs_rejected(alg: str) -> None:
    # A token validly HMAC-signed with the real secret but a DIFFERENT alg must
    # be rejected — algorithms list is pinned to exactly ["HS256"].
    tok = jwt.encode(_claims(), SECRET_A, algorithm=alg)
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


# --- cross-tenant signing ----------------------------------------------------


def test_signed_with_tenant_b_secret_claims_tenant_a() -> None:
    # Token issued for tenant A (iss=acme) but signed with tenant B's secret.
    # Secret lookup uses iss=A -> SECRET_A, so signature verification fails.
    tok = jwt.encode(_claims(iss=TENANT_A), SECRET_B, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_valid_for_b_replayed_as_a_in_lookup() -> None:
    # Correctly signed for B but the verifier picks the secret from iss=A means
    # an attacker can't take B's legit token and have it pass as A. iss=B here
    # so it verifies as B (legit) — sanity: it must NOT be elevated to tenant A.
    tok = jwt.encode(_claims(iss=TENANT_B, role="manager"), SECRET_B, algorithm="HS256")
    p = verify_host_token(tok, SECRETS)
    assert p.tenant == TENANT_B  # never silently becomes acme


# --- signature tampering -----------------------------------------------------


def test_tampered_signature_rejected() -> None:
    # Tamper at the DECODED-bytes level, not the base64 char level. Flipping a
    # base64url char of the signature is ~6% likely to decode to an equivalent
    # byte (the low bits of the final sextet can be padding), leaving the HMAC
    # unchanged and the token valid -> a non-deterministic false negative. By
    # XOR-flipping a bit in the raw signature bytes and re-encoding, the HMAC is
    # GUARANTEED different, so the forged token is rejected 100% of the time.
    import base64

    tok = jwt.encode(_claims(), SECRET_A, algorithm="HS256")
    h, p, s = tok.split(".")
    raw = base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    tampered = bytes([raw[0] ^ 0x01]) + raw[1:]
    bad_sig = base64.urlsafe_b64encode(tampered).rstrip(b"=").decode()
    bad = f"{h}.{p}.{bad_sig}"
    with pytest.raises(AuthError):
        verify_host_token(bad, SECRETS)


def test_tampered_payload_rejected() -> None:
    # Escalate role in the payload without re-signing.
    import base64
    import json

    tok = jwt.encode(_claims(role="user"), SECRET_A, algorithm="HS256")
    h, _, s = tok.split(".")
    evil_payload = (
        base64.urlsafe_b64encode(json.dumps(_claims(role="manager")).encode()).rstrip(b"=").decode()
    )
    bad = f"{h}.{evil_payload}.{s}"
    with pytest.raises(AuthError):
        verify_host_token(bad, SECRETS)


# --- expiry ------------------------------------------------------------------


def test_expired_token_rejected() -> None:
    tok = jwt.encode(_claims(exp=int(time.time()) - 60), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_expired_beyond_leeway_rejected() -> None:
    # leeway must not be a backdoor: expired 1000s ago with 10s leeway -> reject.
    tok = jwt.encode(_claims(exp=int(time.time()) - 1000), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS, leeway=10)


# --- missing / blank required claims -----------------------------------------


@pytest.mark.parametrize("missing", ["exp", "sub", "role", "iss"])
def test_missing_required_claim_rejected(missing: str) -> None:
    c = _claims()
    del c[missing]
    tok = jwt.encode(c, SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_blank_iss_rejected() -> None:
    # Empty-string iss: falsy, must not pick a secret nor pass.
    tok = jwt.encode(_claims(iss=""), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


# --- bad role values ---------------------------------------------------------


@pytest.mark.parametrize("role", ["admin", "", "USER", "User", "superuser", "root", "0"])
def test_invalid_role_rejected(role: str) -> None:
    tok = jwt.encode(_claims(role=role), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_numeric_role_rejected() -> None:
    tok = jwt.encode(_claims(role=1), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


def test_null_role_rejected() -> None:
    # role present but null — PyJWT 'require' treats present; Role(None) must fail.
    tok = jwt.encode(_claims(role=None), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


# --- malformed / non-token inputs --------------------------------------------


@pytest.mark.parametrize("garbage", ["", "not.a.jwt", "....", "a.b", "abc"])
def test_garbage_token_rejected(garbage: str) -> None:
    with pytest.raises(AuthError):
        verify_host_token(garbage, SECRETS)


def test_unknown_tenant_rejected() -> None:
    tok = jwt.encode(_claims(iss="evilcorp"), SECRET_A, algorithm="HS256")
    with pytest.raises(AuthError):
        verify_host_token(tok, SECRETS)


# --- positive control: a fully valid token still works -----------------------


def test_valid_token_accepted() -> None:
    tok = jwt.encode(_claims(role="manager", name="Bob"), SECRET_A, algorithm="HS256")
    p = verify_host_token(tok, SECRETS)
    assert p.tenant == TENANT_A
    assert p.role.value == "manager"
    assert p.sub == "user_1"
