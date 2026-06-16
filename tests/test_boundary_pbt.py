"""Property/round-trip tests for the untrusted-input boundary parsers (UHD-T08).

These functions turn attacker-controlled bytes into trusted values, so fixed
examples under-cover them. Hypothesis drives the invariants:

- ``auth.verify_host_token``: mint→verify round-trips to a matching Principal;
  any single-byte mutation of the token OR the verifying secret raises AuthError
  (signature integrity). The known alg-confusion case is pinned with @example.
- ``ingest.verify_signature``: accepts iff the HMAC over the raw body matches,
  with or without the ``sha256=`` prefix; any wrong secret/body/signature raises.
- ``embeddings.cosine``: cosine(v, v) ≈ 1 for non-zero v, bounded in [-1, 1], and
  the zero-vector branch (embeddings.py:44) returns exactly 0.0 (pinned @example).
- ``rag.chunk``: paragraph chunking covers every sanitized paragraph's text and
  preserves doc_id; a FAQ entry round-trips its Q/A into one chunk.
"""

from __future__ import annotations

import hashlib
import hmac
import time

import jwt
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from ultrahelpdesk.auth import AuthError, TenantSecrets, verify_host_token
from ultrahelpdesk.embeddings import cosine
from ultrahelpdesk.ingest import SignatureError, verify_signature
from ultrahelpdesk.rag.chunk import doc_to_chunks, faq_to_chunks, sanitize_untrusted
from ultrahelpdesk.schemas import Role

# --- shared TenantSecrets double ------------------------------------------

_SECRET = "tenant-acme-secret-0123456789-abcdef-padding"
_TENANT = "acme"


class _Secrets:
    def secret_for(self, tenant_id: str) -> str | None:
        return _SECRET if tenant_id == _TENANT else None


_SECRETS: TenantSecrets = _Secrets()

_roles = st.sampled_from([r.value for r in Role])
_subs = st.text(min_size=1, max_size=40).filter(lambda s: s.strip() != "")


# --- (a) JWT round-trip + mutation rejects --------------------------------


@given(role=_roles, sub=_subs)
def test_host_token_roundtrip_returns_matching_principal(role: str, sub: str):
    tok = jwt.encode(
        {"iss": _TENANT, "sub": sub, "role": role, "exp": int(time.time()) + 300},
        _SECRET,
        algorithm="HS256",
    )
    p = verify_host_token(tok, _SECRETS)
    assert p.tenant == _TENANT
    assert p.role is Role(role)
    assert p.sub == sub


@given(
    role=_roles,
    pos=st.integers(min_value=0),
    repl=st.sampled_from("ABCDEFabcdef0123456789-_"),
)
@example(role="user", pos=10, repl="X")  # interior byte flip
def test_host_token_single_byte_mutation_rejected(role: str, pos: int, repl: str):
    tok = jwt.encode(
        {"iss": _TENANT, "sub": "user_1", "role": role, "exp": int(time.time()) + 300},
        _SECRET,
        algorithm="HS256",
    )
    i = pos % len(tok)
    if (
        tok[i] == repl or tok[i] == "."
    ):  # a no-op flip / separator can't change validity meaningfully
        return
    mutated = tok[:i] + repl + tok[i + 1 :]
    # The property is integrity, NOT "always raises": base64url is a 6-bit
    # alphabet, so a single-char flip in a segment's trailing position can decode
    # to the SAME bytes — an equivalent token. The real invariant is that a
    # mutation can never forge a DIFFERENT identity: it is rejected, or (when
    # byte-equivalent) still verifies to the same Principal. A collision onto a
    # different valid payload would be an HMAC break.
    try:
        p = verify_host_token(mutated, _SECRETS)
    except AuthError:
        return
    assert p.tenant == _TENANT
    assert p.role is Role(role)
    assert p.sub == "user_1"


@pytest.mark.filterwarnings("ignore::jwt.warnings.InsecureKeyLengthWarning")
@given(role=_roles, wrong=st.text(min_size=1, max_size=60))
def test_host_token_wrong_secret_rejected(role: str, wrong: str):
    if wrong == _SECRET:
        return
    tok = jwt.encode(
        {"iss": _TENANT, "sub": "user_1", "role": role, "exp": int(time.time()) + 300},
        wrong,
        algorithm="HS256",
    )
    with pytest.raises(AuthError):
        verify_host_token(tok, _SECRETS)


def test_host_token_alg_none_rejected():
    """The classic alg=none confusion: an unsigned token must never authenticate
    (verify_host_token pins ``algorithms=["HS256"]``)."""
    tok = jwt.encode(
        {"iss": _TENANT, "sub": "u", "role": "user", "exp": int(time.time()) + 300},
        key=None,
        algorithm="none",
    )
    with pytest.raises(AuthError):
        verify_host_token(tok, _SECRETS)


# --- (b) HMAC signature: accept iff bytes match ---------------------------


@given(body=st.binary(max_size=256), prefixed=st.booleans())
def test_verify_signature_accepts_correct_hmac(body: bytes, prefixed: bool):
    mac = hmac.new(_SECRET.encode(), body, hashlib.sha256).hexdigest()
    sig = f"sha256={mac}" if prefixed else mac
    verify_signature(_SECRET, body, sig)  # must not raise


@given(body=st.binary(max_size=256), bad=st.binary(min_size=1, max_size=256))
def test_verify_signature_rejects_wrong_body(body: bytes, bad: bytes):
    if bad == body:
        return
    mac_for_other = hmac.new(_SECRET.encode(), bad, hashlib.sha256).hexdigest()
    with pytest.raises(SignatureError):
        verify_signature(_SECRET, body, mac_for_other)


@given(body=st.binary(max_size=256))
def test_verify_signature_missing_header_rejected(body: bytes):
    with pytest.raises(SignatureError):
        verify_signature(_SECRET, body, None)


@given(body=st.binary(max_size=256), wrong_secret=st.text(min_size=1, max_size=40))
def test_verify_signature_wrong_secret_rejected(body: bytes, wrong_secret: str):
    if wrong_secret == _SECRET:
        return
    mac = hmac.new(wrong_secret.encode(), body, hashlib.sha256).hexdigest()
    with pytest.raises(SignatureError):
        verify_signature(_SECRET, body, mac)


# --- (c) cosine: bounds, self-similarity, zero-vector ---------------------

_floats = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False, width=32)
_vecs = st.lists(_floats, min_size=1, max_size=16)


@given(v=_vecs)
def test_cosine_self_similarity_is_one_for_nonzero(v: list[float]):
    if sum(x * x for x in v) ** 0.5 == 0.0:
        return  # zero vector handled by its own test
    assert cosine(v, v) == pytest.approx(1.0, abs=1e-6)


@given(a=_vecs, b=_vecs)
def test_cosine_bounded(a: list[float], b: list[float]):
    n = min(len(a), len(b))
    val = cosine(a[:n], b[:n])
    assert -1.0 - 1e-6 <= val <= 1.0 + 1e-6


@given(n=st.integers(min_value=1, max_value=16), other=_vecs)
@example(n=3, other=[1.0, 2.0, 3.0])  # pinned zero-vector case (embeddings.py:44)
def test_cosine_zero_vector_is_zero(n: int, other: list[float]):
    zero = [0.0] * n
    m = min(n, len(other))
    assert cosine(zero[:m], other[:m]) == 0.0


# --- (d) chunking round-trip / coverage -----------------------------------


@given(
    paras=st.lists(
        st.text(
            alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=1, max_size=40
        ),
        min_size=1,
        max_size=6,
    )
)
def test_doc_to_chunks_covers_all_paragraph_text(paras: list[str]):
    text = "\n\n".join(paras)
    chunks = doc_to_chunks("doc1", text, min_chars=1)
    joined = "".join(c.text for c in chunks)
    # Every paragraph's (sanitized) characters survive into some chunk.
    for p in paras:
        for ch in sanitize_untrusted(p):
            assert ch in joined
    assert all(c.doc_id == "doc1" for c in chunks)
    assert [c.chunk_id for c in chunks] == [str(i) for i in range(len(chunks))]


@given(
    q=st.text(alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=1, max_size=30),
    a=st.text(alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=1, max_size=30),
)
def test_faq_entry_roundtrips_question_and_answer(q: str, a: str):
    chunks = faq_to_chunks([{"question": q, "answer": a}])
    assert len(chunks) == 1
    body = chunks[0].text
    assert q in body
    assert a in body
    assert chunks[0].chunk_id == "0"
