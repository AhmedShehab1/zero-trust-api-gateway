"""
test_crypto_engine.py — Security-First Cryptographic Engine Test Suite
================================================================
NEGATIVE TEST CASES FIRST, then positive assertions.

Attack scenarios covered:
  1. alg:none attack         — strip signature and set alg to "none"
  2. HS256 downgrade attack  — sign with HMAC secret using same kid
  3. Expired token evasion   — manually craft a token with past exp
  4. Missing jti             — token without a unique ID
  5. Wrong audience          — token issued for a different service
  6. Tampered payload        — flip a claim without re-signing
  7. Empty/garbage input     — crash/exception safety

Positive cases:
  8. JWKS endpoint returns correct structure
  9. Issued token decodes cleanly and contains all required claims
 10. kid in token header matches kid in JWKS
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid
import sys
import os

# Allow running as: python -m tests.test_crypto_engine from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jwt
from cryptography.hazmat.primitives.asymmetric.ec import generate_private_key, SECP256R1
from auth_server.crypto_engine import (
    ES256KeyPair,
    issue_access_token,
    validate_access_token,
    get_server_key_pair,
    TokenValidationError,
    ISSUER,
    ALLOWED_ALGORITHMS,
    _b64url,
    _constant_time_alg_check,
)
from auth_server.app import app as flask_app


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

AUDIENCE = "https://api.bank.example"
SUBJECT  = "user_001"

def fresh_key_pair() -> ES256KeyPair:
    return ES256KeyPair()

def _forge_hs256_token(kid: str, payload: dict) -> str:
    """
    Build an HS256 token that claims the same kid as our ES256 key.
    This is the exact attack described in The Core Threat Model.
    """
    header  = {"alg": "HS256", "typ": "JWT", "kid": kid}
    h_enc   = _b64url(json.dumps(header, separators=(",", ":")).encode())
    p_enc   = _b64url(json.dumps(payload, separators=(",", ":")).encode())
    sig_input = f"{h_enc}.{p_enc}".encode()
    # Use a trivially guessable HMAC secret
    sig     = hmac.new(b"attacker-secret", sig_input, hashlib.sha256).digest()
    return f"{h_enc}.{p_enc}.{_b64url(sig)}"


def _forge_alg_none_token(payload: dict) -> str:
    """
    Craft a token with alg:none — the classic signature-stripping attack.
    """
    header  = {"alg": "none", "typ": "JWT"}
    h_enc   = _b64url(json.dumps(header, separators=(",", ":")).encode())
    p_enc   = _b64url(json.dumps(payload, separators=(",", ":")).encode())
    # alg:none has an empty signature segment
    return f"{h_enc}.{p_enc}."


def _tamper_payload(token: str) -> str:
    """
    Decode the token, mutate a claim, and re-encode WITHOUT re-signing.
    The signature will now be invalid for the modified payload.
    """
    parts  = token.split(".")
    # Add padding back for base64 decode
    pad    = lambda s: s + "=" * (-len(s) % 4)
    claims = json.loads(base64.urlsafe_b64decode(pad(parts[1])))
    claims["sub"] = "attacker_9999"  # tamper the subject
    new_p  = _b64url(json.dumps(claims, separators=(",", ":")).encode())
    return f"{parts[0]}.{new_p}.{parts[2]}"  # keep original signature


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES (C1 — The Security Unit Test Mandate)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.kp      = fresh_key_pair()
        self.valid   = issue_access_token(self.kp, SUBJECT, AUDIENCE)
        now          = int(time.time())
        self.base_payload = {
            "iss": ISSUER, "sub": SUBJECT, "aud": AUDIENCE,
            "exp": now + 3600, "nbf": now, "iat": now,
            "jti": str(uuid.uuid4()),
        }

    # ── Attack 1: alg:none ────────────────────────────────────────────────────
    def test_alg_none_is_rejected(self):
        """
        A token with alg:none must NEVER be accepted.
        Without this check an attacker can forge any payload.
        """
        forged = _forge_alg_none_token(self.base_payload)
        result = run_validation(forged, self.kp.public_key, AUDIENCE)
        assert result["valid"] is False, "CRITICAL: alg:none token was accepted!"
        print(f"  ✓ alg:none rejected — {result['error']}")

    # ── Attack 2: HS256 downgrade with same kid ───────────────────────────────
    def test_hs256_downgrade_same_kid_is_rejected(self):
        """
        The Edge : attacker crafts HS256 token using our kid.
        Must be rejected at the algorithm whitelist stage.
        """
        forged = _forge_hs256_token(self.kp.kid, self.base_payload)
        result = run_validation(forged, self.kp.public_key, AUDIENCE)
        assert result["valid"] is False, "CRITICAL: HS256 downgrade accepted!"
        print(f"  ✓ HS256 downgrade rejected — {result['error']}")

    # ── Attack 3: Expired token presented as valid ────────────────────────────
    def test_expired_token_is_rejected(self):
        """
        A token whose exp is in the past must be rejected.
        """
        now = int(time.time())
        expired_payload = {**self.base_payload, "exp": now - 3600, "nbf": now - 7200}
        # We need to sign it properly so only exp fails, not the signature
        expired_token = jwt.encode(
            expired_payload,
            key=self.kp.private_key,
            algorithm="ES256",
            headers={"kid": self.kp.kid, "typ": "JWT"},
        )
        result = run_validation(expired_token, self.kp.public_key, AUDIENCE)
        assert result["valid"] is False
        assert "expired" in result["error"].lower() or "exp" in result["error"].lower()
        print(f"  ✓ Expired token rejected — {result['error']}")

    # ── Attack 4: Missing jti ─────────────────────────────────────────────────
    def test_missing_jti_is_rejected(self):
        """
        A token without a jti cannot be used for replay detection.
        Our validator must reject it outright.
        """
        no_jti_payload = {k: v for k, v in self.base_payload.items() if k != "jti"}
        no_jti_token   = jwt.encode(
            no_jti_payload,
            key=self.kp.private_key,
            algorithm="ES256",
            headers={"kid": self.kp.kid, "typ": "JWT"},
        )
        result = run_validation(no_jti_token, self.kp.public_key, AUDIENCE)
        assert result["valid"] is False
        print(f"  ✓ Missing jti rejected — {result['error']}")

    # ── Attack 5: Wrong audience ──────────────────────────────────────────────
    def test_wrong_audience_is_rejected(self):
        """
        A token issued for a different service must not be accepted by ours.
        Prevents token re-use across service boundaries.
        """
        wrong_aud_token = issue_access_token(self.kp, SUBJECT, "https://evil.example")
        result = run_validation(wrong_aud_token, self.kp.public_key, AUDIENCE)
        assert result["valid"] is False
        print(f"  ✓ Wrong audience rejected — {result['error']}")

    # ── Attack 6: Tampered payload (broken signature) ─────────────────────────
    def test_tampered_payload_is_rejected(self):
        """
        A payload modified after signing must fail signature verification.
        This blocks privilege escalation by claim mutation.
        """
        tampered = _tamper_payload(self.valid)
        result   = run_validation(tampered, self.kp.public_key, AUDIENCE)
        assert result["valid"] is False
        print(f"  ✓ Tampered payload rejected — {result['error']}")

    # ── Attack 7: Garbage/empty input ─────────────────────────────────────────
    def test_garbage_input_does_not_crash(self):
        """
        Arbitrary bytes must never cause an unhandled exception.
        """
        for garbage in ["", "not.a.jwt", "aaaa.bbbb.cccc", "!!!invalid!!!"]:
            result = run_validation(garbage, self.kp.public_key, AUDIENCE)
            assert result["valid"] is False
        print("  ✓ Garbage inputs all safely rejected")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.kp = fresh_key_pair()

    def test_issue_and_validate_round_trip(self):
        """A freshly issued token must decode cleanly."""
        token  = issue_access_token(self.kp, SUBJECT, AUDIENCE)
        result = run_validation(token, self.kp.public_key, AUDIENCE)
        assert result["valid"] is True, f"Token rejected: {result.get('error')}"
        claims = result["claims"]
        assert claims["sub"] == SUBJECT
        assert claims["iss"] == ISSUER
        assert "jti" in claims and len(claims["jti"]) == 36  # UUID format
        assert "exp" in claims
        assert "nbf" in claims
        assert "iat" in claims
        print(f"  ✓ Round-trip issued/validated. jti={claims['jti'][:8]}…")

    def test_algorithm_is_es256(self):
        """The token header must declare ES256."""
        token  = issue_access_token(self.kp, SUBJECT, AUDIENCE)
        header = jwt.get_unverified_header(token)
        assert header["alg"] == "ES256"
        print(f"  ✓ alg is ES256")

    def test_kid_matches_jwks(self):
        """The kid in the issued token must match the kid in the JWKS."""
        token  = issue_access_token(self.kp, SUBJECT, AUDIENCE)
        header = jwt.get_unverified_header(token)
        jwk    = self.kp.public_jwk()
        assert header["kid"] == jwk["kid"]
        print(f"  ✓ kid match confirmed — kid={jwk['kid'][:8]}…")

    def test_permissions_claim_present_when_supplied(self):
        """Custom permissions claim must appear in token payload."""
        perms  = ["read:accounts", "transfer:funds"]
        token  = issue_access_token(self.kp, SUBJECT, AUDIENCE, permissions=perms)
        result = run_validation(token, self.kp.public_key, AUDIENCE)
        assert result["claims"]["permissions"] == perms
        print(f"  ✓ Permissions claim: {perms}")

    def test_each_issued_token_has_unique_jti(self):
        """jti must be unique across multiple issuances."""
        jtis = {
            jwt.decode(
                issue_access_token(self.kp, SUBJECT, AUDIENCE),
                options={"verify_signature": False},
                algorithms=["ES256"],
            )["jti"]
            for _ in range(100)
        }
        assert len(jtis) == 100, "jti collision detected!"
        print("  ✓ 100 tokens — 100 unique jti values")

    def test_constant_time_alg_check_accepts_es256(self):
        assert _constant_time_alg_check("ES256") is True
        print("  ✓ _constant_time_alg_check correctly accepts ES256")

    def test_constant_time_alg_check_rejects_others(self):
        for bad_alg in ["HS256", "RS256", "none", "", "ES384", "EdDSA"]:
            assert _constant_time_alg_check(bad_alg) is False, \
                f"Algorithm '{bad_alg}' was incorrectly accepted!"
        print("  ✓ _constant_time_alg_check rejects all non-ES256 algorithms")


# ─────────────────────────────────────────────────────────────────────────────
# FLASK HTTP Integration Tests  (Component Validation)
# ─────────────────────────────────────────────────────────────────────────────

class TestFlaskEndpoints:

    def setup_method(self):
        flask_app.config["TESTING"] = True
        self.client = flask_app.test_client()

    def test_jwks_returns_keys_array(self):
        """
        Component Validation: GET /jwks → JSON with a `keys` array.
        """
        resp = self.client.get("/jwks")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "keys" in data
        assert len(data["keys"]) >= 1
        key = data["keys"][0]
        # Validate required JWK fields per RFC 7517
        for field in ("kty", "crv", "x", "y", "use", "alg", "kid"):
            assert field in key, f"Missing JWK field: {field}"
        assert key["kty"]  == "EC"
        assert key["crv"]  == "P-256"
        assert key["use"]  == "sig"
        assert key["alg"]  == "ES256"
        print(f"  ✓ /jwks: keys array returned, kid={key['kid'][:8]}…")

    def test_jwks_does_not_expose_private_key(self):
        """
        The JWKS response must NOT contain the private key scalar 'd'.
        """
        resp = self.client.get("/jwks")
        data = resp.get_json()
        for key in data["keys"]:
            assert "d" not in key, "CRITICAL: Private key 'd' exposed in JWKS!"
        print("  ✓ Private key 'd' absent from JWKS — C2 satisfied")

    def test_demo_token_issuance(self):
        """POST /token/demo → Access Token with ES256 header."""
        resp = self.client.post(
            "/token/demo",
            json={"sub": "user_1", "aud": AUDIENCE, "permissions": ["read:accounts"]},
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "access_token" in data
        header = jwt.get_unverified_header(data["access_token"])
        assert header["alg"] == "ES256"
        print(f"  ✓ /token/demo issued ES256 token")

    def test_validate_rejects_hs256_token_via_http(self):
        """
        The Edge (HTTP level): POST /token/validate with HS256 token → 401.
        """
        kp       = get_server_key_pair()
        now      = int(time.time())
        payload  = {
            "iss": ISSUER, "sub": "attacker", "aud": AUDIENCE,
            "exp": now + 3600, "nbf": now, "iat": now,
            "jti": str(uuid.uuid4()),
        }
        forged   = _forge_hs256_token(kp.kid, payload)
        resp     = self.client.post(
            "/token/validate",
            json={"token": forged, "aud": AUDIENCE},
            content_type="application/json",
        )
        assert resp.status_code == 401
        data = resp.get_json()
        assert data["valid"] is False
        print(f"  ✓ HTTP: HS256 downgrade rejected — {data['error']}")


# ─────────────────────────────────────────────────────────────────────────────
# Runner helpers
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(token, public_key, audience) -> dict:
    """Thin wrapper so test assertions stay readable."""
    try:
        claims = validate_access_token(token, public_key, audience)
        return {"valid": True, "claims": claims}
    except TokenValidationError as exc:
        return {"valid": False, "error": str(exc)}
    except Exception as exc:
        return {"valid": False, "error": f"Unexpected exception: {exc}"}


# ─────────────────────────────────────────────────────────────────────────────
# Direct runner (python tests/test_crypto_engine.py)
# ─────────────────────────────────────────────────────────────────────────────

def _run_all():
    test_classes = [TestNegativeCases, TestPositiveCases, TestFlaskEndpoints]
    total = passed = failed = 0

    for cls in test_classes:
        instance = cls()
        methods  = [m for m in dir(instance) if m.startswith("test_")]
        section  = cls.__name__.replace("Test", "")
        print(f"\n{'─'*60}")
        print(f" {section}")
        print(f"{'─'*60}")
        for method_name in methods:
            total += 1
            if hasattr(instance, "setup_method"):
                instance.setup_method()
            try:
                getattr(instance, method_name)()
                passed += 1
            except AssertionError as e:
                failed += 1
                print(f"  ✗ {method_name} FAILED: {e}")
            except Exception as e:
                failed += 1
                print(f"  ✗ {method_name} ERROR: {type(e).__name__}: {e}")

    print(f"\n{'═'*60}")
    print(f" CRYPTOGRAPHIC ENGINE RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*60}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    