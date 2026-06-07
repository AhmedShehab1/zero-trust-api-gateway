"""
test_oidc_stepup.py — Capstone: OIDC Discovery & Step-Up Auth
===========================================================================
NEGATIVE TEST CASES FIRST, then positive integration tests.

This is the final end-to-end integration test. It proves that cryptographic signature validation
is the ultimate gatekeeper — payload tampering is mathematically impossible.

Attack scenarios modelled:
  1.  THE EDGE — Phished credential: pwd-only token denied at /api/transfer
  2.  THE EDGE — Payload tampering: attacker injects "otp" into amr array
                  but the signature check fires BEFORE the amr check
  3.  THE EDGE — Tampered token decoded by base64-swapping the payload section
  4.  Token with empty amr array rejected at step-up endpoint
  5.  Token with only "mfa" NOT in required set ["otp","mfa","hwk"] — passes
  6.  Token with only "pwd" and "email" — still rejected (neither is otp/mfa/hwk)
  7.  Tampered amr via alg:none bypass attempt rejected
  8.  OIDC discovery: required fields all present
  9.  OIDC discovery: jwks_uri matches /jwks endpoint (C2 cross-check)
 10.  OIDC discovery: amr_values_supported lists all expected methods

Positive cases:
 11.  Step-up success: pwd+otp token accepted at /api/transfer → 200
 12.  Step-up success: pwd+mfa token accepted at /api/transfer → 200
 13.  Step-up success: hwk token accepted at /api/transfer → 200
 14.  pwd-only token DOES succeed at low-LoA endpoints (/api/accounts)
 15.  amr claim present in issued token after PKCE flow
 16.  login_methods=pwd,otp → amr:["pwd","otp"] in token
 17.  OIDC discovery endpoint is unauthenticated (no DPoP required)
 18.  Full capstone E2E: phish attempt → step-up challenge → MFA token → transfer OK
"""

from __future__ import annotations

import base64
import json
import sys
import os
import time
import urllib.parse
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jwt

from auth_server.app import app as auth_app, ISSUER, TOKEN_ENDPOINT_URI
from auth_server.resource_server import resource_app, RESOURCE_SERVER_HOST
from auth_server.crypto_engine import get_server_key_pair, issue_access_token
from auth_server.dpop_engine import (
    generate_client_keypair,
    generate_dpop_proof,
    ec_public_key_to_jwk,
    compute_jwk_thumbprint,
)
from auth_server.pkce_engine import generate_code_verifier, derive_code_challenge


# ─────────────────────────────────────────────────────────────────────────────
# Constants & helpers
# ─────────────────────────────────────────────────────────────────────────────

AUDIENCE     = "https://api.bank.example"
CLIENT_ID    = "bank-spa-client"
REDIRECT_URI = "https://app.bank.example/callback"
TRANSFER_URI = f"{RESOURCE_SERVER_HOST}/api/transfer"


def _make_auth_client():
    auth_app.config["TESTING"] = True
    return auth_app.test_client()


def _make_resource_client():
    resource_app.config["TESTING"] = True
    return resource_app.test_client()


def _pkce_get_token(
    http_client,
    login_methods: str  = "pwd",       # e.g. "pwd" or "pwd,otp"
    scope:         str  = "transfer accounts profile",
    with_dpop:     bool = True,
    priv = None,
    pub  = None,
) -> tuple[str, object, object]:
    """
    Full PKCE flow returning (access_token, priv_key, pub_key).
    login_methods is forwarded to /token as the amr mock parameter.
    """
    verifier  = generate_code_verifier()
    challenge = derive_code_challenge(verifier)

    params = {
        "response_type": "code", "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI, "state": "s7",
        "code_challenge": challenge, "code_challenge_method": "S256",
        "scope": scope,
    }
    auth_resp = http_client.get("/authorize?" + urllib.parse.urlencode(params))
    assert auth_resp.status_code == 302
    code = urllib.parse.parse_qs(
        urllib.parse.urlparse(auth_resp.headers["Location"]).query
    )["code"][0]

    if with_dpop and priv is None:
        priv, pub = generate_client_keypair()

    headers = {}
    if with_dpop:
        headers["DPoP"] = generate_dpop_proof(priv, pub, "POST", TOKEN_ENDPOINT_URI)

    tok_resp = http_client.post(
        "/token",
        json={
            "grant_type":    "authorization_code",
            "code":          code,
            "redirect_uri":  REDIRECT_URI,
            "client_id":     CLIENT_ID,
            "code_verifier": verifier,
            "login_methods": login_methods,      # Task 7: amr mock param
        },
        content_type = "application/json",
        headers      = headers,
    )
    assert tok_resp.status_code == 200, f"token failed: {tok_resp.get_json()}"
    return tok_resp.get_json()["access_token"], priv, pub


def _call_transfer(rc, token, priv, pub):
    """Fire POST /api/transfer with DPoP headers."""
    proof = generate_dpop_proof(priv, pub, "POST", TRANSFER_URI,
                                access_token=token)
    resp  = rc.post(
        "/api/transfer",
        json    = {"amount": 1000, "reference": "T001"},
        headers = {"Authorization": f"DPoP {token}", "DPoP": proof},
        content_type = "application/json",
    )
    return resp.status_code, resp.get_json()


def _issue_token_with_amr(
    subject:     str,
    permissions: list[str],
    amr:         list[str],
    priv = None,
    pub  = None,
) -> tuple[str, object, object]:
    """Directly issue a DPoP-bound token with specified amr (test shortcut)."""
    if priv is None:
        priv, pub = generate_client_keypair()
    kp         = get_server_key_pair()
    thumbprint = compute_jwk_thumbprint(ec_public_key_to_jwk(pub))
    token      = issue_access_token(
        key_pair     = kp,
        subject      = subject,
        audience     = AUDIENCE,
        permissions  = permissions,
        extra_claims = {"cnf": {"jkt": thumbprint}, "amr": amr},
    )
    return token, priv, pub


def _tamper_amr(token: str, new_amr: list[str]) -> str:
    """
    Decode a JWT payload, inject a new amr array, re-encode WITHOUT
    re-signing. The signature over the original payload becomes invalid.
    This is the exact attack from The Capstone Edge scenario.
    """
    parts = token.split(".")
    pad   = lambda s: s + "=" * (-len(s) % 4)

    payload = json.loads(base64.urlsafe_b64decode(pad(parts[1])))
    payload["amr"] = new_amr

    tampered_p = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()

    return f"{parts[0]}.{tampered_p}.{parts[2]}"   # header + TAMPERED_payload + old_sig


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES  (C1)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.ac = _make_auth_client()
        self.rc = _make_resource_client()

    # ── Attack 1: THE EDGE — Phished session (pwd only) denied at /api/transfer
    def test_edge_phished_pwd_only_token_rejected_at_transfer(self):
        """
        Attacker phishes the password, authenticates, gets a valid DPoP token.
        But their token only has amr=["pwd"] — insufficient for /api/transfer.
        The step-up guard must reject with 401 before touching business logic.
        """
        # Simulate password-only login
        token, priv, pub = _pkce_get_token(self.ac, login_methods="pwd")

        # Verify amr was embedded
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        assert claims.get("amr") == ["pwd"], f"Expected amr=['pwd'], got {claims.get('amr')}"

        # Attempt high-value transfer
        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 401, \
            f"CRITICAL: pwd-only token accepted at /api/transfer (status={status})!"
        desc = body.get("error_description", "")
        assert "step-up" in desc.lower() or "amr" in desc.lower() or \
               "required" in desc.lower(), \
            f"Error doesn't reference step-up/amr: {desc}"
        print(f"  ✓ Phished pwd-only session rejected: {desc[:70]}…")

    # ── Attack 2: THE CAPSTONE EDGE — Payload tampering (amr injection) ───────
    def test_edge_tampered_amr_payload_rejected_by_signature(self):
        """
        THE CAPSTONE EDGE:
          - Attacker has a valid pwd-only token.
          - Attacker decodes the JWT, injects "otp" into the amr array.
          - Attacker re-encodes the payload (base64url) without re-signing.
          - The JOSE signature over the ORIGINAL payload is now invalid for
            the MODIFIED payload — signature check fires BEFORE amr check.
          - Expected: 401 Signature Verification Failed (NOT a step-up error).

        This proves: the cryptographic boundary cannot be bypassed by payload
        manipulation. The amr check never executes on a tampered token.
        """
        token, priv, pub = _pkce_get_token(self.ac, login_methods="pwd")

        # Confirm original has only pwd
        original_claims = jwt.decode(token, options={"verify_signature": False},
                                     algorithms=["ES256"])
        assert original_claims["amr"] == ["pwd"]

        # Attacker's manipulation: inject "otp" into the amr array
        tampered_token = _tamper_amr(token, ["pwd", "otp"])

        # Sanity: the tampered token's decoded payload DOES show ["pwd","otp"]
        tampered_claims = jwt.decode(tampered_token,
                                     options={"verify_signature": False},
                                     algorithms=["ES256"])
        assert tampered_claims["amr"] == ["pwd", "otp"], \
            "Tampering helper broken — amr not injected"

        # The resource server must reject based on SIGNATURE, not amr content
        proof = generate_dpop_proof(priv, pub, "POST", TRANSFER_URI,
                                    access_token=tampered_token)
        resp = self.rc.post(
            "/api/transfer",
            json    = {"amount": 1000},
            headers = {
                "Authorization": f"DPoP {tampered_token}",
                "DPoP":          proof,
            },
            content_type = "application/json",
        )
        assert resp.status_code == 401, \
            "CRITICAL: Tampered amr payload was accepted!"
        body = resp.get_json()
        desc = body.get("error_description", "")

        # The error MUST be about signature/token validation, NOT step-up
        assert "signature" in desc.lower() or \
               "validation" in desc.lower() or \
               "token" in desc.lower(), \
            f"Wrong rejection reason — expected signature error, got: {desc}"
        assert "step-up" not in desc.lower(), \
            "CRITICAL: amr check ran before signature check — wrong order!"

        print(f"  ✓ Payload tampering rejected at SIGNATURE layer (not amr): {desc[:65]}…")

    # ── Attack 3: Tampered token via alg:none ─────────────────────────────────
    def test_alg_none_tampered_amr_rejected(self):
        """
        Attacker combines payload tampering WITH alg:none signature stripping.
        Both the algorithm whitelist and signature check must block this.
        """
        token, priv, pub = _pkce_get_token(self.ac, login_methods="pwd")
        parts = token.split(".")
        pad   = lambda s: s + "=" * (-len(s) % 4)

        # Replace header with alg:none
        new_header = base64.urlsafe_b64encode(
            json.dumps({"alg": "none", "typ": "JWT"}).encode()
        ).rstrip(b"=").decode()

        # Tamper payload
        payload = json.loads(base64.urlsafe_b64decode(pad(parts[1])))
        payload["amr"] = ["pwd", "otp", "mfa"]
        new_payload = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode()
        ).rstrip(b"=").decode()

        none_token = f"{new_header}.{new_payload}."

        proof = generate_dpop_proof(priv, pub, "POST", TRANSFER_URI,
                                    access_token=none_token)
        resp = self.rc.post(
            "/api/transfer",
            json    = {"amount": 1000},
            headers = {"Authorization": f"DPoP {none_token}", "DPoP": proof},
            content_type = "application/json",
        )
        assert resp.status_code == 401
        print("  ✓ alg:none + amr tamper rejected at algorithm whitelist")

    # ── Attack 4: Empty amr array at step-up endpoint ─────────────────────────
    def test_empty_amr_rejected_at_transfer(self):
        """A token with amr=[] fails the step-up check."""
        token, priv, pub = _issue_token_with_amr(
            "user-x", ["transfer:funds"], amr=[]
        )
        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 401
        print("  ✓ Empty amr=[] rejected at /api/transfer step-up gate")

    # ── Attack 5: pwd + email — not in required set ───────────────────────────
    def test_pwd_and_email_amr_rejected(self):
        """
        A user who authenticated with password + email OTP (not TOTP/HOTP)
        must still be rejected if "email" is not in the required AMR set.
        Only ["otp", "mfa", "hwk"] are accepted for transfers.
        """
        token, priv, pub = _issue_token_with_amr(
            "user-y", ["transfer:funds"], amr=["pwd", "email"]
        )
        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 401
        print("  ✓ amr=['pwd','email'] (not in required set) rejected")

    # ── Attack 6: Missing amr claim entirely ──────────────────────────────────
    def test_missing_amr_claim_rejected(self):
        """A token with no amr claim cannot satisfy the step-up requirement."""
        priv, pub  = generate_client_keypair()
        kp         = get_server_key_pair()
        tp         = compute_jwk_thumbprint(ec_public_key_to_jwk(pub))
        # Issue token WITHOUT amr claim
        token      = issue_access_token(
            kp, "user-z", AUDIENCE,
            permissions  = ["transfer:funds"],
            extra_claims = {"cnf": {"jkt": tp}},   # no amr key at all
        )
        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 401
        print("  ✓ Missing amr claim entirely rejected at step-up gate")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.ac = _make_auth_client()
        self.rc = _make_resource_client()

    # ── Test 11: OIDC Discovery — required fields ─────────────────────────────
    def test_oidc_discovery_required_fields_present(self):
        """
        Component Validation (— OIDC Discovery):
          GET /.well-known/openid-configuration → required fields present.
        """
        resp = self.ac.get("/.well-known/openid-configuration")
        assert resp.status_code == 200
        doc = resp.get_json()

        required_fields = [
            "issuer",
            "authorization_endpoint",
            "token_endpoint",
            "jwks_uri",
        ]
        for field in required_fields:
            assert field in doc, f"Missing required OIDC field: '{field}'"

        assert doc["issuer"]                == ISSUER
        assert "authorize" in doc["authorization_endpoint"]
        assert "token"     in doc["token_endpoint"]
        assert "jwks"      in doc["jwks_uri"]

        print(f"  ✓ OIDC discovery: all required fields present, issuer={doc['issuer']}")

    # ── Test 12: OIDC Discovery — jwks_uri resolves ───────────────────────────
    def test_oidc_discovery_jwks_uri_resolves(self):
        """
        The jwks_uri advertised in the OIDC discovery document must
        point to the /jwks endpoint that serves the actual public key.
        A Resource Server bootstrapping from OIDC can discover the key
        purely from the issuer URL — no hard-coded configuration needed.
        """
        # Fetch discovery doc
        disco_resp = self.ac.get("/.well-known/openid-configuration")
        jwks_uri   = disco_resp.get_json()["jwks_uri"]

        # jwks_uri path must work on our auth server
        # Extract just the path component
        from urllib.parse import urlparse
        path      = urlparse(jwks_uri).path
        jwks_resp = self.ac.get(path)
        assert jwks_resp.status_code == 200

        keys = jwks_resp.get_json().get("keys", [])
        assert len(keys) >= 1
        assert keys[0]["kty"] == "EC"
        assert keys[0]["alg"] == "ES256"
        print(f"  ✓ jwks_uri resolves to EC/ES256 key (kid={keys[0]['kid'][:8]}…)")

    # ── Test 13: OIDC Discovery — amr_values_supported ───────────────────────
    def test_oidc_discovery_amr_values_supported(self):
        """The discovery document must advertise all supported AMR values."""
        resp = self.ac.get("/.well-known/openid-configuration")
        doc  = resp.get_json()

        assert "amr_values_supported" in doc
        supported = doc["amr_values_supported"]
        for expected_amr in ["pwd", "otp", "mfa", "hwk"]:
            assert expected_amr in supported, \
                f"'{expected_amr}' missing from amr_values_supported"
        print(f"  ✓ amr_values_supported: {supported}")

    # ── Test 14: OIDC discovery is unauthenticated ────────────────────────────
    def test_oidc_discovery_requires_no_auth(self):
        """Discovery document must be publicly accessible without any token."""
        resp = self.ac.get("/.well-known/openid-configuration")
        assert resp.status_code == 200
        # No Authorization header needed — this is a public document
        print("  ✓ /.well-known/openid-configuration accessible without auth")

    # ── Test 15: Step-up SUCCESS — pwd+otp token accepted at /api/transfer ────
    def test_step_up_pwd_otp_token_accepted_at_transfer(self):
        """
        Component Validation (— Step-Up):
          User completes MFA (password + OTP) → token amr=["pwd","otp"]
          → /api/transfer accepts the request.
        """
        token, priv, pub = _pkce_get_token(self.ac, login_methods="pwd,otp")

        # Verify amr was embedded
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        assert "otp" in claims.get("amr", [])

        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 200, f"Step-up token rejected: {body}"
        assert body["status"] == "transfer_accepted"
        print(f"  ✓ Step-up success: amr=['pwd','otp'] → /api/transfer → 200")

    # ── Test 16: Step-up SUCCESS — mfa token ─────────────────────────────────
    def test_step_up_mfa_token_accepted(self):
        """A token with amr=["mfa"] alone is sufficient for /api/transfer."""
        token, priv, pub = _issue_token_with_amr(
            "user-mfa", ["transfer:funds"], amr=["mfa"]
        )
        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 200
        print("  ✓ amr=['mfa'] accepted at /api/transfer")

    # ── Test 17: Step-up SUCCESS — hwk (hardware key) ────────────────────────
    def test_step_up_hwk_token_accepted(self):
        """Hardware key (FIDO2/WebAuthn) satisfies the step-up requirement."""
        token, priv, pub = _issue_token_with_amr(
            "user-fido", ["transfer:funds"], amr=["hwk"]
        )
        status, body = _call_transfer(self.rc, token, priv, pub)
        assert status == 200
        print("  ✓ amr=['hwk'] (hardware key) accepted at /api/transfer")

    # ── Test 18: pwd-only token DOES work at low-LoA endpoints ───────────────
    def test_pwd_only_token_accepted_at_low_loa_endpoint(self):
        """
        A pwd-only token must still work for endpoints that don't require
        step-up (e.g. /api/accounts). The step-up guard is selective.
        """
        token, priv, pub = _issue_token_with_amr(
            "user-alice", ["read:accounts"], amr=["pwd"]
        )
        uri   = f"{RESOURCE_SERVER_HOST}/api/accounts/acc-alice-001"
        proof = generate_dpop_proof(priv, pub, "GET", uri, access_token=token)
        resp  = self.rc.get(
            "/api/accounts/acc-alice-001",
            headers={"Authorization": f"DPoP {token}", "DPoP": proof},
        )
        # /api/accounts doesn't require MFA — pwd-only token should work
        # (ABAC check passes because user-alice owns acc-alice-001)
        assert resp.status_code == 200
        print("  ✓ pwd-only token accepted at /api/accounts (low-LoA endpoint)")

    # ── Test 19: amr claim present in PKCE-issued token ───────────────────────
    def test_amr_claim_present_in_pkce_token(self):
        """The amr claim must be present and non-empty in PKCE-issued tokens."""
        token, _, _ = _pkce_get_token(self.ac, login_methods="pwd")
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        assert "amr" in claims, "amr claim missing from issued token!"
        assert isinstance(claims["amr"], list)
        assert len(claims["amr"]) >= 1
        print(f"  ✓ amr claim in PKCE token: {claims['amr']}")

    # ── Test 20: login_methods=pwd,otp → amr:["pwd","otp"] ───────────────────
    def test_login_methods_maps_to_amr_claim_correctly(self):
        """login_methods parameter must map exactly to amr claim values."""
        token, _, _ = _pkce_get_token(self.ac, login_methods="pwd,otp")
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        amr = claims.get("amr", [])
        assert "pwd" in amr and "otp" in amr, \
            f"Expected ['pwd','otp'], got {amr}"
        print(f"  ✓ login_methods='pwd,otp' → amr={amr} in token")

    # ── Test 21: CAPSTONE E2E — Phish → Step-up challenge → MFA → Transfer ───
    def test_capstone_e2e_phish_stepup_mfa_transfer(self):
        """
        FULL END-TO-END INTEGRATION TEST:

        Phase 1 (The Phish):
          - Attacker authenticates with stolen password only.
          - Attempts /api/transfer → 401 step-up required.

        Phase 2 (Step-Up):
          - User (or "attacker with phone" scenario) completes OTP challenge.
          - Gets a new token with amr=["pwd","otp"].

        Phase 3 (High-Value Transfer):
          - Step-up token used for /api/transfer → 200 OK.

        Phase 4 (Signature Tamper Proof):
          - Attacker tries to take the pwd-only token and inject "otp".
          - Signature validation rejects before amr is read.
        """
        priv, pub = generate_client_keypair()

        # Phase 1: pwd-only attempt
        token_pwd, _, _ = _pkce_get_token(
            self.ac, login_methods="pwd", priv=priv, pub=pub
        )
        status1, body1 = _call_transfer(self.rc, token_pwd, priv, pub)
        assert status1 == 401
        assert "step-up" in body1["error_description"].lower() or \
               "amr" in body1["error_description"].lower() or \
               "required" in body1["error_description"].lower()

        # Phase 2: User completes OTP — gets a step-up token
        # (New PKCE flow with MFA, new keypair for the new session)
        priv2, pub2 = generate_client_keypair()
        token_mfa, _, _ = _pkce_get_token(
            self.ac, login_methods="pwd,otp", priv=priv2, pub=pub2
        )
        mfa_claims = jwt.decode(token_mfa, options={"verify_signature": False},
                                algorithms=["ES256"])
        assert "otp" in mfa_claims["amr"]

        # Phase 3: High-value transfer succeeds
        status2, body2 = _call_transfer(self.rc, token_mfa, priv2, pub2)
        assert status2 == 200, f"Step-up transfer failed: {body2}"
        assert body2["status"] == "transfer_accepted"

        # Phase 4: Attacker tampers the pwd token → signature rejection
        tampered = _tamper_amr(token_pwd, ["pwd", "otp"])
        proof_tampered = generate_dpop_proof(priv, pub, "POST", TRANSFER_URI,
                                             access_token=tampered)
        resp_tampered = self.rc.post(
            "/api/transfer",
            json    = {"amount": 1000},
            headers = {
                "Authorization": f"DPoP {tampered}",
                "DPoP":          proof_tampered,
            },
            content_type = "application/json",
        )
        assert resp_tampered.status_code == 401
        desc_t = resp_tampered.get_json()["error_description"]
        assert "step-up" not in desc_t.lower(), \
            "CRITICAL: amr was read on a tampered token (signature check failed first)"

        print(
            "\n  ═══ CAPSTONE E2E COMPLETE ═══\n"
            f"  Phase 1 (Phish):     pwd-only → 401 ({body1['error_description'][:45]}…)\n"
            f"  Phase 2 (Step-Up):   MFA token issued, amr={mfa_claims['amr']}\n"
            f"  Phase 3 (Transfer):  step-up token → 200 transfer_accepted\n"
            f"  Phase 4 (Tamper):    injected amr → 401 signature rejected\n"
            "  ✓ Zero-Trust Gateway: cryptographic boundaries cannot be bypassed"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Direct runner
# ─────────────────────────────────────────────────────────────────────────────

def _run_all():
    test_classes = [TestNegativeCases, TestPositiveCases]
    total = passed = failed = 0

    for cls in test_classes:
        instance = cls()
        methods  = [m for m in dir(instance) if m.startswith("test_")]
        section  = cls.__name__.replace("Test", "")
        print(f"\n{'─'*70}")
        print(f" {section}")
        print(f"{'─'*70}")
        for method_name in methods:
            total += 1
            if hasattr(instance, "setup_method"):
                instance.setup_method()
            try:
                getattr(instance, method_name)()
                passed += 1
            except AssertionError as e:
                failed += 1
                print(f"  ✗ {method_name}\n    FAILED: {e}")
            except Exception as e:
                failed += 1
                import traceback
                print(f"  ✗ {method_name}\n    ERROR: {type(e).__name__}: {e}")
                traceback.print_exc()

    print(f"\n{'═'*70}")
    print(f" OIDC STEP-UP RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*70}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    