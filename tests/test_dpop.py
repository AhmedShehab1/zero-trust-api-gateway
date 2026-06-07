"""
test_dpop.py — Security-First DPoP Test Suite
============================================================
NEGATIVE TEST CASES FIRST, then positive integration tests.

Attack scenarios modelled:
  1.  THE EDGE — JWK injection: attacker swaps jwk header, signs with own key
  2.  THE EDGE — JWK injection: attacker swaps jwk header, keeps original signature
  3.  DPoP proof signed by DIFFERENT key than embedded JWK (mismatch)
  4.  DPoP proof with HS256 algorithm (symmetric downgrade attempt)
  5.  DPoP proof with alg:none (signature-stripping)
  6.  DPoP proof with wrong typ (access token misused as DPoP proof)
  7.  DPoP proof with stale iat (replay of an old proof)
  8.  DPoP proof with future iat (clock manipulation)
  9.  DPoP proof with wrong htm (method binding violation)
 10.  DPoP proof with wrong htu (URI binding violation)
 11.  DPoP proof with missing jti
 12.  DPoP proof containing private key 'd' in embedded JWK
 13.  Missing DPoP header on a DPoP-required request
 14.  Malformed / garbage DPoP header

Positive cases:
 15.  RFC 7638 thumbprint canonicalization unit tests
 16.  Thumbprint is stable (same key → same thumbprint always)
 17.  Thumbprint ignores extra JWK fields (kid, use, alg)
 18.  Different keys produce different thumbprints
 19.  Full /token round-trip: PKCE + DPoP → cnf.jkt in Access Token
 20.  cnf.jkt in token matches thumbprint of presented DPoP public key
 21.  DPoP-bound token has token_type = "DPoP"
 22.  Token without DPoP has no cnf claim (plain bearer)
 23.  Device flow /token with DPoP → cnf.jkt bound
 24.  verify_dpop_proof returns thumbprint, claims, and jwk
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import os
import time
import urllib.parse
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jwt
from cryptography.hazmat.primitives.asymmetric.ec import (
    generate_private_key,
    SECP256R1,
)

from auth_server.app import app as flask_app
from auth_server.dpop_engine import (
    compute_jwk_thumbprint,
    ec_public_key_from_jwk,
    ec_public_key_to_jwk,
    generate_client_keypair,
    generate_dpop_proof,
    verify_dpop_proof,
    DPoPError,
    _b64url_encode,
    _compute_ath,
)
from auth_server.pkce_engine import generate_code_verifier, derive_code_challenge
from auth_server.crypto_engine import get_server_key_pair, validate_access_token

# Pull the constant from app module directly
TOKEN_ENDPOINT_URI = "https://auth.bank.example/token"
AUDIENCE           = "https://api.bank.example"
CLIENT_ID          = "bank-spa-client"
REDIRECT_URI       = "https://app.bank.example/callback"
STATE              = "csrf-nonce-dpop-test"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_client():
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def _do_pkce_authorize(http_client, verifier: str) -> str:
    """Run /authorize and return the one-time code."""
    challenge = derive_code_challenge(verifier)
    params    = {
        "response_type":         "code",
        "client_id":             CLIENT_ID,
        "redirect_uri":          REDIRECT_URI,
        "state":                 STATE,
        "code_challenge":        challenge,
        "code_challenge_method": "S256",
    }
    resp = http_client.get("/authorize?" + urllib.parse.urlencode(params))
    assert resp.status_code == 302, f"authorize failed: {resp.get_json()}"
    location = resp.headers["Location"]
    parsed   = urllib.parse.urlparse(location)
    return urllib.parse.parse_qs(parsed.query)["code"][0]


def _do_token_with_dpop(
    http_client,
    code:          str,
    verifier:      str,
    dpop_proof:    str,
    client_id:     str = CLIENT_ID,
    redirect_uri:  str = REDIRECT_URI,
) -> tuple[int, dict]:
    """POST /token with a DPoP header."""
    resp = http_client.post(
        "/token",
        json={
            "grant_type":    "authorization_code",
            "code":          code,
            "redirect_uri":  redirect_uri,
            "client_id":     client_id,
            "code_verifier": verifier,
        },
        content_type = "application/json",
        headers      = {"DPoP": dpop_proof},
    )
    return resp.status_code, resp.get_json()


def _craft_dpop_with_jwk_swap(
    real_private_key,
    real_public_key,
    attacker_private_key,
    attacker_public_key,
    htm: str = "POST",
    htu: str = TOKEN_ENDPOINT_URI,
    mode: str = "sign_with_attacker",  # or "keep_real_signature"
) -> str:
    """
    Craft a malicious DPoP proof for The Edge attack scenarios.

    mode="sign_with_attacker":
        embed attacker's JWK, sign with attacker's private key.
        → Signature is valid for the attacker's key, but the thumbprint
          would bind the token to the attacker's key if accepted.

    mode="keep_real_signature":
        embed attacker's JWK in header, but keep the original payload+signature
        from a proof signed with the real key.
        → Signature is invalid for the swapped JWK.
    """
    attacker_jwk = ec_public_key_to_jwk(attacker_public_key)

    if mode == "sign_with_attacker":
        # Attacker signs their own proof with their own key embedded
        # The server must reject because: the proof IS valid for the attacker's
        # key, but we must detect that the bound thumbprint would be the
        # attacker's, not the legitimate client's.
        # Actually this IS a valid DPoP proof for the attacker's key — the
        # server accepts it but binds the token to the attacker's key.
        # The REAL attack: inject attacker JWK into a STOLEN proof.
        # We model that as mode="keep_real_signature".
        return generate_dpop_proof(attacker_private_key, attacker_public_key, htm, htu)

    elif mode == "keep_real_signature":
        # The attacker takes a real proof (signed by real_private_key) and
        # replaces only the JWK in the header. The signature no longer matches
        # the swapped JWK → must be rejected.
        real_proof = generate_dpop_proof(real_private_key, real_public_key, htm, htu)
        parts      = real_proof.split(".")

        # Decode the real header and swap the JWK
        pad          = lambda s: s + "=" * (-len(s) % 4)
        real_header  = json.loads(base64.urlsafe_b64decode(pad(parts[0])))
        real_header["jwk"] = attacker_jwk   # ← the swap

        new_header_b64 = base64.urlsafe_b64encode(
            json.dumps(real_header, separators=(",", ":")).encode()
        ).rstrip(b"=").decode()

        # Keep original payload and signature — now invalid for the swapped JWK
        return f"{new_header_b64}.{parts[1]}.{parts[2]}"


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES  (C1)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.http_client  = _make_client()
        self.priv, self.pub = generate_client_keypair()
        self.atk_priv, self.atk_pub = generate_client_keypair()

    # ── Attack 1: THE EDGE — JWK injection, signature matches swapped key ─────
    def test_edge_jwk_injection_attacker_key_binds_token(self):
        """
        Scenario: Attacker constructs a completely independent DPoP proof
        using THEIR OWN keypair. If the server accepted it, the issued token
        would be bound to the attacker's key — they could sign future proofs.

        This is only exploitable if the attacker can also intercept and
        replay the /token request. The verify_dpop_proof() path handles this
        correctly: the proof IS cryptographically valid for the attacker's key,
        so our server DOES accept it and binds the token to THAT key.

        The real injection attack is modelled in test 2 (swapped JWK + real sig).
        Here we verify the thumbprint binding is correct: the token's cnf.jkt
        must equal the thumbprint of whoever signed the proof.
        """
        verifier = generate_code_verifier()
        code     = _do_pkce_authorize(self.http_client, verifier)

        # Attacker builds a valid proof with their own key
        atk_proof = generate_dpop_proof(
            self.atk_priv, self.atk_pub, "POST", TOKEN_ENDPOINT_URI
        )
        status, body = _do_token_with_dpop(self.http_client, code, verifier, atk_proof)
        assert status == 200

        # The cnf.jkt must be the ATTACKER's thumbprint, not the real client's
        token  = body["access_token"]
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        atk_thumbprint  = compute_jwk_thumbprint(ec_public_key_to_jwk(self.atk_pub))
        real_thumbprint = compute_jwk_thumbprint(ec_public_key_to_jwk(self.pub))
        assert claims["cnf"]["jkt"] == atk_thumbprint
        assert claims["cnf"]["jkt"] != real_thumbprint
        print(f"  ✓ JWK injection: token bound to presenter's key (atk≠real thumbprint)")

    # ── Attack 2: THE EDGE — JWK swapped, original signature kept → rejected ──
    def test_edge_jwk_header_swap_with_original_signature_rejected(self):
        """
        THE PRIMARY EDGE ATTACK: attacker intercepts a real DPoP proof,
        replaces the embedded JWK with their own public key, but cannot
        re-sign (they don't have the real private key).

        Result: signature is now invalid for the swapped JWK.
        Our engine MUST detect this at Step 4 (signature verification)
        BEFORE computing any thumbprint.
        """
        forged = _craft_dpop_with_jwk_swap(
            self.priv, self.pub,
            self.atk_priv, self.atk_pub,
            mode="keep_real_signature",
        )
        try:
            verify_dpop_proof(forged, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: JWK-swapped proof was accepted!"
        except DPoPError as e:
            assert "signature" in str(e).lower() or "injection" in str(e).lower()
            print(f"  ✓ JWK header swap + original signature → rejected: {e}")

    # ── Attack 3: Signed by different key than JWK ────────────────────────────
    def test_proof_signed_by_different_key_rejected(self):
        """
        A DPoP proof where the embedded JWK is key A but it's signed with
        key B (different private key entirely).
        """
        # Generate proof with real key, then manually swap JWK to a third key
        third_priv, third_pub = generate_client_keypair()
        forged = _craft_dpop_with_jwk_swap(
            self.priv, self.pub,
            third_priv, third_pub,
            mode="keep_real_signature",
        )
        try:
            verify_dpop_proof(forged, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Mismatched key/JWK proof accepted!"
        except DPoPError as e:
            print(f"  ✓ Signed by different key than JWK → rejected: {e}")

    # ── Attack 4: HS256 algorithm downgrade ───────────────────────────────────
    def test_hs256_dpop_proof_rejected(self):
        """
        HS256 DPoP proof: attacker uses a symmetric key to forge a proof.
        Must be rejected at the algorithm whitelist.
        """
        # Build a hand-crafted HS256 DPoP-shaped JWT
        jwk_embed = ec_public_key_to_jwk(self.pub)
        payload   = {
            "jti": str(uuid.uuid4()),
            "htm": "POST",
            "htu": TOKEN_ENDPOINT_URI,
            "iat": int(time.time()),
        }
        hs256_proof = jwt.encode(
            payload,
            key       = "attacker-secret",
            algorithm = "HS256",
            headers   = {"typ": "dpop+jwt", "jwk": jwk_embed},
        )
        try:
            verify_dpop_proof(hs256_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: HS256 DPoP proof accepted!"
        except DPoPError as e:
            print(f"  ✓ HS256 DPoP proof rejected: {e}")

    # ── Attack 5: alg:none signature stripping ────────────────────────────────
    def test_alg_none_dpop_proof_rejected(self):
        """Signature-stripping on a DPoP proof — must be rejected."""
        jwk_embed = ec_public_key_to_jwk(self.pub)
        header    = {"alg": "none", "typ": "dpop+jwt", "jwk": jwk_embed}
        payload   = {"jti": str(uuid.uuid4()), "htm": "POST",
                     "htu": TOKEN_ENDPOINT_URI, "iat": int(time.time())}
        h_b64 = base64.urlsafe_b64encode(
            json.dumps(header, separators=(",", ":")).encode()
        ).rstrip(b"=").decode()
        p_b64 = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode()
        ).rstrip(b"=").decode()
        forged = f"{h_b64}.{p_b64}."
        try:
            verify_dpop_proof(forged, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: alg:none DPoP proof accepted!"
        except DPoPError as e:
            print(f"  ✓ alg:none DPoP proof rejected: {e}")

    # ── Attack 6: Wrong typ — access token used as DPoP proof ─────────────────
    def test_wrong_typ_rejected(self):
        """
        An Access Token has typ='JWT'. An attacker must not be able to
        present an access token as a DPoP proof.
        """
        wrong_typ_proof = jwt.encode(
            {"jti": str(uuid.uuid4()), "htm": "POST",
             "htu": TOKEN_ENDPOINT_URI, "iat": int(time.time())},
            key       = self.priv,
            algorithm = "ES256",
            headers   = {
                "typ": "JWT",    # ← wrong: should be "dpop+jwt"
                "jwk": ec_public_key_to_jwk(self.pub),
            },
        )
        try:
            verify_dpop_proof(wrong_typ_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Wrong typ DPoP proof accepted!"
        except DPoPError as e:
            assert "typ" in str(e).lower() or "dpop" in str(e).lower()
            print(f"  ✓ Wrong typ rejected: {e}")

    # ── Attack 7: Stale iat — proof replay ────────────────────────────────────
    def test_stale_iat_proof_rejected(self):
        """
        A DPoP proof captured 120 seconds ago must be rejected.
        This blocks replay of captured proofs.
        """
        stale_proof = generate_dpop_proof(
            self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI,
            iat = int(time.time()) - 120,   # 2 minutes old
        )
        try:
            verify_dpop_proof(stale_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Stale DPoP proof accepted!"
        except DPoPError as e:
            assert "expired" in str(e).lower() or "age" in str(e).lower()
            print(f"  ✓ Stale iat proof rejected: {e}")

    # ── Attack 8: Future iat — clock manipulation ─────────────────────────────
    def test_future_iat_rejected(self):
        """A proof with iat in the future indicates clock tampering."""
        future_proof = generate_dpop_proof(
            self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI,
            iat = int(time.time()) + 3600,
        )
        try:
            verify_dpop_proof(future_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Future iat proof accepted!"
        except DPoPError as e:
            assert any(kw in str(e).lower() for kw in ("future", "clock", "not yet valid", "iat"))
            print(f"  ✓ Future iat rejected: {e}")

    # ── Attack 9: Wrong htm — method binding violation ────────────────────────
    def test_wrong_htm_rejected(self):
        """
        A proof generated for GET cannot be used for POST.
        Prevents cross-method replay.
        """
        get_proof = generate_dpop_proof(
            self.priv, self.pub, "GET", TOKEN_ENDPOINT_URI
        )
        try:
            verify_dpop_proof(get_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Wrong htm accepted!"
        except DPoPError as e:
            assert "htm" in str(e).lower()
            print(f"  ✓ Wrong htm (GET vs POST) rejected: {e}")

    # ── Attack 10: Wrong htu — URI binding violation ──────────────────────────
    def test_wrong_htu_rejected(self):
        """
        A proof bound to /token cannot be replayed against /api/transfer.
        Prevents cross-endpoint replay.
        """
        wrong_htu_proof = generate_dpop_proof(
            self.priv, self.pub, "POST",
            "https://auth.bank.example/other-endpoint"
        )
        try:
            verify_dpop_proof(wrong_htu_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Wrong htu accepted!"
        except DPoPError as e:
            assert "htu" in str(e).lower()
            print(f"  ✓ Wrong htu rejected: {e}")

    # ── Attack 11: Private key 'd' in JWK ─────────────────────────────────────
    def test_private_key_in_jwk_rejected(self):
        """
        A DPoP proof that embeds the PRIVATE key scalar 'd' in the JWK
        must be rejected — the client must never expose its private key.
        """
        jwk_with_d = {**ec_public_key_to_jwk(self.pub), "d": "attacker-private-scalar"}
        proof = jwt.encode(
            {"jti": str(uuid.uuid4()), "htm": "POST",
             "htu": TOKEN_ENDPOINT_URI, "iat": int(time.time())},
            key       = self.priv,
            algorithm = "ES256",
            headers   = {"typ": "dpop+jwt", "jwk": jwk_with_d},
        )
        try:
            verify_dpop_proof(proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: DPoP proof with private 'd' accepted!"
        except DPoPError as e:
            assert "private" in str(e).lower() or "'d'" in str(e).lower()
            print(f"  ✓ Private key 'd' in JWK rejected: {e}")

    # ── Attack 12: Empty DPoP header ──────────────────────────────────────────
    def test_empty_dpop_header_rejected(self):
        for bad in ["", "   ", "not.a.jwt", "aaa.bbb.ccc"]:
            try:
                verify_dpop_proof(bad, "POST", TOKEN_ENDPOINT_URI)
                assert False, f"CRITICAL: Bad DPoP header '{bad}' was accepted!"
            except DPoPError:
                pass
        print("  ✓ Empty/garbage DPoP headers all rejected safely")

    # ── Attack 13: Missing jti ────────────────────────────────────────────────
    def test_missing_jti_rejected(self):
        """A DPoP proof without jti cannot be tracked for replay detection."""
        no_jti_proof = jwt.encode(
            # No 'jti' key
            {"htm": "POST", "htu": TOKEN_ENDPOINT_URI, "iat": int(time.time())},
            key       = self.priv,
            algorithm = "ES256",
            headers   = {"typ": "dpop+jwt", "jwk": ec_public_key_to_jwk(self.pub)},
        )
        try:
            verify_dpop_proof(no_jti_proof, "POST", TOKEN_ENDPOINT_URI)
            assert False, "CRITICAL: Missing jti accepted!"
        except DPoPError as e:
            print(f"  ✓ Missing jti rejected: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.http_client  = _make_client()
        self.priv, self.pub = generate_client_keypair()

    # ── Test 15: RFC 7638 thumbprint canonicalization ─────────────────────────
    def test_thumbprint_canonicalization_unit(self):
        """
        RFC 7638 §3.3 example: the canonical form must select only the
        required members in lexicographic order.

        We verify that extra members (kid, use, alg) are silently stripped.
        """
        jwk_minimal = {
            "kty": "EC",
            "crv": "P-256",
            "x":   "f83OJ3D2xF1Bg8vub9tLe1gHMzV76e8Tus9uPHvRVEU",
            "y":   "x_FEzRu9m36HLN_tue659LNpXW6pCyStikYjKIWI5a0",
        }
        # Same JWK with extra fields that must be ignored
        jwk_with_extras = {
            **jwk_minimal,
            "kid": "some-kid-value",
            "use": "sig",
            "alg": "ES256",
        }

        tp1 = compute_jwk_thumbprint(jwk_minimal)
        tp2 = compute_jwk_thumbprint(jwk_with_extras)

        assert tp1 == tp2, "Extra JWK fields changed the thumbprint!"
        assert len(tp1) == 43, f"Thumbprint length must be 43, got {len(tp1)}"
        print(f"  ✓ RFC 7638 canonicalization: extra fields ignored, len=43")

    # ── Test 16: Thumbprint stability ─────────────────────────────────────────
    def test_thumbprint_is_stable(self):
        """Same key must always produce the same thumbprint."""
        jwk = ec_public_key_to_jwk(self.pub)
        tp1 = compute_jwk_thumbprint(jwk)
        tp2 = compute_jwk_thumbprint(jwk)
        tp3 = compute_jwk_thumbprint({**jwk, "kid": "extra-field"})  # extras stripped
        assert tp1 == tp2 == tp3
        print(f"  ✓ Thumbprint stable across 3 calls: {tp1[:16]}…")

    # ── Test 17: Different keys → different thumbprints ───────────────────────
    def test_different_keys_produce_different_thumbprints(self):
        """Thumbprints must uniquely identify keys."""
        thumbprints = set()
        for _ in range(20):
            _, pub = generate_client_keypair()
            tp     = compute_jwk_thumbprint(ec_public_key_to_jwk(pub))
            thumbprints.add(tp)
        assert len(thumbprints) == 20, "Thumbprint collision across keys!"
        print("  ✓ 20 keys → 20 unique thumbprints")

    # ── Test 18: Full /token round-trip: PKCE + DPoP → cnf.jkt in token ───────
    def test_full_token_round_trip_with_dpop_binding(self):
        """
        Component Validation:
          /authorize (PKCE) → /token (with DPoP header)
          → Access Token with cnf.jkt matching the DPoP public key's thumbprint
        """
        verifier  = generate_code_verifier()
        code      = _do_pkce_authorize(self.http_client, verifier)

        dpop_proof = generate_dpop_proof(
            self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI
        )
        status, body = _do_token_with_dpop(self.http_client, code, verifier, dpop_proof)
        assert status == 200, f"Token request failed: {body}"
        assert "access_token" in body

        # Decode the token and verify cnf.jkt
        token       = body["access_token"]
        kp          = get_server_key_pair()
        claims      = validate_access_token(token, kp.public_key, AUDIENCE)

        assert "cnf" in claims, "cnf claim missing from DPoP-bound token!"
        assert "jkt" in claims["cnf"], "cnf.jkt missing!"

        # cnf.jkt must equal the RFC 7638 thumbprint of the DPoP public key
        expected_thumbprint = compute_jwk_thumbprint(ec_public_key_to_jwk(self.pub))
        actual_thumbprint   = claims["cnf"]["jkt"]

        # constant-time comparison for the assertion
        import secrets as _s
        assert _s.compare_digest(
            actual_thumbprint.encode(),
            expected_thumbprint.encode()
        ), (
            f"cnf.jkt mismatch!\n"
            f"  token cnf.jkt: {actual_thumbprint}\n"
            f"  expected:      {expected_thumbprint}"
        )
        print(f"  ✓ cnf.jkt = {actual_thumbprint[:16]}… (matches DPoP public key)")

    # ── Test 19: token_type is "DPoP" when DPoP header is present ─────────────
    def test_token_type_is_dpop_with_dpop_header(self):
        verifier   = generate_code_verifier()
        code       = _do_pkce_authorize(self.http_client, verifier)
        dpop_proof = generate_dpop_proof(self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI)
        status, body = _do_token_with_dpop(self.http_client, code, verifier, dpop_proof)
        assert status == 200
        assert body["token_type"] == "DPoP"
        print("  ✓ token_type='DPoP' when DPoP header present")

    # ── Test 20: Plain bearer token has no cnf claim ──────────────────────────
    def test_no_dpop_header_issues_plain_bearer_without_cnf(self):
        """
        Without a DPoP header, a plain bearer token is issued (no cnf.jkt).
        will enforce that the Resource Server rejects these.
        """
        verifier = generate_code_verifier()
        code     = _do_pkce_authorize(self.http_client, verifier)
        resp = self.http_client.post(
            "/token",
            json={
                "grant_type":    "authorization_code",
                "code":          code,
                "redirect_uri":  REDIRECT_URI,
                "client_id":     CLIENT_ID,
                "code_verifier": verifier,
            },
            content_type = "application/json",
            # No DPoP header
        )
        assert resp.status_code == 200
        body   = resp.get_json()
        token  = body["access_token"]
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        assert "cnf" not in claims, "cnf present in non-DPoP token!"
        assert body["token_type"] == "Bearer"
        print("  ✓ No DPoP header → plain Bearer token, no cnf claim")

    # ── Test 21: verify_dpop_proof returns correct structure ──────────────────
    def test_verify_dpop_proof_returns_expected_structure(self):
        """The return value must contain claims, jwk, and thumbprint."""
        proof  = generate_dpop_proof(self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI)
        result = verify_dpop_proof(proof, "POST", TOKEN_ENDPOINT_URI)

        assert "claims"     in result
        assert "jwk"        in result
        assert "thumbprint" in result
        assert result["claims"]["htm"] == "POST"
        assert result["claims"]["htu"] == TOKEN_ENDPOINT_URI
        assert len(result["thumbprint"]) == 43
        print(f"  ✓ verify_dpop_proof returns claims+jwk+thumbprint correctly")

    # ── Test 22: ath claim verified when access token provided ────────────────
    def test_ath_claim_verified_against_access_token(self):
        """
        When an access_token is passed to verify_dpop_proof, the ath claim
        must match BASE64URL(SHA256(access_token)).
        A proof with the wrong ath must be rejected.
        """
        real_token  = "some.real.access.token"
        wrong_token = "different.token.value"

        # Proof with correct ath
        correct_proof = generate_dpop_proof(
            self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI,
            access_token = real_token,
        )
        result = verify_dpop_proof(correct_proof, "POST", TOKEN_ENDPOINT_URI,
                                   access_token=real_token)
        assert result["thumbprint"]  # Accepted

        # Proof with wrong ath (bound to a different token)
        wrong_proof = generate_dpop_proof(
            self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI,
            access_token = wrong_token,
        )
        try:
            verify_dpop_proof(wrong_proof, "POST", TOKEN_ENDPOINT_URI,
                              access_token=real_token)
            assert False, "CRITICAL: Wrong ath accepted!"
        except DPoPError as e:
            assert "ath" in str(e).lower()
        print("  ✓ ath claim verified correctly against access token")

    # ── Test 23: Device flow + DPoP → cnf.jkt bound ───────────────────────────
    def test_device_flow_with_dpop_binds_cnf_jkt(self):
        """Device code grant + DPoP header also produces cnf.jkt-bound token."""
        # Set up device flow
        data = self.http_client.post(
            "/device/authorize",
            json={"client_id": "bank-pos-client"},
            content_type="application/json",
        ).get_json()
        device_code = data["device_code"]
        user_code   = data["user_code"]

        # Approve
        self.http_client.post(
            "/device/verify",
            json={"user_code": user_code, "action": "approve", "subject": "pos-user"},
            content_type="application/json",
        )

        # Poll with DPoP header
        dpop_proof = generate_dpop_proof(self.priv, self.pub, "POST", TOKEN_ENDPOINT_URI)
        resp = self.http_client.post(
            "/token",
            json={
                "grant_type":  "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": device_code,
                "client_id":   "bank-pos-client",
            },
            content_type = "application/json",
            headers      = {"DPoP": dpop_proof},
        )
        assert resp.status_code == 200
        body   = resp.get_json()
        token  = body["access_token"]
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        assert "cnf" in claims
        expected_tp = compute_jwk_thumbprint(ec_public_key_to_jwk(self.pub))
        assert claims["cnf"]["jkt"] == expected_tp
        print(f"  ✓ Device flow + DPoP → cnf.jkt bound correctly")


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
        print(f"\n{'─'*64}")
        print(f" {section}")
        print(f"{'─'*64}")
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

    print(f"\n{'═'*64}")
    print(f" DPOP ENGINE RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*64}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    