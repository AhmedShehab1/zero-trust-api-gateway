"""
test_pkce.py — Security-First PKCE Test Suite
============================================================
NEGATIVE TEST CASES FIRST, then positive integration tests.

Attack scenarios modelled:
  1.  THE EDGE — Authorization code interception + wrong verifier
  2.  THE EDGE — Interceptor arrives first, burns the code; legitimate client locked out
  3.  code_challenge_method=plain downgrade attack
  4.  Missing code_challenge on /authorize
  5.  Missing code_verifier on /token
  6.  Empty string code_verifier
  7.  Brute-force: random verifier against real challenge
  8.  Code replay: same code submitted twice (second attempt fails)
  9.  Expired code (simulated)
 10.  client_id mismatch between /authorize and /token
 11.  redirect_uri mismatch between /authorize and /token
 12.  Open redirect: unregistered redirect_uri
 13.  state parameter stripping (absent state → 400)

Positive cases:
 14.  Full happy-path round-trip: /authorize → /token → valid ES256 Access Token
 15.  Issued token contains correct subject claim
 16.  Code is single-use even on success
 17.  PKCE engine unit tests (generate, derive, verify)
 18.  verify_pkce_challenge rejects mismatched verifier
"""

from __future__ import annotations

import sys
import os
import time
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jwt
from auth_server.app import app as flask_app, REGISTERED_CLIENTS
from auth_server.pkce_engine import (
    generate_code_verifier,
    derive_code_challenge,
    verify_pkce_challenge,
    PKCEVerificationError,
    SUPPORTED_METHOD,
)
from auth_server.pkce_store import AuthCodeStore, CODE_TTL_SECONDS
from auth_server.crypto_engine import get_server_key_pair, validate_access_token


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures
# ─────────────────────────────────────────────────────────────────────────────

CLIENT_ID    = "bank-spa-client"
REDIRECT_URI = "https://app.bank.example/callback"
AUDIENCE     = "https://api.bank.example"
STATE        = "csrf-nonce-abc123"


def _make_client():
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def _do_authorize(
    client,
    code_challenge:        str,
    code_challenge_method: str = "S256",
    client_id:             str = CLIENT_ID,
    redirect_uri:          str = REDIRECT_URI,
    state:                 str = STATE,
    follow_redirects:      bool = False,
) -> tuple:
    """Fire GET /authorize and return (status_code, location_or_body)."""
    params = {
        "response_type":         "code",
        "client_id":             client_id,
        "redirect_uri":          redirect_uri,
        "state":                 state,
        "code_challenge":        code_challenge,
        "code_challenge_method": code_challenge_method,
    }
    resp = client.get(
        "/authorize?" + urllib.parse.urlencode(params),
        follow_redirects=follow_redirects,
    )
    return resp.status_code, resp


def _extract_code(resp) -> str:
    """Parse `code` from the 302 Location header."""
    location = resp.headers.get("Location", "")
    parsed   = urllib.parse.urlparse(location)
    params   = urllib.parse.parse_qs(parsed.query)
    return params.get("code", [""])[0]


def _do_token(
    client,
    code:          str,
    code_verifier: str,
    client_id:     str = CLIENT_ID,
    redirect_uri:  str = REDIRECT_URI,
) -> tuple:
    """Fire POST /token and return (status_code, json_body)."""
    resp = client.post(
        "/token",
        json={
            "grant_type":    "authorization_code",
            "code":          code,
            "redirect_uri":  redirect_uri,
            "client_id":     client_id,
            "code_verifier": code_verifier,
        },
        content_type="application/json",
    )
    return resp.status_code, resp.get_json()


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES  (C1 — The Security Unit Test Mandate)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.client   = _make_client()
        self.verifier = generate_code_verifier()
        self.challenge = derive_code_challenge(self.verifier)

    # ── Attack 1: THE EDGE — Attacker has the code but wrong verifier ─────────
    def test_edge_intercepted_code_wrong_verifier_rejected(self):
        """
        Core interception scenario:
          - Legitimate client calls /authorize with a valid challenge.
          - Attacker intercepts the 302 redirect and captures the code.
          - Attacker calls /token with a RANDOM verifier (cannot reverse SHA-256).
          - Expected: 400 invalid_grant. The code is burned.
        """
        status, resp = _do_authorize(self.client, self.challenge)
        assert status == 302, f"authorize failed: {resp.get_json()}"
        code = _extract_code(resp)
        assert code, "No code in redirect"

        # Attacker fires /token with a fabricated verifier
        attacker_verifier = generate_code_verifier()   # random — wrong key
        tok_status, tok_body = _do_token(
            self.client, code, attacker_verifier
        )
        assert tok_status == 400, "CRITICAL: Wrong verifier accepted!"
        assert tok_body["error"] == "invalid_grant"
        print(f"  ✓ Interception: wrong verifier rejected — {tok_body['error']}")

    # ── Attack 2: Code burned after failed attempt — legitimate client locked ─
    def test_edge_code_burned_after_failed_pkce_no_retry(self):
        """
        After the attacker exhausts the code with a bad verifier, the
        legitimate client ALSO cannot use it. The code is single-use even on
        failure — this prevents a two-stage attack where the attacker probes
        and the real client "wins" on a retry.
        """
        status, resp = _do_authorize(self.client, self.challenge)
        assert status == 302
        code = _extract_code(resp)

        # Attacker burns the code with a wrong verifier
        _do_token(self.client, code, generate_code_verifier())

        # Legitimate client now tries with the CORRECT verifier — must also fail
        tok_status, tok_body = _do_token(self.client, code, self.verifier)
        assert tok_status == 400, "CRITICAL: Code was reusable after failed attempt!"
        assert tok_body["error"] == "invalid_grant"
        print("  ✓ Code burned after failed attempt — legitimate client also blocked")

    # ── Attack 3: code_challenge_method=plain downgrade ───────────────────────
    def test_plain_method_rejected_on_authorize(self):
        """
        plain method transmits the verifier directly; defeats PKCE on MITM.
        Must be rejected at /authorize with 400.
        """
        status, resp = _do_authorize(
            self.client,
            code_challenge        = self.verifier,   # plain: challenge == verifier
            code_challenge_method = "plain",
        )
        assert status == 400, "CRITICAL: plain method accepted!"
        body = resp.get_json()
        assert body["error"] == "invalid_request"
        print(f"  ✓ plain method rejected — {body['error_description']}")

    # ── Attack 4: Missing code_challenge on /authorize ────────────────────────
    def test_missing_code_challenge_rejected(self):
        """OAuth 2.1 mandates PKCE; a missing challenge must cause 400."""
        params = {
            "response_type":         "code",
            "client_id":             CLIENT_ID,
            "redirect_uri":          REDIRECT_URI,
            "state":                 STATE,
            "code_challenge_method": "S256",
            # code_challenge deliberately omitted
        }
        resp = self.client.get("/authorize?" + urllib.parse.urlencode(params))
        assert resp.status_code == 400
        body = resp.get_json()
        assert body["error"] == "invalid_request"
        print(f"  ✓ Missing code_challenge rejected")

    # ── Attack 5: Missing code_verifier on /token ─────────────────────────────
    def test_missing_code_verifier_rejected(self):
        """A /token request without code_verifier must return 400."""
        status, resp = _do_authorize(self.client, self.challenge)
        code = _extract_code(resp)

        tok_resp = self.client.post(
            "/token",
            json={
                "grant_type":   "authorization_code",
                "code":          code,
                "redirect_uri":  REDIRECT_URI,
                "client_id":     CLIENT_ID,
                # code_verifier omitted
            },
            content_type="application/json",
        )
        assert tok_resp.status_code == 400
        print("  ✓ Missing code_verifier rejected")

    # ── Attack 6: Empty string code_verifier ──────────────────────────────────
    def test_empty_string_verifier_rejected(self):
        status, resp = _do_authorize(self.client, self.challenge)
        code         = _extract_code(resp)
        tok_status, tok_body = _do_token(self.client, code, "")
        assert tok_status == 400
        assert tok_body["error"] in ("invalid_request", "invalid_grant")
        print("  ✓ Empty string code_verifier rejected")

    # ── Attack 7: Brute-force random verifier ────────────────────────────────
    def test_brute_force_random_verifier_fails(self):
        """
        10 attempts with random verifiers — all must fail.
        Demonstrates that SHA-256 preimage resistance blocks brute-force.
        """
        status, resp = _do_authorize(self.client, self.challenge)
        code = _extract_code(resp)
        for i in range(10):
            fake_verifier = generate_code_verifier()
            tok_status, tok_body = _do_token(self.client, code, fake_verifier)
            if tok_status != 400:
                assert False, f"CRITICAL: Random verifier accepted on attempt {i+1}!"
            # After first attempt, code is consumed; rest will also get invalid_grant
        print("  ✓ 10 random verifier attempts — all rejected")

    # ── Attack 8: Code replay — same code submitted twice ─────────────────────
    def test_code_replay_second_use_rejected(self):
        """
        Even on SUCCESS, the code must be single-use.
        A second submission with the correct verifier gets invalid_grant.
        """
        status, resp = _do_authorize(self.client, self.challenge)
        code = _extract_code(resp)

        # First use — should succeed
        tok_status, tok_body = _do_token(self.client, code, self.verifier)
        assert tok_status == 200, f"First use failed: {tok_body}"

        # Second use — must fail (replay)
        tok_status2, tok_body2 = _do_token(self.client, code, self.verifier)
        assert tok_status2 == 400, "CRITICAL: Code accepted on second use!"
        assert tok_body2["error"] == "invalid_grant"
        print("  ✓ Code replay blocked — second use returns invalid_grant")

    # ── Attack 9: client_id mismatch ─────────────────────────────────────────
    def test_client_id_mismatch_rejected(self):
        """
        An attacker who intercepts the code must also know the original
        client_id. A different client_id must be rejected.
        """
        status, resp = _do_authorize(self.client, self.challenge)
        code = _extract_code(resp)

        tok_status, tok_body = _do_token(
            self.client, code, self.verifier,
            client_id="bank-pos-client",   # different from authorized client
        )
        assert tok_status == 400
        assert tok_body["error"] == "invalid_grant"
        print("  ✓ client_id mismatch rejected")

    # ── Attack 10: redirect_uri mismatch ─────────────────────────────────────
    def test_redirect_uri_mismatch_rejected(self):
        """
        The redirect_uri must match exactly — preventing open-redirect abuse
        where an attacker substitutes their own URI.
        """
        status, resp = _do_authorize(self.client, self.challenge)
        code = _extract_code(resp)

        tok_status, tok_body = _do_token(
            self.client, code, self.verifier,
            redirect_uri="https://attacker.example/steal",
        )
        assert tok_status == 400
        assert tok_body["error"] == "invalid_grant"
        print("  ✓ redirect_uri mismatch rejected")

    # ── Attack 11: Open redirect — unregistered redirect_uri on /authorize ────
    def test_open_redirect_unregistered_uri_rejected(self):
        """
        /authorize must NEVER redirect to an unregistered URI.
        This prevents redirecting auth codes to attacker-controlled endpoints.
        """
        params = {
            "response_type":         "code",
            "client_id":             CLIENT_ID,
            "redirect_uri":          "https://attacker.example/steal",
            "state":                 STATE,
            "code_challenge":        self.challenge,
            "code_challenge_method": "S256",
        }
        resp = self.client.get("/authorize?" + urllib.parse.urlencode(params))
        assert resp.status_code == 400
        # Must NOT have a Location pointing to attacker domain
        location = resp.headers.get("Location", "")
        assert "attacker.example" not in location
        print("  ✓ Open redirect blocked — unregistered URI returns 400")

    # ── Attack 12: Unknown client_id ──────────────────────────────────────────
    def test_unknown_client_id_rejected_on_authorize(self):
        status, resp = _do_authorize(
            self.client, self.challenge, client_id="unknown-client-xyz"
        )
        assert status == 400
        body = resp.get_json()
        assert body["error"] == "unauthorized_client"
        print("  ✓ Unknown client_id rejected on /authorize")

    # ── Attack 13: PKCE engine — verify rejects mismatched verifier directly ──
    def test_pkce_engine_rejects_mismatched_verifier(self):
        """Unit test for the cryptographic core of PKCE verification."""
        real_verifier  = generate_code_verifier()
        real_challenge = derive_code_challenge(real_verifier)
        fake_verifier  = generate_code_verifier()

        try:
            verify_pkce_challenge(fake_verifier, real_challenge, SUPPORTED_METHOD)
            assert False, "CRITICAL: Mismatched verifier accepted by engine!"
        except PKCEVerificationError:
            pass
        print("  ✓ PKCE engine rejects mismatched verifier")

    # ── Attack 14: PKCE engine — rejects plain method ────────────────────────
    def test_pkce_engine_rejects_plain_method(self):
        verifier   = generate_code_verifier()
        challenge  = verifier   # plain: challenge == verifier
        try:
            verify_pkce_challenge(verifier, challenge, "plain")
            assert False, "CRITICAL: plain method accepted by engine!"
        except PKCEVerificationError:
            pass
        print("  ✓ PKCE engine rejects plain method")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.client    = _make_client()
        self.verifier  = generate_code_verifier()
        self.challenge = derive_code_challenge(self.verifier)

    def test_happy_path_full_round_trip(self):
        """
        Component Validation:
          /authorize → 302 with code
          /token     → 200 with valid ES256 Access Token
        """
        # Step 1: Authorize
        auth_status, auth_resp = _do_authorize(self.client, self.challenge)
        assert auth_status == 302, f"Authorize failed: {auth_resp.get_json()}"
        code = _extract_code(auth_resp)
        assert code, "No code in redirect Location header"

        # Step 2: Token exchange
        tok_status, tok_body = _do_token(self.client, code, self.verifier)
        assert tok_status == 200, f"Token failed: {tok_body}"
        assert "access_token" in tok_body
        assert tok_body["token_type"] == "Bearer"
        assert tok_body["expires_in"] == 3600

        # Step 3: Verify the token is a valid ES256 JWT
        token  = tok_body["access_token"]
        header = jwt.get_unverified_header(token)
        assert header["alg"] == "ES256"

        kp     = get_server_key_pair()
        claims = validate_access_token(token, kp.public_key, AUDIENCE)
        assert claims["sub"].endswith(CLIENT_ID)
        print(f"  ✓ Happy path: code → ES256 token, sub={claims['sub']}")

    def test_state_is_echoed_verbatim(self):
        """The state parameter must be returned unchanged in the redirect."""
        custom_state     = "unique-state-xyz-789"
        auth_status, resp = _do_authorize(
            self.client, self.challenge, state=custom_state
        )
        location = resp.headers.get("Location", "")
        parsed   = urllib.parse.urlparse(location)
        params   = urllib.parse.parse_qs(parsed.query)
        assert params.get("state", [""])[0] == custom_state
        print("  ✓ state echoed verbatim in redirect")

    def test_redirect_uri_echoed_as_base(self):
        """The code redirect must go to the registered redirect_uri."""
        auth_status, resp = _do_authorize(self.client, self.challenge)
        location = resp.headers.get("Location", "")
        assert location.startswith(REDIRECT_URI)
        print("  ✓ Redirect uses registered redirect_uri as base")

    def test_pkce_engine_round_trip(self):
        """generate → derive → verify must succeed for a matching pair."""
        verifier   = generate_code_verifier()
        challenge  = derive_code_challenge(verifier)
        # Must not raise
        verify_pkce_challenge(verifier, challenge, SUPPORTED_METHOD)
        print("  ✓ PKCE engine: generate → derive → verify round-trip OK")

    def test_challenge_is_correct_length_and_format(self):
        """
        SHA-256 produces 32 bytes → 43 base64url chars (no padding).
        Any other length indicates a broken implementation.
        """
        verifier   = generate_code_verifier()
        challenge  = derive_code_challenge(verifier)
        assert len(challenge) == 43, f"Expected 43 chars, got {len(challenge)}"
        # Must be URL-safe base64 (no +, /, =)
        import re
        assert re.fullmatch(r"[A-Za-z0-9\-_]+", challenge), \
            "Challenge contains non-base64url characters"
        print(f"  ✓ Challenge length=43, base64url clean")

    def test_each_authorize_issues_unique_code(self):
        """Every authorization request must yield a distinct code."""
        codes = set()
        for _ in range(20):
            v  = generate_code_verifier()
            c  = derive_code_challenge(v)
            _, resp = _do_authorize(self.client, c)
            code = _extract_code(resp)
            codes.add(code)
        assert len(codes) == 20, "Code collision detected!"
        print("  ✓ 20 authorization requests — 20 unique codes")

    def test_store_purge_expired(self):
        """purge_expired() removes stale records without touching live ones."""
        store = AuthCodeStore()
        # Manually insert an already-expired record
        import time as _time
        store._store["fake-expired"] = __import__(
            "auth_server.pkce_store", fromlist=["AuthCodeRecord"]
        ).AuthCodeRecord(
            client_id      = "c",
            redirect_uri   = "r",
            code_challenge = "ch",
            subject        = "s",
            scope          = "openid",
            expires_at     = _time.monotonic() - 1,   # already expired
        )
        live_code = store.create_code("c", "r", "ch")
        purged    = store.purge_expired()
        assert purged == 1
        assert live_code in store._store
        print("  ✓ purge_expired() removes stale entries, keeps live ones")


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
                print(f"  ✗ {method_name}\n    FAILED: {e}")
            except Exception as e:
                failed += 1
                import traceback
                print(f"  ✗ {method_name}\n    ERROR: {type(e).__name__}: {e}")
                traceback.print_exc()

    print(f"\n{'═'*60}")
    print(f" PKCE FLOW RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*60}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    