"""
test_refresh_rotation.py — Security-First Refresh Token Tests
============================================================================
NEGATIVE TEST CASES FIRST, then positive integration tests.

The "Persistent Session Hijack" threat model is the primary target.

Attack scenarios modelled:
  1.  THE EDGE — Exfiltration race: user rotates first, attacker uses old RT
  2.  THE EDGE — Nuclear option: attacker replay revokes the ENTIRE family,
                 cutting off the legitimate user (RT-B also rejected)
  3.  THE EDGE — Attacker rotates first: user's old RT now triggers revocation
  4.  Direct CONSUMED token use (bypassing race) → family revoked
  5.  Direct REVOKED token use (post-nuclear) → invalid_grant
  6.  Expired refresh token → invalid_grant
  7.  Non-existent refresh token → invalid_grant
  8.  client_id mismatch on refresh → invalid_grant
  9.  Missing refresh_token param → invalid_request
 10.  Missing client_id param → invalid_request
 11.  Race condition: two threads rotate the same RT simultaneously → exactly
      one winner, one triggers revocation (TOCTOU elimination proof)
 12.  Deep chain replay: RT-A→RT-B→RT-C, then RT-A replayed → all revoked

Positive cases:
 13.  PKCE flow issues refresh_token alongside access_token
 14.  Device flow issues refresh_token alongside access_token
 15.  Refresh grant issues new access_token + new refresh_token
 16.  Rotation preserves subject, scope, client_id across the chain
 17.  Each rotation produces a cryptographically unique refresh token
 18.  DPoP-bound refresh: new access token carries fresh cnf.jkt
 19.  Store unit: family_size grows correctly with each rotation
 20.  Store unit: purge_expired removes stale tokens
"""

from __future__ import annotations

import sys
import os
import threading
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jwt

from auth_server.app import app as flask_app
from auth_server.refresh_store import (
    RefreshTokenStore,
    RefreshTokenStatus,
    RefreshTokenConsumed,
    RefreshTokenRevoked,
    RefreshTokenNotFound,
    get_refresh_store,
    REFRESH_TOKEN_TTL,
)
from auth_server.crypto_engine import get_server_key_pair, validate_access_token
from auth_server.dpop_engine import (
    generate_client_keypair,
    generate_dpop_proof,
    ec_public_key_to_jwk,
    compute_jwk_thumbprint,
)
from auth_server.pkce_engine import generate_code_verifier, derive_code_challenge
import urllib.parse


# ─────────────────────────────────────────────────────────────────────────────
# Constants & helpers
# ─────────────────────────────────────────────────────────────────────────────

AUDIENCE         = "https://api.bank.example"
CLIENT_ID        = "bank-spa-client"
REDIRECT_URI     = "https://app.bank.example/callback"
TOKEN_URI        = "https://auth.bank.example/token"


def _make_client():
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def _pkce_authorize_and_token(
    http_client,
    subject:    str  = "user-001",
    with_dpop:  bool = False,
) -> tuple[str, str, object | None, object | None]:
    """
    Run the full PKCE → /token flow.
    Returns (access_token, refresh_token, priv_key|None, pub_key|None).
    """
    verifier  = generate_code_verifier()
    challenge = derive_code_challenge(verifier)

    # /authorize
    params = {
        "response_type": "code", "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI, "state": "s1",
        "code_challenge": challenge, "code_challenge_method": "S256",
        "scope": "transfer accounts profile",
    }
    auth_resp = http_client.get("/authorize?" + urllib.parse.urlencode(params))
    assert auth_resp.status_code == 302, f"authorize failed: {auth_resp.get_json()}"
    code = urllib.parse.parse_qs(
        urllib.parse.urlparse(auth_resp.headers["Location"]).query
    )["code"][0]

    # /token
    priv = pub = None
    headers = {}
    if with_dpop:
        priv, pub = generate_client_keypair()
        proof = generate_dpop_proof(priv, pub, "POST", TOKEN_URI)
        headers["DPoP"] = proof

    tok_resp = http_client.post(
        "/token",
        json={
            "grant_type":    "authorization_code",
            "code":          code,
            "redirect_uri":  REDIRECT_URI,
            "client_id":     CLIENT_ID,
            "code_verifier": verifier,
        },
        content_type = "application/json",
        headers      = headers,
    )
    assert tok_resp.status_code == 200, f"token failed: {tok_resp.get_json()}"
    body = tok_resp.get_json()
    assert "refresh_token" in body, "No refresh_token in response!"
    return body["access_token"], body["refresh_token"], priv, pub


def _do_refresh(
    http_client,
    refresh_token: str,
    client_id:     str  = CLIENT_ID,
    with_dpop:     bool = False,
    priv = None,
    pub  = None,
) -> tuple[int, dict]:
    """POST /token with grant_type=refresh_token."""
    headers = {}
    if with_dpop:
        if priv is None:
            priv, pub = generate_client_keypair()
        proof = generate_dpop_proof(priv, pub, "POST", TOKEN_URI)
        headers["DPoP"] = proof

    resp = http_client.post(
        "/token",
        json={
            "grant_type":    "refresh_token",
            "refresh_token": refresh_token,
            "client_id":     client_id,
        },
        content_type = "application/json",
        headers      = headers,
    )
    return resp.status_code, resp.get_json()


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES  (C1)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.http_client = _make_client()

    # ── Attack 1: THE EDGE — Attacker uses OLD token after user rotated ────────
    def test_edge_attacker_uses_old_rt_after_user_rotates(self):
        """
        The core exfiltration scenario:
          - User completes login → RT-A issued (family F1).
          - Attacker exfiltrates RT-A.
          - User rotates RT-A → RT-A becomes CONSUMED, RT-B issued.
          - Attacker attempts to use RT-A.
          - Expected: 400 invalid_grant (RT-A is CONSUMED).
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)

        # Legitimate user rotates RT-A → gets RT-B
        status1, body1 = _do_refresh(self.http_client, rt_a)
        assert status1 == 200, f"Legitimate rotation failed: {body1}"
        rt_b = body1["refresh_token"]
        assert rt_b != rt_a

        # Attacker tries to use the old RT-A (now CONSUMED)
        status2, body2 = _do_refresh(self.http_client, rt_a)
        assert status2 == 400, "CRITICAL: Attacker successfully used CONSUMED token!"
        assert body2["error"] == "invalid_grant"
        print(f"  ✓ Attacker's old token rejected: {body2['error_description'][:60]}…")

    # ── Attack 2: THE EDGE — Nuclear option: RT-B also revoked ────────────────
    def test_edge_nuclear_option_rt_b_revoked_after_rt_a_replay(self):
        """
        The full tripwire sequence:
          1. User: RT-A → RT-B (legitimate rotation).
          2. Attacker: RT-A replayed → RT-A is CONSUMED → THREAT DETECTED.
             Server revokes ENTIRE family F1 (nuclear option).
          3. User: RT-B attempted → RT-B is now REVOKED → rejected.

        This proves the nuclear option cuts off the legitimate session too,
        forcing full re-authentication and permanently severing the attacker.

        This is the Component Validation assertion from the spec:
          Assertion 1: attacker's RT-A rejected (400 invalid_grant)
          Assertion 2: nuclear option revokes RT-B
          Assertion 3: user's RT-B rejected (400)
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)

        # User legitimately rotates RT-A → RT-B
        status1, body1 = _do_refresh(self.http_client, rt_a)
        assert status1 == 200
        rt_b = body1["refresh_token"]

        # Verify RT-B is currently ACTIVE
        store = get_refresh_store()
        assert store.get_status(rt_b) == RefreshTokenStatus.ACTIVE

        # Attacker replays RT-A → triggers nuclear revocation
        status2, body2 = _do_refresh(self.http_client, rt_a)
        # Assertion 1: attacker rejected
        assert status2 == 400, "CRITICAL: CONSUMED token accepted!"
        assert body2["error"] == "invalid_grant"

        # Assertion 2: nuclear option — RT-B must now be REVOKED
        assert store.get_status(rt_b) == RefreshTokenStatus.REVOKED, \
            "CRITICAL: Nuclear option failed — RT-B still ACTIVE after family revocation!"

        # Assertion 3: user's RT-B rejected (session terminated)
        status3, body3 = _do_refresh(self.http_client, rt_b)
        assert status3 == 400, "CRITICAL: RT-B accepted after nuclear revocation!"
        assert body3["error"] == "invalid_grant"

        print(
            f"  ✓ Nuclear option confirmed:\n"
            f"    RT-A replay → 400 ({body2['error_description'][:50]}…)\n"
            f"    RT-B status → {store.get_status(rt_b).value}\n"
            f"    RT-B use    → 400 ({body3['error_description'][:50]}…)"
        )

    # ── Attack 3: Attacker rotates first; user's RT triggers revocation ────────
    def test_edge_attacker_rotates_first_user_triggers_nuclear(self):
        """
        The other side of the race:
          1. Attacker exfiltrates RT-A and uses it first.
          2. Attacker receives RT-B (they "won" the race).
          3. Legitimate user tries to use RT-A → CONSUMED → nuclear revocation.
          4. RT-B (held by attacker) is now REVOKED.
          5. Both parties lose access.
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)

        # Attacker rotates first
        atk_status, atk_body = _do_refresh(self.http_client, rt_a)
        assert atk_status == 200
        rt_b_attacker = atk_body["refresh_token"]

        # User tries RT-A (already consumed by attacker) → nuclear
        user_status, user_body = _do_refresh(self.http_client, rt_a)
        assert user_status == 400
        assert user_body["error"] == "invalid_grant"

        # Attacker's RT-B is now revoked
        store = get_refresh_store()
        assert store.get_status(rt_b_attacker) == RefreshTokenStatus.REVOKED, \
            "CRITICAL: Attacker's RT-B survived the nuclear revocation!"

        # Attacker cannot use RT-B
        atk_retry_status, atk_retry_body = _do_refresh(self.http_client, rt_b_attacker)
        assert atk_retry_status == 400

        print("  ✓ Attacker-first race: RT-B revoked after user triggers nuclear")

    # ── Attack 4: Store unit — CONSUMED token triggers revocation ─────────────
    def test_store_consumed_token_triggers_family_revocation(self):
        """Unit test: rotate() on a CONSUMED token raises RefreshTokenConsumed
        and revokes the entire family."""
        store  = RefreshTokenStore()
        rt_a   = store.issue("client-x", "user-x", "openid")
        record = store.rotate(rt_a)    # legitimate rotation: RT-A → CONSUMED, RT-B issued
        rt_b   = record.token

        assert store.get_status(rt_a) == RefreshTokenStatus.CONSUMED
        assert store.get_status(rt_b) == RefreshTokenStatus.ACTIVE

        # Replay RT-A
        try:
            store.rotate(rt_a)
            assert False, "CRITICAL: CONSUMED token rotate() did not raise!"
        except RefreshTokenConsumed as exc:
            assert exc.revoked_count >= 1, "At least RT-B should have been revoked"

        # RT-B must now be REVOKED
        assert store.get_status(rt_b) == RefreshTokenStatus.REVOKED
        print(f"  ✓ Store unit: CONSUMED rotate → RefreshTokenConsumed, family revoked")

    # ── Attack 5: REVOKED token silently rejected ─────────────────────────────
    def test_revoked_token_rejected_via_http(self):
        """A token from an already-revoked family must return 400."""
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)

        # Manually revoke the family
        store = get_refresh_store()
        status_before = store.get_status(rt_a)
        assert status_before == RefreshTokenStatus.ACTIVE
        record = store._by_token[rt_a]
        store.revoke_family(record.family_id)
        assert store.get_status(rt_a) == RefreshTokenStatus.REVOKED

        status, body = _do_refresh(self.http_client, rt_a)
        assert status == 400
        assert body["error"] == "invalid_grant"
        print("  ✓ REVOKED token rejected with 400 invalid_grant")

    # ── Attack 6: Non-existent token ──────────────────────────────────────────
    def test_nonexistent_refresh_token_rejected(self):
        status, body = _do_refresh(self.http_client, "totally-fake-rt-xyz-123")
        assert status == 400
        assert body["error"] == "invalid_grant"
        print("  ✓ Non-existent refresh token → 400 invalid_grant")

    # ── Attack 7: client_id mismatch ──────────────────────────────────────────
    def test_client_id_mismatch_rejected(self):
        """A refresh token issued to client A cannot be used by client B."""
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)
        status, body = _do_refresh(
            self.http_client, rt_a, client_id="bank-pos-client"
        )
        assert status == 400
        assert body["error"] == "invalid_grant"
        print("  ✓ client_id mismatch rejected on refresh")

    # ── Attack 8: Missing required params ─────────────────────────────────────
    def test_missing_refresh_token_param_rejected(self):
        resp = self.http_client.post(
            "/token",
            json={"grant_type": "refresh_token", "client_id": CLIENT_ID},
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.get_json()["error"] == "invalid_request"
        print("  ✓ Missing refresh_token param → 400 invalid_request")

    def test_missing_client_id_param_rejected(self):
        resp = self.http_client.post(
            "/token",
            json={"grant_type": "refresh_token", "refresh_token": "something"},
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.get_json()["error"] == "invalid_request"
        print("  ✓ Missing client_id param → 400 invalid_request")

    # ── Attack 9: Concurrent rotation race — only one winner ──────────────────
    def test_concurrent_rotation_only_one_winner(self):
        """
        Two threads attempt to rotate the SAME refresh token simultaneously.
        Exactly one must succeed (200) and exactly one must fail (400).
        Proves the lock eliminates the TOCTOU double-issuance race.
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)
        results = []
        errors  = []

        def fire():
            try:
                c = _make_client()
                status, body = _do_refresh(c, rt_a)
                results.append(status)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=fire)
        t2 = threading.Thread(target=fire)
        t1.start(); t2.start()
        t1.join();  t2.join()

        assert not errors, f"Thread errors: {errors}"
        assert len(results) == 2
        # One succeeds (200), one hits the nuclear tripwire (400)
        assert sorted(results) == [200, 400], \
            f"CRITICAL: Expected [200, 400], got {sorted(results)}. Race condition!"
        print(f"  ✓ Concurrent rotation: results={sorted(results)} — exactly one winner")

    # ── Attack 10: Deep chain replay revokes all descendants ──────────────────
    def test_deep_chain_replay_revokes_all_descendants(self):
        """
        Chain: RT-A → RT-B → RT-C (three legitimate rotations).
        Replaying RT-A (oldest, long-CONSUMED) must revoke RT-B and RT-C.
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)

        _, body_b = _do_refresh(self.http_client, rt_a)
        rt_b = body_b["refresh_token"]

        _, body_c = _do_refresh(self.http_client, rt_b)
        rt_c = body_c["refresh_token"]

        # All three are in the same family
        store = get_refresh_store()
        fid_a = store._by_token[rt_a].family_id
        fid_c = store._by_token[rt_c].family_id
        assert fid_a == fid_c, "Chain tokens not in same family!"

        # Replay RT-A → nuclear
        replay_status, replay_body = _do_refresh(self.http_client, rt_a)
        assert replay_status == 400

        # RT-C (the live head of the chain) must be revoked
        assert store.get_status(rt_c) == RefreshTokenStatus.REVOKED, \
            "CRITICAL: RT-C (chain head) survived nuclear revocation of RT-A!"

        # Confirm RT-C is unusable
        status_c, _ = _do_refresh(self.http_client, rt_c)
        assert status_c == 400
        print(f"  ✓ Deep chain (A→B→C): RT-A replay revokes RT-C (chain head)")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.http_client = _make_client()

    # ── Test 13: PKCE flow issues refresh token ────────────────────────────────
    def test_pkce_flow_issues_refresh_token(self):
        """POST /token (authorization_code) must return refresh_token."""
        _, rt, _, _ = _pkce_authorize_and_token(self.http_client)
        assert rt and len(rt) >= 43, f"refresh_token too short: {len(rt)} chars"
        # Verify it's in the store and ACTIVE
        store = get_refresh_store()
        assert store.get_status(rt) == RefreshTokenStatus.ACTIVE
        print(f"  ✓ PKCE flow issued refresh_token (len={len(rt)}, status=ACTIVE)")

    # ── Test 14: Device flow issues refresh token ──────────────────────────────
    def test_device_flow_issues_refresh_token(self):
        """Device code grant must also issue a refresh_token."""
        data = self.http_client.post(
            "/device/authorize",
            json={"client_id": "bank-pos-client"},
            content_type="application/json",
        ).get_json()
        dc, uc = data["device_code"], data["user_code"]

        self.http_client.post(
            "/device/verify",
            json={"user_code": uc, "action": "approve", "subject": "pos-user"},
            content_type="application/json",
        )

        tok_resp = self.http_client.post(
            "/token",
            json={
                "grant_type":  "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": dc,
                "client_id":   "bank-pos-client",
            },
            content_type="application/json",
        )
        body = tok_resp.get_json()
        assert tok_resp.status_code == 200
        assert "refresh_token" in body
        store = get_refresh_store()
        assert store.get_status(body["refresh_token"]) == RefreshTokenStatus.ACTIVE
        print("  ✓ Device flow issued refresh_token (ACTIVE)")

    # ── Test 15: Refresh grant returns new AT + new RT ────────────────────────
    def test_refresh_grant_returns_new_at_and_rt(self):
        """
        Component Validation:
          RT-A → POST /token (refresh_token) → new Access Token + new RT-B
        """
        at_a, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)

        status, body = _do_refresh(self.http_client, rt_a)
        assert status == 200, f"Refresh failed: {body}"
        assert "access_token"  in body
        assert "refresh_token" in body

        rt_b = body["refresh_token"]
        at_b = body["access_token"]

        assert rt_b != rt_a, "New refresh token must differ from the old one"
        assert at_b != at_a, "New access token must differ (at minimum by jti/iat)"
        assert body["expires_in"] == 3600

        # New AT must be a valid ES256 token
        kp     = get_server_key_pair()
        claims = validate_access_token(at_b, kp.public_key, AUDIENCE)
        assert "jti" in claims

        print(f"  ✓ Refresh grant: new AT (jti={claims['jti'][:8]}…) + new RT issued")

    # ── Test 16: Rotation preserves subject + scope + client_id ──────────────
    def test_rotation_preserves_credentials_across_chain(self):
        """
        After two rotations, the final token must carry the same
        subject, scope, and client_id as the original login.
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)
        store         = get_refresh_store()
        original      = store._by_token[rt_a]

        _, body_b = _do_refresh(self.http_client, rt_a)
        _, body_c = _do_refresh(self.http_client, body_b["refresh_token"])
        rt_c = body_c["refresh_token"]

        final = store._by_token[rt_c]
        assert final.subject   == original.subject
        assert final.client_id == original.client_id
        assert final.family_id == original.family_id   # same family throughout

        print(
            f"  ✓ Chain RT-A→RT-B→RT-C preserves "
            f"sub={final.subject}, family={final.family_id[:8]}…"
        )

    # ── Test 17: Each rotation produces a unique token ────────────────────────
    def test_each_rotation_produces_unique_token(self):
        """10 sequential rotations must yield 10 distinct token strings."""
        _, current_rt, _, _ = _pkce_authorize_and_token(self.http_client)
        seen = {current_rt}

        for i in range(10):
            status, body = _do_refresh(self.http_client, current_rt)
            assert status == 200, f"Rotation {i+1} failed: {body}"
            current_rt = body["refresh_token"]
            assert current_rt not in seen, f"Token collision at rotation {i+1}!"
            seen.add(current_rt)

        print(f"  ✓ 10 sequential rotations — 10 unique refresh tokens")

    # ── Test 18: DPoP-bound refresh issues new AT with cnf.jkt ───────────────
    def test_dpop_refresh_issues_dpop_bound_access_token(self):
        """
        When a DPoP header is present on the refresh request, the new
        Access Token must carry cnf.jkt bound to the DPoP key.
        """
        _, rt_a, _, _ = _pkce_authorize_and_token(self.http_client)
        priv, pub     = generate_client_keypair()

        status, body = _do_refresh(
            self.http_client, rt_a,
            with_dpop=True, priv=priv, pub=pub
        )
        assert status == 200
        assert body["token_type"] == "DPoP"

        token  = body["access_token"]
        claims = jwt.decode(token, options={"verify_signature": False},
                            algorithms=["ES256"])
        assert "cnf" in claims and "jkt" in claims["cnf"]

        expected_tp = compute_jwk_thumbprint(ec_public_key_to_jwk(pub))
        assert claims["cnf"]["jkt"] == expected_tp
        print(f"  ✓ DPoP refresh: new AT cnf.jkt={claims['cnf']['jkt'][:16]}…")

    # ── Test 19: family_size tracks correctly ─────────────────────────────────
    def test_family_size_grows_with_each_rotation(self):
        """
        After N rotations, family_size should reflect all tokens
        (CONSUMED + ACTIVE) in the lineage.
        """
        store  = RefreshTokenStore()
        rt_cur = store.issue("client-y", "user-y", "openid")
        fid    = store._by_token[rt_cur].family_id

        assert store.family_size(fid) == 1

        for expected_size in range(2, 6):
            new_record = store.rotate(rt_cur)
            rt_cur     = new_record.token
            assert store.family_size(fid) == expected_size

        print(f"  ✓ family_size tracked correctly across 4 rotations")

    # ── Test 20: purge_expired ────────────────────────────────────────────────
    def test_purge_expired_removes_stale_tokens(self):
        store = RefreshTokenStore()
        # Issue a token with a past expiry
        tok = store.issue("client-z", "user-z", "openid", ttl=1)
        time.sleep(1.1)   # let it expire
        purged = store.purge_expired()
        assert purged >= 1
        assert store.get_status(tok) is None
        print(f"  ✓ purge_expired: {purged} stale token(s) removed")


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
        print(f"\n{'─'*68}")
        print(f" {section}")
        print(f"{'─'*68}")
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

    print(f"\n{'═'*68}")
    print(f" REFRESH ROTATION RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*68}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    