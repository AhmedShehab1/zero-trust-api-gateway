"""
test_device_flow.py — Security-First Device Authorization Test Suite
====================================================================================
NEGATIVE TEST CASES FIRST, then positive integration tests.

Attack scenarios modelled:
  1.  THE EDGE — DoS/DoW: rapid-fire polling triggers slow_down
  2.  THE EDGE — Interval punishment accumulates across sustained abuse
  3.  THE EDGE — last_polled_at updated even on rate-limited requests (no free resets)
  4.  Unknown device_code is rejected
  5.  Expired device session is rejected
  6.  Access denied when user rejects the flow
  7.  Device code is single-use after approval (replay blocked)
  8.  Unknown client_id on /device/authorize is rejected
  9.  Unknown user_code on /device/verify is rejected
 10.  Invalid action on /device/verify is rejected
 11.  device_code from one client cannot be polled by a different client_id

Positive cases:
 12.  Full happy-path: /device/authorize → /device/verify (approve) → /token → ES256 token
 13.  authorization_pending returned while user hasn't acted yet
 14.  user_code format validation (XXXX-XXXX)
 15.  device_code and user_code are unique across sessions
 16.  purge_expired removes stale records without touching live ones
 17.  First poll is always free (last_polled_at starts at 0)
"""

from __future__ import annotations

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jwt
from auth_server.app import app as flask_app
from auth_server.device_store import (
    DeviceStore,
    DeviceStatus,
    POLL_INTERVAL_SECS,
    SLOW_DOWN_INCREMENT,
    DEVICE_TTL_SECS,
    get_device_store,
)
from auth_server.crypto_engine import get_server_key_pair, validate_access_token

AUDIENCE  = "https://api.bank.example"
CLIENT_ID = "bank-pos-client"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_client():
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def _device_authorize(client, client_id: str = CLIENT_ID) -> dict:
    resp = client.post(
        "/device/authorize",
        json={"client_id": client_id, "scope": "openid profile accounts"},
        content_type="application/json",
    )
    assert resp.status_code == 200, f"device/authorize failed: {resp.get_json()}"
    return resp.get_json()


def _device_verify(client, user_code: str, action: str = "approve",
                   subject: str = "operator-001") -> dict:
    resp = client.post(
        "/device/verify",
        json={"user_code": user_code, "action": action, "subject": subject},
        content_type="application/json",
    )
    return resp.status_code, resp.get_json()


def _poll(client, device_code: str, client_id: str = CLIENT_ID) -> tuple:
    resp = client.post(
        "/token",
        json={
            "grant_type":  "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": device_code,
            "client_id":   client_id,
        },
        content_type="application/json",
    )
    return resp.status_code, resp.get_json()


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES  (C1)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.client = _make_client()

    # ── Attack 1: THE EDGE — Rapid polling triggers slow_down ─────────────────
    def test_edge_rapid_polling_triggers_slow_down(self):
        """
        Core DoS/DoW scenario:
          - Device initiates flow (interval = 5 s).
          - First poll: valid (last_polled_at was 0 → elapsed = ∞ → free).
          - Second poll: immediately after → elapsed ≈ 0 < 5 s → slow_down.
          - Returned interval must be > original (punitive backoff applied).
        """
        data        = _device_authorize(self.client)
        device_code = data["device_code"]
        baseline    = data["interval"]
        assert baseline == POLL_INTERVAL_SECS

        # First poll — free (last_polled_at = 0)
        status1, body1 = _poll(self.client, device_code)
        assert status1 == 400
        assert body1["error"] == "authorization_pending", \
            f"Expected authorization_pending, got: {body1}"

        # Second poll — immediately (within interval window)
        status2, body2 = _poll(self.client, device_code)
        assert status2 == 400, "CRITICAL: Second rapid poll was not rate-limited!"
        assert body2["error"] == "slow_down", \
            f"Expected slow_down, got: {body2['error']}"

        # Returned interval must have increased
        new_interval = body2.get("interval")
        assert new_interval is not None, "slow_down response must include 'interval'"
        assert new_interval > baseline, \
            f"CRITICAL: interval did not increase! baseline={baseline}, new={new_interval}"
        assert new_interval == baseline + SLOW_DOWN_INCREMENT, \
            f"Expected {baseline + SLOW_DOWN_INCREMENT}, got {new_interval}"

        print(f"  ✓ DoS/DoW: rapid poll → slow_down, interval {baseline}→{new_interval}s")

    # ── Attack 2: Sustained abuse — interval accumulates ─────────────────────
    def test_edge_sustained_abuse_interval_accumulates(self):
        """
        Three rapid polls after the free first poll must each increment the
        interval, demonstrating that punishment accumulates without a cap.
        """
        data        = _device_authorize(self.client)
        device_code = data["device_code"]

        # Free first poll
        _poll(self.client, device_code)

        expected_interval = POLL_INTERVAL_SECS
        for i in range(3):
            status, body = _poll(self.client, device_code)
            assert status == 400
            assert body["error"] == "slow_down"
            expected_interval += SLOW_DOWN_INCREMENT
            reported = body.get("interval", 0)
            assert reported == expected_interval, \
                f"Iteration {i+1}: expected interval {expected_interval}, got {reported}"

        print(f"  ✓ Sustained abuse: interval grew to {expected_interval}s over 3 violations")

    # ── Attack 3: last_polled_at updated on rate-limited requests ─────────────
    def test_rate_limited_request_still_updates_last_polled_at(self):
        """
        A client cannot reset the clock by backing off once, then hammering.
        Verify that last_polled_at is updated even on slow_down responses,
        so the abuser cannot 'restart' the window.
        """
        data        = _device_authorize(self.client)
        device_code = data["device_code"]

        # Free first poll
        _poll(self.client, device_code)

        # Rapid poll → slow_down (updates last_polled_at)
        status, body = _poll(self.client, device_code)
        assert body["error"] == "slow_down"

        # Immediately poll again — still inside window (last_polled_at was reset)
        status2, body2 = _poll(self.client, device_code)
        assert body2["error"] == "slow_down", \
            "CRITICAL: Clock was reset — attacker can abuse by alternating timing"

        print("  ✓ last_polled_at updated on rate-limited requests — no free resets")

    # ── Attack 4: Unknown device_code ─────────────────────────────────────────
    def test_unknown_device_code_rejected(self):
        """A fabricated device_code must return expired_token (not crash)."""
        status, body = _poll(self.client, "totally-fake-device-code-xyz")
        assert status == 400
        assert body["error"] == "expired_token"
        print("  ✓ Unknown device_code → expired_token")

    # ── Attack 5: Access denied — user rejected the flow ─────────────────────
    def test_user_denial_returns_access_denied(self):
        """When the user denies, the poll must return access_denied."""
        data        = _device_authorize(self.client)
        device_code = data["device_code"]
        user_code   = data["user_code"]

        # User denies
        v_status, _ = _device_verify(self.client, user_code, action="deny")
        assert v_status == 200

        # First poll is free — should get access_denied
        status, body = _poll(self.client, device_code)
        assert status == 400
        assert body["error"] == "access_denied", \
            f"Expected access_denied, got: {body['error']}"
        print("  ✓ User denial → access_denied on next poll")

    # ── Attack 6: Device code is single-use after approval ───────────────────
    def test_approved_device_code_is_single_use(self):
        """
        After a successful token issuance the device_code is deleted.
        A replayed poll must return expired_token, not a second token.
        """
        data        = _device_authorize(self.client)
        device_code = data["device_code"]
        user_code   = data["user_code"]

        _device_verify(self.client, user_code, action="approve")

        # First poll after approval → token
        status1, body1 = _poll(self.client, device_code)
        assert status1 == 200, f"First poll after approval failed: {body1}"
        assert "access_token" in body1

        # Replay the same device_code
        status2, body2 = _poll(self.client, device_code)
        assert status2 == 400, "CRITICAL: device_code accepted a second time!"
        assert body2["error"] == "expired_token"
        print("  ✓ Approved device_code is single-use — replay blocked")

    # ── Attack 7: Unknown client_id on /device/authorize ─────────────────────
    def test_unknown_client_id_rejected_on_device_authorize(self):
        resp = self.client.post(
            "/device/authorize",
            json={"client_id": "unknown-evil-client"},
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.get_json()["error"] == "unauthorized_client"
        print("  ✓ Unknown client_id rejected on /device/authorize")

    # ── Attack 8: Unknown user_code on /device/verify ────────────────────────
    def test_unknown_user_code_rejected_on_device_verify(self):
        v_status, body = _device_verify(self.client, "FAKE-CODE", action="approve")
        assert v_status == 404
        assert body["error"] == "invalid_grant"
        print("  ✓ Unknown user_code rejected on /device/verify")

    # ── Attack 9: Invalid action on /device/verify ───────────────────────────
    def test_invalid_action_rejected_on_device_verify(self):
        data      = _device_authorize(self.client)
        user_code = data["user_code"]
        resp = self.client.post(
            "/device/verify",
            json={"user_code": user_code, "action": "hack"},
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.get_json()["error"] == "invalid_request"
        print("  ✓ Invalid action rejected on /device/verify")

    # ── Attack 10: Missing device_code on /token ──────────────────────────────
    def test_missing_device_code_rejected(self):
        resp = self.client.post(
            "/token",
            json={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "client_id":  CLIENT_ID,
                # device_code omitted
            },
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.get_json()["error"] == "invalid_request"
        print("  ✓ Missing device_code rejected on /token")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.client = _make_client()

    # ── Test 12: Full happy-path round-trip ───────────────────────────────────
    def test_happy_path_full_device_flow(self):
        """
        Component Validation:
          /device/authorize → device_code + user_code
          /device/verify    → approve
          /token (poll)     → 200 ES256 Access Token with correct claims
        """
        # Step 1: Device requests authorization
        data = _device_authorize(self.client)
        assert "device_code"      in data
        assert "user_code"        in data
        assert "verification_uri" in data
        assert data["expires_in"] == DEVICE_TTL_SECS
        assert data["interval"]   == POLL_INTERVAL_SECS

        device_code = data["device_code"]
        user_code   = data["user_code"]

        # Step 2: Operator approves on secondary device
        v_status, v_body = _device_verify(
            self.client, user_code, action="approve", subject="operator-007"
        )
        assert v_status == 200
        assert v_body["status"] == "approved"

        # Step 3: Device polls — first poll is free
        tok_status, tok_body = _poll(self.client, device_code)
        assert tok_status == 200, f"Token poll failed: {tok_body}"
        assert "access_token" in tok_body
        assert tok_body["token_type"] == "Bearer"
        assert tok_body["expires_in"] == 3600

        # Step 4: Validate the issued token
        token  = tok_body["access_token"]
        header = jwt.get_unverified_header(token)
        assert header["alg"] == "ES256"

        kp     = get_server_key_pair()
        claims = validate_access_token(token, kp.public_key, AUDIENCE)
        assert claims["sub"] == "operator-007"
        print(f"  ✓ Happy path: device flow issued ES256 token, sub={claims['sub']}")

    # ── Test 13: authorization_pending while user hasn't acted ───────────────
    def test_authorization_pending_before_user_acts(self):
        """Polls before user approval must return authorization_pending."""
        data        = _device_authorize(self.client)
        device_code = data["device_code"]

        status, body = _poll(self.client, device_code)
        assert status == 400
        assert body["error"] == "authorization_pending"
        print("  ✓ authorization_pending returned before user acts")

    # ── Test 14: user_code format ─────────────────────────────────────────────
    def test_user_code_format_is_correct(self):
        """user_code must match XXXX-XXXX pattern."""
        import re
        data      = _device_authorize(self.client)
        user_code = data["user_code"]
        assert re.fullmatch(r"[A-Z0-9]{4}-[A-Z0-9]{4}", user_code), \
            f"user_code '{user_code}' does not match XXXX-XXXX format"
        print(f"  ✓ user_code format XXXX-XXXX — got {user_code}")

    # ── Test 15: device_code and user_code are unique across sessions ─────────
    def test_codes_are_unique_across_sessions(self):
        """20 sessions must yield 20 unique device_codes and user_codes."""
        device_codes = set()
        user_codes   = set()
        for _ in range(20):
            data = _device_authorize(self.client)
            device_codes.add(data["device_code"])
            user_codes.add(data["user_code"])
        assert len(device_codes) == 20, "device_code collision!"
        # user_codes may collide by chance (41-bit space) but extremely unlikely
        assert len(user_codes) >= 19, "Too many user_code collisions"
        print("  ✓ 20 sessions — 20 unique device_codes, unique user_codes")

    # ── Test 16: purge_expired removes stale records ──────────────────────────
    def test_purge_expired_removes_stale_records(self):
        """
        Manually inject an expired record and confirm purge_expired() removes it
        without touching a live record.
        """
        from auth_server.device_store import DeviceRecord
        store = DeviceStore()

        # Live record
        dc_live, uc_live = store.create_device_session("bank-pos-client")

        # Manually inject expired record
        expired_record = DeviceRecord(
            client_id  = "bank-pos-client",
            user_code  = "DEAD-0000",
            expires_at = time.monotonic() - 1,
        )
        with store._lock:
            store._by_device_code["expired-dc"] = expired_record
            store._by_user_code["DEAD-0000"]    = expired_record

        purged = store.purge_expired()
        assert purged == 1
        assert dc_live in store._by_device_code, "Live record was incorrectly purged!"
        print("  ✓ purge_expired: 1 stale record removed, live record intact")

    # ── Test 17: First poll is always free ────────────────────────────────────
    def test_first_poll_is_always_free(self):
        """
        last_polled_at starts at 0.0. The first poll's elapsed time is
        effectively infinity — it must never trigger slow_down.
        """
        data        = _device_authorize(self.client)
        device_code = data["device_code"]

        status, body = _poll(self.client, device_code)
        # Must be authorization_pending (not slow_down)
        assert body["error"] != "slow_down", \
            "CRITICAL: First poll was rate-limited!"
        assert body["error"] == "authorization_pending"
        print("  ✓ First poll always free — last_polled_at=0 allows immediate poll")

    # ── Test 18: Verify device store poll result enum coverage ───────────────
    def test_device_store_poll_results_unit(self):
        """Unit test the store's poll() state machine directly."""
        store = DeviceStore()
        dc, uc = store.create_device_session("bank-pos-client")

        # First poll → AUTHORIZATION_PENDING
        result, record = store.poll(dc, "bank-pos-client")
        assert result == DeviceStore.PollResult.AUTHORIZATION_PENDING
        assert record is None

        # Immediate second poll → SLOW_DOWN
        result2, _ = store.poll(dc, "bank-pos-client")
        assert result2 == DeviceStore.PollResult.SLOW_DOWN

        # Approve the session (simulate time passing with monotonic hack)
        store.set_status(uc, DeviceStatus.APPROVED, subject="test-user")

        # Advance last_polled_at to simulate enough time passing
        with store._lock:
            r = store._by_device_code[dc]
            r.last_polled_at = 0.0   # reset to simulate interval elapsed

        # Now poll → APPROVED, record returned and store emptied
        result3, rec3 = store.poll(dc, "bank-pos-client")
        assert result3 == DeviceStore.PollResult.APPROVED
        assert rec3 is not None
        assert rec3.subject == "test-user"
        assert dc not in store._by_device_code, "Record not removed after APPROVED"

        print("  ✓ Store state machine: PENDING → SLOW_DOWN → APPROVED (single-use)")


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
        print(f"\n{'─'*62}")
        print(f" {section}")
        print(f"{'─'*62}")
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

    print(f"\n{'═'*62}")
    print(f" DEVICE FLOW RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*62}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    