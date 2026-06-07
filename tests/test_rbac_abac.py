"""
test_rbac_abac.py — Security-First RBAC/ABAC Test Suite
======================================================================
NEGATIVE TEST CASES FIRST, then positive integration tests.

The OWASP #1 API vulnerability — BOLA/IDOR — is the entire target here.

Attack scenarios modelled:
  1.  THE EDGE — Horizontal privilege escalation: bob reads alice's account
  2.  THE EDGE — Enumeration attack: bob iterates account IDs to find alice's
  3.  THE EDGE — RBAC-only bypass: valid scope, wrong owner → must hit ABAC
  4.  Missing RBAC scope → 403 BEFORE ABAC executes (scope short-circuits)
  5.  Token with no permissions at all → 403 from RBAC gate
  6.  Non-existent account_id → 404 (not 403, not 500)
  7.  ABAC rejects even if balance is guessed correctly (ownership, not data)
  8.  alice cannot access bob's second account (cross-user, multiple accounts)
  9.  ABAC comparison is constant-time (timing oracle prevention via C3)

Positive cases:
  10.  alice reads her own acc-alice-001 → 200, full balance unmasked
  11.  alice reads her own acc-alice-002 → 200, different currency
  12.  bob reads his own acc-bob-001 → 200, full balance unmasked
  13.  bob reads his own acc-bob-002 → 200, GBP account
  14.  RBAC fires BEFORE ABAC — wrong scope never reaches ownership check
  15.  Correct subject injected from DPoP-validated token (not user-supplied)
  16.  Balance is NEVER present in 403 response body
  17.  All four accounts accessible by their respective owners
"""

from __future__ import annotations

import sys
import os
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auth_server.resource_server import (
    resource_app,
    _ACCOUNT_DB,
    _db_get_account,
    _abac_assert_owner,
    RESOURCE_SERVER_HOST,
    MiddlewareError,
)
from auth_server.crypto_engine import get_server_key_pair, issue_access_token
from auth_server.dpop_engine import (
    generate_client_keypair,
    generate_dpop_proof,
    ec_public_key_to_jwk,
    compute_jwk_thumbprint,
)


# ─────────────────────────────────────────────────────────────────────────────
# Constants & helpers
# ─────────────────────────────────────────────────────────────────────────────

AUDIENCE = "https://api.bank.example"

# Known accounts from the mock DB — referenced by ID throughout tests
ALICE_ACC_1 = "acc-alice-001"   # owner: user-alice, EUR 12500
ALICE_ACC_2 = "acc-alice-002"   # owner: user-alice, USD 3200.50
BOB_ACC_1   = "acc-bob-001"     # owner: user-bob,   EUR 88000
BOB_ACC_2   = "acc-bob-002"     # owner: user-bob,   GBP 1050.75


def _make_resource_client():
    resource_app.config["TESTING"] = True
    return resource_app.test_client()


def _issue_dpop_token(
    subject:     str,
    permissions: list[str] = None,
) -> tuple[str, object, object]:
    """
    Issue a DPoP-bound Access Token for `subject` with `permissions`.
    Returns (access_token, private_key, public_key).
    Pass permissions=[] explicitly for an empty permissions list.
    """
    priv, pub  = generate_client_keypair()
    thumbprint = compute_jwk_thumbprint(ec_public_key_to_jwk(pub))
    kp         = get_server_key_pair()
    # Use None-check, not truthiness — [] is a valid explicit empty list
    perms      = ["read:accounts"] if permissions is None else permissions
    token      = issue_access_token(
        key_pair     = kp,
        subject      = subject,
        audience     = AUDIENCE,
        permissions  = perms,
        extra_claims = {"cnf": {"jkt": thumbprint}},
    )
    return token, priv, pub


def _account_uri(account_id: str) -> str:
    return f"{RESOURCE_SERVER_HOST}/api/accounts/{account_id}"


def _get_account(
    rc,
    account_id:   str,
    token:        str,
    priv,
    pub,
) -> tuple[int, dict]:
    """Fire GET /api/accounts/<id> with DPoP headers."""
    uri   = _account_uri(account_id)
    proof = generate_dpop_proof(priv, pub, "GET", uri, access_token=token)
    resp  = rc.get(
        f"/api/accounts/{account_id}",
        headers={
            "Authorization": f"DPoP {token}",
            "DPoP":          proof,
        },
    )
    return resp.status_code, resp.get_json()


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE TEST CASES  (C1 — The Security Unit Test Mandate)
# ─────────────────────────────────────────────────────────────────────────────

class TestNegativeCases:

    def setup_method(self):
        self.rc = _make_resource_client()

    # ── Attack 1: THE EDGE — Horizontal privilege escalation (BOLA) ───────────
    def test_edge_bob_cannot_read_alice_account(self):
        """
        Core BOLA scenario:
          - bob authenticates and receives a valid DPoP token with read:accounts.
          - bob requests alice's account (acc-alice-001).
          - RBAC passes (correct scope) but ABAC fires: owner_sub='user-alice' ≠ 'user-bob'.
          - Expected: 403 Forbidden. Balance NEVER exposed.

        This is the exact attack from OWASP API Security Top 10 #1.
        """
        token, priv, pub = _issue_dpop_token("user-bob", ["read:accounts"])
        status, body     = _get_account(self.rc, ALICE_ACC_1, token, priv, pub)

        assert status == 403, \
            f"CRITICAL: BOLA succeeded! bob read alice's account (status={status})"
        assert body["error"] == "access_denied"

        # The balance must NEVER appear in any error response
        assert "balance" not in body, \
            "CRITICAL: Balance leaked in 403 response!"
        assert "12500" not in str(body) and "12_500" not in str(body), \
            "CRITICAL: Balance value leaked in error body!"

        print(f"  ✓ BOLA blocked: bob→alice's account → 403 access_denied (balance never exposed)")

    # ── Attack 2: THE EDGE — Enumeration sweep ────────────────────────────────
    def test_edge_enumeration_attack_all_foreign_accounts_blocked(self):
        """
        An attacker with a valid read:accounts token iterates every known
        account ID. Every account belonging to a different user must return 403.
        The attacker learns no balance information for any foreign account.
        """
        # bob's token — should be blocked from alice's accounts
        bob_token, bob_priv, bob_pub = _issue_dpop_token("user-bob", ["read:accounts"])

        foreign_accounts = [ALICE_ACC_1, ALICE_ACC_2]
        for acc_id in foreign_accounts:
            status, body = _get_account(self.rc, acc_id, bob_token, bob_priv, bob_pub)
            assert status == 403, \
                f"CRITICAL: bob accessed foreign account {acc_id} (status={status})"
            assert "balance" not in body, \
                f"Balance leaked for {acc_id}!"

        # alice's token — blocked from bob's accounts
        alice_token, alice_priv, alice_pub = _issue_dpop_token("user-alice", ["read:accounts"])
        for acc_id in [BOB_ACC_1, BOB_ACC_2]:
            status, body = _get_account(self.rc, acc_id, alice_token, alice_priv, alice_pub)
            assert status == 403, \
                f"CRITICAL: alice accessed foreign account {acc_id} (status={status})"

        print(f"  ✓ Enumeration blocked: 4/4 foreign account accesses → 403")

    # ── Attack 3: RBAC-only bypass simulation ────────────────────────────────
    def test_rbac_scope_passes_but_abac_still_blocks(self):
        """
        Verify the two-layer enforcement: a token with perfect RBAC scope
        (read:accounts) is still stopped by ABAC if the subject is wrong.
        This proves RBAC alone is insufficient.
        """
        # Attacker has read:accounts — RBAC would naively approve this
        attacker_token, priv, pub = _issue_dpop_token(
            "user-attacker", ["read:accounts"]
        )
        # They know alice's account ID (perhaps from a leak or guess)
        status, body = _get_account(self.rc, ALICE_ACC_1, attacker_token, priv, pub)

        assert status == 403, \
            "CRITICAL: RBAC-only check passed the attacker through!"
        assert body["error"] == "access_denied"
        print("  ✓ RBAC scope passes, ABAC blocks: attacker→alice's account → 403")

    # ── Attack 4: Missing RBAC scope — 403 before ABAC ───────────────────────
    def test_wrong_scope_rejected_before_abac_executes(self):
        """
        A token with read:profile (wrong scope) must be rejected by the RBAC
        gate BEFORE the ABAC logic runs. This verifies layering order.

        Proof: we issue a token for user-alice with read:profile only.
        Alice OWNS acc-alice-001, so if ABAC ran first and RBAC second,
        it would incorrectly succeed. But RBAC fires first → 403.
        """
        # Token for alice — correct user, WRONG scope
        token, priv, pub = _issue_dpop_token("user-alice", ["read:profile"])
        status, body     = _get_account(self.rc, ALICE_ACC_1, token, priv, pub)

        assert status == 403, \
            f"Expected 403 from RBAC gate, got {status}"
        # The error must mention scope, not ownership — proves RBAC fired, not ABAC
        description = body.get("error_description", "")
        assert "read:accounts" in description or "scope" in description.lower(), \
            f"Error doesn't reference scope: {description}"
        assert "ownership" not in description.lower() and \
               "owner" not in description.lower(), \
            "ABAC fired before RBAC! Description mentions ownership"

        print(f"  ✓ RBAC fires before ABAC: wrong scope → 403 (scope error, not ownership)")

    # ── Attack 5: Token with NO permissions ───────────────────────────────────
    def test_empty_permissions_rejected(self):
        """A token with an empty permissions array must be rejected at RBAC."""
        token, priv, pub = _issue_dpop_token("user-alice", [])
        status, body     = _get_account(self.rc, ALICE_ACC_1, token, priv, pub)
        assert status == 403
        print("  ✓ Empty permissions list → 403 from RBAC gate")

    # ── Attack 6: Non-existent account → 404 ─────────────────────────────────
    def test_nonexistent_account_returns_404(self):
        """
        A fabricated account ID must return 404, not 403 or 500.
        (Note: high-security deployments return 404 for both not-found AND
        forbidden to prevent enumeration. This spec requires explicit 403 for
        existing-but-forbidden accounts, so 404 only fires for truly absent IDs.)
        """
        token, priv, pub = _issue_dpop_token("user-alice", ["read:accounts"])
        status, body     = _get_account(self.rc, "acc-does-not-exist", token, priv, pub)
        assert status == 404
        assert body["error"] == "not_found"
        print("  ✓ Non-existent account → 404 (not 403, not 500)")

    # ── Attack 7: bob cannot read alice's second account ─────────────────────
    def test_bob_cannot_read_alice_second_account(self):
        """Cross-user check across multiple accounts per user."""
        token, priv, pub = _issue_dpop_token("user-bob", ["read:accounts"])
        status, body     = _get_account(self.rc, ALICE_ACC_2, token, priv, pub)
        assert status == 403
        assert "balance" not in body
        print("  ✓ bob cannot access alice's second account (acc-alice-002)")

    # ── Attack 8: ABAC unit test — _abac_assert_owner rejects mismatched sub ──
    def test_abac_assert_owner_unit_rejects_wrong_subject(self):
        """
        Unit test for the ABAC helper directly.
        Verifies it raises MiddlewareError(status=403) on mismatch.
        """
        from auth_server.resource_server import AccountRecord
        record = AccountRecord(
            account_id = "acc-test-001",
            owner_sub  = "user-alice",
            balance    = 1000.0,
        )
        # Wrong subject
        try:
            _abac_assert_owner(record, "user-bob")
            assert False, "CRITICAL: _abac_assert_owner accepted wrong subject!"
        except MiddlewareError as exc:
            assert exc.status == 403
            print(f"  ✓ _abac_assert_owner unit: wrong subject → MiddlewareError(403)")

        # Correct subject — must NOT raise
        _abac_assert_owner(record, "user-alice")
        print("  ✓ _abac_assert_owner unit: correct subject → no exception")

    # ── Attack 9: C3 — constant-time ABAC comparison ─────────────────────────
    def test_abac_comparison_uses_compare_digest(self):
        """
        Verify that the ABAC ownership check uses secrets.compare_digest
        by inspecting the source code directly (static analysis).

        A timing oracle on string comparison could allow an attacker to learn
        the length or prefix of the real owner_sub through response time
        differences — compare_digest eliminates this entirely.
        """
        import inspect
        from auth_server.resource_server import _abac_assert_owner
        source = inspect.getsource(_abac_assert_owner)
        assert "compare_digest" in source, \
            "CRITICAL: _abac_assert_owner does not use secrets.compare_digest (C3 violation)!"
        print("  ✓ C3 verified: _abac_assert_owner uses secrets.compare_digest")

    # ── Attack 10: Balance never present in any error response ────────────────
    def test_balance_never_leaked_in_any_error_response(self):
        """
        Comprehensive check: iterate every account with every wrong user.
        Confirm the balance value never appears in any error response.
        """
        token, priv, pub = _issue_dpop_token("user-attacker", ["read:accounts"])
        all_balances = [str(r.balance) for r in _ACCOUNT_DB.values()]

        for acc_id in _ACCOUNT_DB:
            status, body = _get_account(self.rc, acc_id, token, priv, pub)
            assert status == 403
            body_str = str(body)
            for balance_val in all_balances:
                assert balance_val not in body_str, \
                    f"Balance {balance_val} leaked in error for {acc_id}!"

        print(f"  ✓ Balance never leaked: {len(_ACCOUNT_DB)} accounts × all balances checked")


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestPositiveCases:

    def setup_method(self):
        self.rc = _make_resource_client()

    # ── Test 10: alice reads acc-alice-001 ────────────────────────────────────
    def test_alice_reads_own_account_001(self):
        """
        Component Validation:
          alice's token + alice's account → 200 with unmasked balance.
        """
        token, priv, pub = _issue_dpop_token("user-alice", ["read:accounts"])
        status, body     = _get_account(self.rc, ALICE_ACC_1, token, priv, pub)

        assert status == 200, f"alice failed to read her own account: {body}"
        assert body["account_id"] == ALICE_ACC_1
        assert body["owner_sub"]  == "user-alice"
        assert body["balance"]    == 12_500.00
        assert body["currency"]   == "EUR"
        assert body["status"]     == "active"

        print(f"  ✓ alice reads acc-alice-001: balance={body['balance']} {body['currency']}")

    # ── Test 11: alice reads acc-alice-002 ────────────────────────────────────
    def test_alice_reads_own_account_002(self):
        """alice can access her second account (USD)."""
        token, priv, pub = _issue_dpop_token("user-alice", ["read:accounts"])
        status, body     = _get_account(self.rc, ALICE_ACC_2, token, priv, pub)

        assert status == 200
        assert body["balance"]  == 3_200.50
        assert body["currency"] == "USD"
        print(f"  ✓ alice reads acc-alice-002: balance={body['balance']} {body['currency']}")

    # ── Test 12: bob reads acc-bob-001 ────────────────────────────────────────
    def test_bob_reads_own_account_001(self):
        """bob can access his high-value EUR account."""
        token, priv, pub = _issue_dpop_token("user-bob", ["read:accounts"])
        status, body     = _get_account(self.rc, BOB_ACC_1, token, priv, pub)

        assert status == 200
        assert body["owner_sub"] == "user-bob"
        assert body["balance"]   == 88_000.00
        assert body["currency"]  == "EUR"
        print(f"  ✓ bob reads acc-bob-001: balance={body['balance']} {body['currency']}")

    # ── Test 13: bob reads acc-bob-002 ────────────────────────────────────────
    def test_bob_reads_own_account_002(self):
        """bob can access his GBP account."""
        token, priv, pub = _issue_dpop_token("user-bob", ["read:accounts"])
        status, body     = _get_account(self.rc, BOB_ACC_2, token, priv, pub)

        assert status == 200
        assert body["balance"]  == 1_050.75
        assert body["currency"] == "GBP"
        print(f"  ✓ bob reads acc-bob-002: balance={body['balance']} {body['currency']}")

    # ── Test 14: All four accounts accessible by their owners ─────────────────
    def test_all_accounts_accessible_by_correct_owner(self):
        """
        Comprehensive ownership matrix:
          alice → alice's accounts: both 200
          bob   → bob's accounts:   both 200
        """
        owners = {
            "user-alice": [ALICE_ACC_1, ALICE_ACC_2],
            "user-bob":   [BOB_ACC_1,   BOB_ACC_2],
        }
        for subject, acc_ids in owners.items():
            token, priv, pub = _issue_dpop_token(subject, ["read:accounts"])
            for acc_id in acc_ids:
                status, body = _get_account(self.rc, acc_id, token, priv, pub)
                assert status == 200, \
                    f"{subject} failed to read own account {acc_id}: {body}"
                assert body["owner_sub"] == subject
                assert isinstance(body["balance"], float)

        print("  ✓ All 4 accounts accessible by their respective owners (2×2 matrix)")

    # ── Test 15: RBAC fires before ABAC — ordering proof ─────────────────────
    def test_rbac_fires_before_abac_ordering_proof(self):
        """
        alice has read:profile but NOT read:accounts.
        She tries to access her OWN account.

        If ABAC ran first: would pass (correct owner) → then RBAC fails.
        If RBAC runs first: fails immediately → ABAC never runs.

        The error message distinguishes which layer fired.
        We assert RBAC fires first by checking the error mentions scope.
        """
        # alice — correct owner, wrong scope
        token, priv, pub = _issue_dpop_token("user-alice", ["read:profile"])
        status, body     = _get_account(self.rc, ALICE_ACC_1, token, priv, pub)

        assert status == 403
        desc = body.get("error_description", "")
        # RBAC error mentions the required scope; ABAC error mentions ownership
        assert "read:accounts" in desc or "scope" in desc.lower(), \
            f"RBAC didn't fire first — got: {desc}"
        assert "owner" not in desc.lower(), \
            f"ABAC ran before RBAC: {desc}"

        print("  ✓ Ordering confirmed: RBAC fires first (scope error), ABAC never reached")

    # ── Test 16: subject is extracted from token, not request params ──────────
    def test_subject_comes_from_validated_token_not_request(self):
        """
        The ABAC subject must come from g.subject (set by the DPoP middleware
        from the cryptographically validated token), NOT from any user-supplied
        request parameter.

        Proof: we issue a token for user-alice. The request contains no
        explicit subject parameter. The ABAC check uses the token's sub.
        """
        token, priv, pub = _issue_dpop_token("user-alice", ["read:accounts"])
        uri   = _account_uri(ALICE_ACC_1)
        proof = generate_dpop_proof(priv, pub, "GET", uri, access_token=token)

        # Attempt to inject a subject via query param — must be ignored
        resp = self.rc.get(
            f"/api/accounts/{ALICE_ACC_1}?sub=user-admin",  # ← injection attempt
            headers={
                "Authorization": f"DPoP {token}",
                "DPoP":          proof,
            },
        )
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["owner_sub"] == "user-alice"   # not "user-admin"
        print("  ✓ Subject from validated token (not request params) — injection ignored")

    # ── Test 17: Mock DB structure validation ────────────────────────────────
    def test_mock_db_has_correct_structure(self):
        """Verify the mock DB matches the spec requirements."""
        assert len(_ACCOUNT_DB) >= 2, "Need at least 2 accounts"

        # Must have accounts for at least 2 distinct users
        owners = {r.owner_sub for r in _ACCOUNT_DB.values()}
        assert len(owners) >= 2, "Need accounts for at least 2 different users"

        # Every record must have required fields
        for acc_id, record in _ACCOUNT_DB.items():
            assert record.account_id == acc_id
            assert record.owner_sub
            assert isinstance(record.balance, float)
            assert record.currency

        # Specific seed data
        assert _db_get_account(ALICE_ACC_1).owner_sub == "user-alice"
        assert _db_get_account(BOB_ACC_1).owner_sub   == "user-bob"

        print(f"  ✓ Mock DB: {len(_ACCOUNT_DB)} accounts, {len(owners)} distinct owners")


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
        print(f"\n{'─'*66}")
        print(f" {section}")
        print(f"{'─'*66}")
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

    print(f"\n{'═'*66}")
    print(f" RBAC/ABAC POLICY RESULTS — {passed}/{total} passed, {failed} failed")
    print(f"{'═'*66}")
    return failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
    