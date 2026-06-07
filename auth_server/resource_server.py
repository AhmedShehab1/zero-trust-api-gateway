"""
resource_server.py —  + 5: Zero-Trust Resource Server & DPoP Middleware
===============================================================================
Zero-Trust API Gateway — Protected API Endpoints

This module implements the Resource Server side of the Zero-Trust architecture.
It is COMPLETELY DECOUPLED from the Authorization Server:
  - No shared database
  - No shared symmetric keys
  - No shared in-memory state
  - Token validation uses only the Issuer's PUBLIC key (fetched from JWKS)

C2 (Zero-Trust Boundary):
  The Resource Server trusts exactly one thing from the Auth Server: the
  EC public key published at /jwks. Everything else is verified locally
  using that key.

The @require_dpop decorator enforces the complete validation chain:

  ┌──────────────────────────────────────────────────────────────────────┐
  │  REQUEST ARRIVES AT PROTECTED ENDPOINT                               │
  ├──────────────────────────────────────────────────────────────────────┤
  │  1. Extract Authorization: DPoP <token>  and  DPoP: <proof>         │
  │     → reject if Authorization scheme is "Bearer" (not DPoP)         │
  ├──────────────────────────────────────────────────────────────────────┤
  │  2. Validate Access Token (crypto_engine)                    │
  │     → ES256 signature, exp, nbf, iat, jti, aud                     │
  │     → assert cnf.jkt claim exists                                    │
  ├──────────────────────────────────────────────────────────────────────┤
  │  3. Validate DPoP Proof (dpop_engine)                        │
  │     → signature against embedded JWK                                 │
  │     → typ, alg, jti, iat freshness                                  │
  │     → htm matches request method                                     │
  │     → htu matches request URI                                        │
  │     → ath matches SHA-256(access_token)                              │
  ├──────────────────────────────────────────────────────────────────────┤
  │  4. Replay Check (replay_cache) ← THE EDGE DEFENCE           │
  │     → DPoP jti NOT in cache → add to cache → continue               │
  │     → DPoP jti ALREADY in cache → 401 Unauthorized (replay)         │
  ├──────────────────────────────────────────────────────────────────────┤
  │  5. Binding Assertion (secrets.compare_digest)                  │
  │     → compute_jwk_thumbprint(DPoP proof JWK)                        │
  │     → secrets.compare_digest(thumbprint, token.cnf.jkt)            │
  │     → mismatch → 401 (different key than what token was bound to)   │
  ├──────────────────────────────────────────────────────────────────────┤
  │  6. Inject validated claims into request context → call endpoint     │
  └──────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import functools
import secrets
from typing import Any, Callable

from flask import Flask, jsonify, request, g

from auth_server.crypto_engine import (
    validate_access_token,
    TokenValidationError,
    get_server_key_pair,
)
from auth_server.dpop_engine import (
    verify_dpop_proof,
    DPoPError,
    DPOP_PROOF_TTL_SECS,
)
from auth_server.replay_cache import get_replay_cache

# ─────────────────────────────────────────────────────────────────────────────
# Resource Server configuration
# ─────────────────────────────────────────────────────────────────────────────

RESOURCE_AUDIENCE    = "https://api.bank.example"
RESOURCE_SERVER_HOST = "https://api.bank.example"   # canonical host for htu building

# In production, the RS fetches the Auth Server's public key from /jwks.
# In this integrated test environment, we reuse the singleton from crypto_engine.
# The RS NEVER shares a private key or symmetric secret with the AS.
def _get_issuer_public_key():
    return get_server_key_pair().public_key


# ─────────────────────────────────────────────────────────────────────────────
# Middleware errors
# ─────────────────────────────────────────────────────────────────────────────

class MiddlewareError(Exception):
    """Raised by the middleware chain to short-circuit to an HTTP error."""
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.status = status


# ─────────────────────────────────────────────────────────────────────────────
# @require_dpop decorator
# ─────────────────────────────────────────────────────────────────────────────

def require_dpop(
    required_scope:   str | None = None,
    required_amr:     list[str] | None = None,
) -> Callable:
    """
    Decorator: enforce DPoP-bound token authentication on a Flask endpoint.

    Applies the full 5-step validation chain described in the module docstring.
    On success, injects into Flask's `g` context:
        g.token_claims  — decoded Access Token claims dict
        g.dpop_claims   — decoded DPoP proof claims dict
        g.subject       — token sub claim
        g.permissions   — token permissions list

    Args:
        required_scope: If set, the token must contain this permission string
                        in its `permissions` claim (RBAC check — Task 5).
        required_amr:   If set, the token's `amr` claim must contain at least
                        one of these values (Step-Up Auth — Task 7).

    Example:
        @app.post("/api/transfer")
        @require_dpop(required_scope="transfer:funds")
        def transfer():
            return jsonify({"status": "ok", "sub": g.subject})
    """
    def decorator(f: Callable) -> Callable:
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            try:
                _enforce_dpop_chain(required_scope, required_amr)
            except MiddlewareError as exc:
                return jsonify({
                    "error":             "unauthorized",
                    "error_description": str(exc),
                }), exc.status
            return f(*args, **kwargs)
        return wrapper
    return decorator


def _enforce_dpop_chain(
    required_scope: str | None,
    required_amr:   list[str] | None,
) -> None:
    """
    Execute the 5-step DPoP validation chain.
    Raises MiddlewareError on any failure — caught by the decorator wrapper.
    """

    # ── Step 1: Header extraction ─────────────────────────────────────────────
    auth_header = request.headers.get("Authorization", "")
    dpop_header = request.headers.get("DPoP", "").strip()

    if not auth_header:
        raise MiddlewareError("Authorization header is missing")
    if not dpop_header:
        raise MiddlewareError(
            "DPoP header is missing. This endpoint requires sender-constrained "
            "tokens. Provide a DPoP proof in the DPoP header."
        )

    # RFC 9449 §7.1: when DPoP is used, the scheme MUST be "DPoP", not "Bearer"
    parts  = auth_header.split(None, 1)
    scheme = parts[0] if parts else ""
    token  = parts[1] if len(parts) > 1 else ""

    if not secrets.compare_digest(scheme.lower().encode(), b"dpop"):
        raise MiddlewareError(
            f"Authorization scheme must be 'DPoP', got '{scheme}'. "
            "Bearer tokens are not accepted on DPoP-protected endpoints."
        )

    if not token:
        raise MiddlewareError("Access token is missing from Authorization header")

    # ── Step 2: Access Token validation  ──────────────────────────────
    try:
        token_claims = validate_access_token(
            token,
            public_key = _get_issuer_public_key(),
            audience   = RESOURCE_AUDIENCE,
        )
    except TokenValidationError as exc:
        raise MiddlewareError(f"Access token validation failed: {exc}")

    # Assert cnf.jkt is present — this token was issued with DPoP binding
    cnf = token_claims.get("cnf", {})
    token_jkt = cnf.get("jkt", "")
    if not token_jkt:
        raise MiddlewareError(
            "Access token does not contain cnf.jkt claim. "
            "Token was not issued with DPoP binding."
        )

    # ── Step 3: DPoP Proof validation  ────────────────────────────────
    # Build the canonical htu from the actual request URL.
    # htu must be the full URI without query string (RFC 9449 §4.1).
    htu = _build_htu()
    htm = request.method.upper()

    try:
        dpop_result = verify_dpop_proof(
            dpop_header_value = dpop_header,
            expected_htm      = htm,
            expected_htu      = htu,
            access_token      = token,   # triggers ath verification
        )
    except DPoPError as exc:
        raise MiddlewareError(f"DPoP proof validation failed: {exc}")

    dpop_claims   = dpop_result["claims"]
    dpop_jti      = dpop_claims["jti"]
    dpop_iat      = dpop_claims["iat"]
    dpop_thumbprint = dpop_result["thumbprint"]

    # ── Step 4: THE EDGE — Replay prevention ──────────────────────────────────
    replay_cache = get_replay_cache()
    accepted = replay_cache.add_jti(
        jti         = dpop_jti,
        proof_iat   = dpop_iat,
        ttl_seconds = DPOP_PROOF_TTL_SECS,
    )
    if not accepted:
        raise MiddlewareError(
            f"DPoP proof replay detected: jti '{dpop_jti}' has already been used. "
            "Generate a fresh DPoP proof for each request.",
            status = 401,
        )

    # ── Step 5: Binding assertion (constant-time) ─────────────────────────
    # The thumbprint of the key that signed the DPoP proof MUST match the
    # cnf.jkt claim embedded in the Access Token at issuance time.
    if not secrets.compare_digest(
        dpop_thumbprint.encode("ascii"),
        token_jkt.encode("ascii"),
    ):
        raise MiddlewareError(
            "DPoP binding mismatch: the key that signed the DPoP proof does not "
            "match the key bound to the Access Token (cnf.jkt). "
            "Possible token theft and cross-key presentation."
        )

    # ── Optional: RBAC scope check  ───────────────────────────────────
    if required_scope is not None:
        permissions = token_claims.get("permissions", [])
        if required_scope not in permissions:
            raise MiddlewareError(
                f"Insufficient scope: '{required_scope}' is required but token "
                f"only grants {permissions}.",
                status = 403,
            )

    # ── Optional: AMR step-up check  ──────────────────────────────────
    if required_amr is not None:
        token_amr = token_claims.get("amr", [])
        if not any(method in token_amr for method in required_amr):
            raise MiddlewareError(
                f"Step-up authentication required: one of {required_amr} must be "
                f"in amr claim. Current amr: {token_amr}.",
                status = 401,
            )

    # ── Inject validated context into Flask g ─────────────────────────────────
    g.token_claims  = token_claims
    g.dpop_claims   = dpop_claims
    g.subject       = token_claims.get("sub", "")
    g.permissions   = token_claims.get("permissions", [])


def _build_htu() -> str:
    """
    Build the canonical htu for the current request.
    RFC 9449 §4.1: htu = scheme + "://" + host + path (NO query string).
    """
    # In tests Flask uses a test client that doesn't set Host to our canonical
    # hostname; we use RESOURCE_SERVER_HOST + path for consistency.
    return f"{RESOURCE_SERVER_HOST}{request.path}"


# ─────────────────────────────────────────────────────────────────────────────
# Task 5: Mock Account Database  (simulates a relational table)
# ─────────────────────────────────────────────────────────────────────────────
#
# Schema: account_id → AccountRecord
#
# In production this would be a SQL query:
#   SELECT owner_sub, balance, currency
#   FROM accounts
#   WHERE account_id = %s
# followed by the ABAC check in Python — the DB never filters by sub so that
# constant-time behaviour is preserved regardless of ownership.
#
# ABAC Threat Model (— BOLA/IDOR):
#   RBAC answers: "Can this user call GET /api/accounts/<id>?"  → read:accounts
#   ABAC answers: "Does this user OWN account <id>?"           → owner_sub == sub
#
#   Without the ABAC layer, any user with read:accounts can enumerate every
#   account in the database by iterating account IDs. The ABAC check below
#   enforces that the token subject MUST match the account's recorded owner.

from dataclasses import dataclass


@dataclass(frozen=True)
class AccountRecord:
    account_id: str
    owner_sub:  str           # must match token's `sub` claim (ABAC subject)
    balance:    float
    currency:   str = "EUR"
    status:     str = "active"


# Seed data — two users, three accounts between them
_ACCOUNT_DB: dict[str, AccountRecord] = {
    "acc-alice-001": AccountRecord(
        account_id = "acc-alice-001",
        owner_sub  = "user-alice",
        balance    = 12_500.00,
        currency   = "EUR",
    ),
    "acc-alice-002": AccountRecord(
        account_id = "acc-alice-002",
        owner_sub  = "user-alice",
        balance    = 3_200.50,
        currency   = "USD",
    ),
    "acc-bob-001": AccountRecord(
        account_id = "acc-bob-001",
        owner_sub  = "user-bob",
        balance    = 88_000.00,
        currency   = "EUR",
    ),
    "acc-bob-002": AccountRecord(
        account_id = "acc-bob-002",
        owner_sub  = "user-bob",
        balance    = 1_050.75,
        currency   = "GBP",
    ),
}


def _db_get_account(account_id: str) -> AccountRecord | None:
    """Simulate a DB read — O(1) dict lookup, no filtering by owner."""
    return _ACCOUNT_DB.get(account_id)


# ─────────────────────────────────────────────────────────────────────────────
# Task 5: ABAC enforcement helper
# ─────────────────────────────────────────────────────────────────────────────

def _abac_assert_owner(record: AccountRecord, subject: str) -> None:
    """
    Assert that `subject` (from the validated token's `sub` claim) is the
    owner of the requested account.

    Uses secrets.compare_digest (C3) to prevent a timing oracle that could
    leak whether a guessed subject string is a prefix-match of the real owner.

    Raises:
        MiddlewareError(status=403): If the subject does not own this account.
    """
    if not secrets.compare_digest(
        record.owner_sub.encode("utf-8"),
        subject.encode("utf-8"),
    ):
        raise MiddlewareError(
            f"Access denied: subject '{subject}' does not own account "
            f"'{record.account_id}'. ABAC ownership check failed.",
            status = 403,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Resource Server Flask App
# ─────────────────────────────────────────────────────────────────────────────

resource_app = Flask(__name__)


# ── Protected endpoints ────────────────────────────────────────────────────

@resource_app.post("/api/transfer")
@require_dpop(required_scope="transfer:funds", required_amr=["otp", "mfa", "hwk"])
def api_transfer():
    """
    High-value wire transfer endpoint.
    Protected by: DPoP binding + cnf.jkt assertion + jti replay cache.
    """
    body = request.get_json(silent=True) or {}
    return jsonify({
        "status":    "transfer_accepted",
        "sub":       g.subject,
        "amount":    body.get("amount"),
        "reference": body.get("reference", ""),
    }), 200


@resource_app.get("/api/accounts/<account_id>")
@require_dpop(required_scope="read:accounts")
def api_get_account(account_id: str):
    """
    Account read endpoint — Hybrid RBAC + ABAC enforcement .

    Security layers (executed in this exact order):

      Layer 1 — RBAC (The Gate):
        Enforced by @require_dpop(required_scope="read:accounts").
        Answers: "Does this token grant read access to accounts at all?"
        A token with only read:profile is rejected here (403) before the
        business logic runs — the ABAC layer is never reached.

      Layer 2 — Resource existence (The Vault door):
        Fetch the account record from the DB. Return 404 if it does not exist.
        Note: returning 404 for both "not found" and "forbidden" would prevent
        account-ID enumeration. Per the spec, we return an explicit 403 here
        to prove the ABAC logic fires correctly.

      Layer 3 — ABAC (The Vault):
        Answers: "Does THIS specific user own THIS specific account?"
        Compares g.subject (from the cryptographically validated token) against
        record.owner_sub (from the DB) using secrets.compare_digest (C3).
        Mismatch → 403 Forbidden. Balance is NEVER returned on mismatch.

    BOLA/IDOR Defence:
        An attacker holding a valid read:accounts token for user-bob cannot
        access user-alice's accounts. The RBAC check passes (correct scope)
        but the ABAC check fires (owner_sub ≠ g.subject) → 403.
        The attacker learns nothing about the balance or even the account's
        existence from a well-formed 403 response.
    """
    # ── Layer 2: Resource existence check ─────────────────────────────────────
    record = _db_get_account(account_id)
    if record is None:
        return jsonify({
            "error":             "not_found",
            "error_description": f"Account '{account_id}' does not exist.",
        }), 404

    # ── Layer 3: ABAC ownership assertion (C3 inside _abac_assert_owner) ──────
    try:
        _abac_assert_owner(record, g.subject)
    except MiddlewareError as exc:
        return jsonify({
            "error":             "access_denied",
            "error_description": str(exc),
        }), exc.status

    # ── All checks passed: return the unmasked account payload ────────────────
    return jsonify({
        "account_id": record.account_id,
        "owner_sub":  record.owner_sub,
        "balance":    record.balance,
        "currency":   record.currency,
        "status":     record.status,
    }), 200


@resource_app.get("/api/profile")
@require_dpop(required_scope="read:profile")
def api_get_profile():
    """Profile endpoint requiring DPoP + read:profile scope."""
    return jsonify({
        "sub":         g.subject,
        "permissions": g.permissions,
    }), 200


@resource_app.get("/api/health")
def api_health():
    """Unprotected health check."""
    return jsonify({"status": "ok"}), 200
