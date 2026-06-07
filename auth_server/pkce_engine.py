"""
pkce_engine.py — PKCE Cryptographic Operations
=======================================================
Zero-Trust API Gateway — PKCE Verification Core

This module owns the pure cryptographic operations for PKCE (RFC 7636):

  generate_code_verifier()   — Client-side: produce a high-entropy verifier.
  derive_code_challenge()    — Client-side: SHA-256 + base64url → challenge.
  verify_pkce_challenge()    — Server-side: constant-time comparison (C3).

All three functions are exercised in negative test cases before the /token
endpoint is wired up, satisfying C1.

Security Notes:
  - S256 is the ONLY supported method. `plain` is categorically rejected.
    A `plain` challenge leaks the verifier over the wire if TLS is stripped,
    and completely undermines the PKCE guarantee for confidential channels.
  - `secrets.compare_digest` is used for the final comparison (C3).
    A timing-safe comparison prevents an attacker from learning the number of
    correct prefix bytes via response latency measurements.
  - The verifier is 96 bytes of entropy (base64url → 128-char string),
    exceeding RFC 7636's 43–128 char requirement and making brute-force
    computationally infeasible (2^768 search space).
"""

from __future__ import annotations

import base64
import hashlib
import secrets


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

SUPPORTED_METHOD    = "S256"
VERIFIER_BYTE_LEN   = 96    # 96 random bytes → 128-char base64url string


# ──────────────────────────────────────────────────────────────────────────────
# Client-Side Helpers  (used in tests to simulate a legitimate client)
# ──────────────────────────────────────────────────────────────────────────────

def generate_code_verifier() -> str:
    """
    Generate a cryptographically random code_verifier.

    RFC 7636 §4.1:
      code_verifier = 43*128VSCHAR
      VSCHAR        = %x2D / %x2E / %x30-39 / %x41-5A / %x5F / %x61-7A / %x7E

    We use secrets.token_urlsafe which produces base64url characters, all of
    which are in the VSCHAR set.

    Returns:
        A 128-character URL-safe base64 string (96 bytes of entropy).
    """
    return secrets.token_urlsafe(VERIFIER_BYTE_LEN)


def derive_code_challenge(code_verifier: str) -> str:
    """
    Derive the S256 code_challenge from the verifier.

    Algorithm (RFC 7636 §4.2):
      code_challenge = BASE64URL(SHA256(ASCII(code_verifier)))

    The result has NO padding ('=' characters are stripped) per
    RFC 4648 §5, matching what browsers and OAuth libraries produce.

    Args:
        code_verifier: The raw verifier string from generate_code_verifier().

    Returns:
        43-character base64url-encoded SHA-256 hash (no padding).
    """
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


# ──────────────────────────────────────────────────────────────────────────────
# Server-Side Verification
# ──────────────────────────────────────────────────────────────────────────────

class PKCEVerificationError(Exception):
    """Raised when PKCE verification fails for any reason."""


def verify_pkce_challenge(
    code_verifier:  str,
    stored_challenge: str,
    method:         str,
) -> None:
    """
    Verify the presented code_verifier against the stored code_challenge.

    Steps:
      1. Reject any method that is not "S256" — no plain-text downgrade.
      2. Re-derive the challenge from the presented verifier.
      3. Compare using secrets.compare_digest (C3 — constant-time).
      4. Raise PKCEVerificationError on any mismatch.

    Args:
        code_verifier:    The raw verifier presented by the client at /token.
        stored_challenge: The challenge stored when /authorize was called.
        method:           Must be "S256". Anything else raises immediately.

    Raises:
        PKCEVerificationError: On method mismatch, empty inputs, or hash
                               mismatch.

    Note:
        This function deliberately provides the SAME error message for all
        failure modes ("invalid_grant") to prevent oracle attacks where an
        attacker distinguishes "wrong method" from "wrong verifier".
    """
    # ── Guard: reject empty inputs before doing any computation ──────────────
    if not code_verifier or not stored_challenge:
        raise PKCEVerificationError("invalid_grant")

    # ── Guard: reject plain method (downgrade attack) ─────────────────────────
    if not secrets.compare_digest(method.encode(), SUPPORTED_METHOD.encode()):
        raise PKCEVerificationError("invalid_grant")

    # ── Re-derive the challenge from the presented verifier ───────────────────
    try:
        presented_challenge = derive_code_challenge(code_verifier)
    except Exception:
        raise PKCEVerificationError("invalid_grant")

    # ── Constant-time comparison ─────────────────────────────────────────
    # secrets.compare_digest is safe against timing side-channels.
    # Both operands are 43-char ASCII strings of equal known length, so timing
    # is stable regardless of where the first divergence occurs.
    if not secrets.compare_digest(
        presented_challenge.encode("ascii"),
        stored_challenge.encode("ascii"),
    ):
        raise PKCEVerificationError("invalid_grant")

    # Implicit return None on success.
    