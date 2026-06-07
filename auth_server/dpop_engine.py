"""
dpop_engine.py — DPoP Proof Validation & JWK Thumbprint Engine
========================================================================
Zero-Trust API Gateway — RFC 9449 Sender-Constrained Tokens

This module is the cryptographic heart of DPoP (Demonstrating Proof of
Possession). It answers the fundamental question that standard bearer tokens
cannot: "Is the entity presenting this token the same entity that was issued it?"

──────────────────────────────────────────────────────────────────────────────
THE CORE THREAT MODEL
──────────────────────────────────────────────────────────────────────────────

Bearer token:  Anyone who HOLDS the token can USE it.
               Theft = full compromise. No recourse.

DPoP token:    The token is cryptographically BOUND to a keypair.
               Theft = useless. The attacker doesn't have the private key.

The binding is achieved via two steps:
  1. At /token:    The client proves it holds a private key by signing a
                   DPoP Proof JWT. The server embeds the public key's
                   thumbprint (cnf.jkt) in the issued Access Token.

  2. At /resource: The client re-signs a new DPoP Proof for each request.
                   The Resource Server verifies:
                     a) The DPoP proof is signed by the claimed public key.
                     b) The Access Token's cnf.jkt matches that public key.
                   → A stolen token WITHOUT the private key is worthless.

──────────────────────────────────────────────────────────────────────────────
THE CORE THREAT MODEL: JWK INJECTION ATTACK
──────────────────────────────────────────────────────────────────────────────

Attack vector:
  1. Attacker intercepts a DPoP proof in transit.
  2. Attacker replaces the `jwk` header field with THEIR OWN public key.
  3. Attacker hopes the server generates the thumbprint from the new JWK
     WITHOUT verifying the proof's signature against it first.
  4. If successful: attacker's key is bound to the token — they can now
     sign valid DPoP proofs for all subsequent requests.

Defence (enforced in this module):
  verify_dpop_proof() ALWAYS verifies the signature against the embedded
  JWK BEFORE computing the thumbprint. If the signature doesn't match the
  JWK, the proof is rejected outright — the thumbprint is never computed,
  and no token is issued.

  Order of operations is NON-NEGOTIABLE:
    1. Parse DPoP JWT header → extract embedded JWK
    2. VERIFY SIGNATURE against that JWK         ← The Edge defence
    3. Only if signature valid: compute thumbprint
    4. Only then: inject cnf.jkt into Access Token

──────────────────────────────────────────────────────────────────────────────
RFC 7638 JWK THUMBPRINT CANONICALIZATION
──────────────────────────────────────────────────────────────────────────────

The thumbprint is NOT simply a hash of the serialized JWK. It requires
strict canonicalization to ensure identical keys always produce identical
thumbprints regardless of field ordering or whitespace:

  For EC keys (P-256):
    1. Select ONLY the members: {"crv", "kty", "x", "y"}
    2. Serialize to JSON with keys in LEXICOGRAPHIC order
    3. No whitespace (compact separators)
    4. SHA-256 the UTF-8 bytes
    5. Base64url-encode, no padding

Security Requirement:
  All final comparisons of thumbprints use secrets.compare_digest.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import uuid
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric.ec import (
    EllipticCurvePublicKey,
    SECP256R1,
    generate_private_key,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DPOP_PROOF_TTL_SECS  = 60       # DPoP proofs must be fresh (prevents replay at /token)
DPOP_JWT_TYPE        = "dpop+jwt"   # RFC 9449 §4.2 — typ must be exactly this


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class DPoPError(Exception):
    """Raised for any DPoP validation failure. Always maps to HTTP 400."""


# ─────────────────────────────────────────────────────────────────────────────
# 1. RFC 7638 JWK Thumbprint
# ─────────────────────────────────────────────────────────────────────────────

# RFC 7638 §3.2 — required members per key type, in lexicographic order
_EC_THUMBPRINT_MEMBERS = ("crv", "kty", "x", "y")


def compute_jwk_thumbprint(jwk: dict[str, str]) -> str:
    """
    Compute the RFC 7638 JWK Thumbprint for an EC P-256 public key.

    Algorithm:
      1. Extract ONLY the required members in lexicographic key order.
      2. Serialize to compact JSON (no spaces, ',' and ':' separators).
      3. Encode as UTF-8 bytes.
      4. SHA-256 hash.
      5. Base64url-encode without padding.

    Args:
        jwk: A dict representing a JWK. Must contain kty, crv, x, y.
             Additional members (kid, use, alg) are silently ignored —
             this is required by RFC 7638 §3 to ensure stable thumbprints
             regardless of which optional fields are present.

    Returns:
        43-character base64url string.

    Raises:
        DPoPError: If required members are missing or kty/crv are wrong.
    """
    # Validate this is an EC P-256 key
    if jwk.get("kty") != "EC":
        raise DPoPError(f"Unsupported key type: {jwk.get('kty')}. Only EC is supported.")
    if jwk.get("crv") != "P-256":
        raise DPoPError(f"Unsupported curve: {jwk.get('crv')}. Only P-256 is supported.")

    # Validate required members are present
    for member in _EC_THUMBPRINT_MEMBERS:
        if member not in jwk:
            raise DPoPError(f"JWK missing required member for thumbprint: '{member}'")

    # Step 1+2: Extract and serialize in strict lexicographic order
    canonical = {k: jwk[k] for k in _EC_THUMBPRINT_MEMBERS}   # crv, kty, x, y
    serialized = json.dumps(canonical, separators=(",", ":"), sort_keys=True)

    # Step 3+4: UTF-8 → SHA-256
    digest = hashlib.sha256(serialized.encode("utf-8")).digest()

    # Step 5: Base64url without padding
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


# ─────────────────────────────────────────────────────────────────────────────
# 2. EC Public Key ↔ JWK Interop
# ─────────────────────────────────────────────────────────────────────────────

def ec_public_key_from_jwk(jwk: dict[str, str]) -> EllipticCurvePublicKey:
    """
    Reconstruct a cryptography EllipticCurvePublicKey from a JWK dict.

    This is used to verify the DPoP proof's signature against the key
    embedded in its own header — the core of The Edge defence.

    The reconstruction path:
      base64url(x) + base64url(y) → raw P-256 uncompressed point (65 bytes)
      → EllipticCurvePublicKey via from_encoded_point

    Raises:
        DPoPError: If the JWK is malformed or the point is invalid.
    """
    if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
        raise DPoPError("DPoP JWK must be an EC P-256 key")

    try:
        x_bytes = _b64url_decode(jwk["x"])
        y_bytes = _b64url_decode(jwk["y"])
    except (KeyError, Exception) as exc:
        raise DPoPError(f"Invalid JWK x/y coordinates: {exc}") from exc

    if len(x_bytes) != 32 or len(y_bytes) != 32:
        raise DPoPError(
            f"P-256 x/y must be 32 bytes each, got x={len(x_bytes)}, y={len(y_bytes)}"
        )

    # Build uncompressed point: 0x04 || x (32 bytes) || y (32 bytes)
    uncompressed = b"\x04" + x_bytes + y_bytes

    try:
        from cryptography.hazmat.primitives.asymmetric.ec import (
            EllipticCurvePublicKey,
            SECP256R1,
        )
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        from cryptography.hazmat.primitives.asymmetric.ec import (
            EllipticCurvePublicNumbers,
            SECP256R1,
        )
        # Use from_encoded_point for direct uncompressed point import
        from cryptography.hazmat.primitives.asymmetric.ec import (
            EllipticCurvePublicKey,
        )
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives.asymmetric.ec import (
            EllipticCurvePublicNumbers,
        )

        x_int = int.from_bytes(x_bytes, "big")
        y_int = int.from_bytes(y_bytes, "big")
        pub_numbers = EllipticCurvePublicNumbers(x=x_int, y=y_int, curve=SECP256R1())
        return pub_numbers.public_key(default_backend())
    except Exception as exc:
        raise DPoPError(f"Failed to reconstruct EC public key: {exc}") from exc


def ec_public_key_to_jwk(public_key: EllipticCurvePublicKey) -> dict[str, str]:
    """
    Serialize an EllipticCurvePublicKey to a minimal JWK dict.
    Used client-side to embed the public key in DPoP proof headers.
    """
    raw = public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    assert raw[0] == 0x04
    return {
        "kty": "EC",
        "crv": "P-256",
        "x":   _b64url_encode(raw[1:33]),
        "y":   _b64url_encode(raw[33:65]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. DPoP Proof Validation  (The Edge Defence)
# ─────────────────────────────────────────────────────────────────────────────

def verify_dpop_proof(
    dpop_header_value: str,
    expected_htm:      str,          # HTTP method, e.g. "POST"
    expected_htu:      str,          # HTTP URI,    e.g. "https://auth.bank.example/token"
    access_token:      str | None = None,  # If provided, verify ath claim 
) -> dict[str, Any]:
    """
    Validate a DPoP Proof JWT per RFC 9449 §4.3.

    Validation steps (ORDER IS SECURITY-CRITICAL):
      1.  Parse the JWT header WITHOUT verification to extract the embedded JWK.
      2.  Validate the JWK structure (must be EC P-256, must have x/y/kty/crv).
      3.  Reconstruct the EllipticCurvePublicKey from the JWK.
      4.  *** VERIFY THE SIGNATURE against the reconstructed key. ***
              This is The Edge defence: an attacker who swaps the JWK in the
              header but signs with a different key fails here. The thumbprint
              is NEVER computed for an unverified proof.
      5.  Verify typ == "dpop+jwt" (prevents access tokens being used as proofs).
      6.  Verify alg is in the EC whitelist (ES256 only — no HS256 downgrade).
      7.  Verify jti is present (replay detection handle).
      8.  Verify iat is recent (proof must be fresh, within DPOP_PROOF_TTL_SECS).
      9.  Verify htm matches the expected HTTP method (case-insensitive).
      10. Verify htu matches the expected HTTP URI.
      11. If access_token provided: verify ath == BASE64URL(SHA256(token)).
      12. Compute and return the JWK thumbprint.

    Returns:
        dict with keys: "claims" (decoded payload), "jwk" (embedded key),
        "thumbprint" (RFC 7638 base64url string).

    Raises:
        DPoPError: On any validation failure. Message is safe to surface as
                   error_description in the OAuth error response.
    """
    if not dpop_header_value or not dpop_header_value.strip():
        raise DPoPError("DPoP header is missing or empty")

    # ── Step 1: Read header without verification ──────────────────────────────
    try:
        unverified_header = jwt.get_unverified_header(dpop_header_value)
    except Exception as exc:
        raise DPoPError(f"Malformed DPoP JWT header: {exc}") from exc

    # ── Step 2: Validate the embedded JWK ────────────────────────────────────
    embedded_jwk = unverified_header.get("jwk")
    if not embedded_jwk or not isinstance(embedded_jwk, dict):
        raise DPoPError("DPoP header must contain an embedded 'jwk' claim")

    # The embedded JWK must NOT contain the private key scalar 'd'
    if "d" in embedded_jwk:
        raise DPoPError("DPoP JWK must not contain private key material ('d')")

    # ── Step 3: Reconstruct the public key from the embedded JWK ──────────────
    try:
        dpop_public_key = ec_public_key_from_jwk(embedded_jwk)
    except DPoPError:
        raise
    except Exception as exc:
        raise DPoPError(f"Cannot reconstruct public key from DPoP JWK: {exc}") from exc

    # ── Step 4: THE EDGE DEFENCE — Verify signature against embedded key ──────
    # This MUST happen before we trust anything in the payload or compute the
    # thumbprint. An attacker who swaps the jwk header field would need to
    # re-sign the entire JWT with the corresponding private key — impossible
    # without it.
    try:
        claims = jwt.decode(
            dpop_header_value,
            key       = dpop_public_key,
            algorithms= ["ES256"],           # Only EC; no symmetric downgrade
            options   = {
                "verify_exp": False,          # DPoP proofs use iat+TTL, not exp
                "verify_aud": False,          # No aud in DPoP proofs
                "require":    ["jti", "htm", "htu", "iat"],
            },
        )
    except jwt.InvalidSignatureError as exc:
        raise DPoPError(
            "DPoP proof signature verification failed. "
            "The proof was not signed by the key embedded in its own header. "
            "Possible JWK injection attack."
        ) from exc
    except jwt.InvalidAlgorithmError as exc:
        raise DPoPError(f"DPoP proof uses a non-EC algorithm: {exc}") from exc
    except jwt.MissingRequiredClaimError as exc:
        raise DPoPError(f"DPoP proof missing required claim: {exc}") from exc
    except jwt.PyJWTError as exc:
        raise DPoPError(f"DPoP proof JWT error: {exc}") from exc

    # ── Step 5: Validate typ == "dpop+jwt" ────────────────────────────────────
    typ = unverified_header.get("typ", "")
    if not secrets.compare_digest(typ.lower().encode(), DPOP_JWT_TYPE.encode()):
        raise DPoPError(
            f"DPoP JWT typ must be 'dpop+jwt', got '{typ}'. "
            "This prevents access tokens from being misused as DPoP proofs."
        )

    # ── Step 6: Algorithm whitelist (constant-time) ───────────────────────────
    alg = unverified_header.get("alg", "")
    if not secrets.compare_digest(alg.encode(), b"ES256"):
        raise DPoPError(f"DPoP alg must be ES256, got '{alg}'")

    # ── Step 7: jti presence already enforced by PyJWT 'require' above ────────
    if not claims.get("jti"):
        raise DPoPError("DPoP jti is present but empty")

    # ── Step 8: iat freshness check ───────────────────────────────────────────
    iat = claims.get("iat", 0)
    now = int(time.time())
    age = now - iat
    if age < 0:
        raise DPoPError(f"DPoP proof iat is in the future (clock skew: {-age}s)")
    if age > DPOP_PROOF_TTL_SECS:
        raise DPoPError(
            f"DPoP proof has expired (age={age}s, max={DPOP_PROOF_TTL_SECS}s). "
            "Generate a fresh proof for each request."
        )

    # ── Step 9: htm (HTTP method) check ──────────────────────────────────────
    proof_htm = claims.get("htm", "")
    if not secrets.compare_digest(
        proof_htm.upper().encode(),
        expected_htm.upper().encode()
    ):
        raise DPoPError(
            f"DPoP htm mismatch: proof says '{proof_htm}', "
            f"request is '{expected_htm}'"
        )

    # ── Step 10: htu (HTTP URI) check ─────────────────────────────────────────
    proof_htu = claims.get("htu", "")
    if not secrets.compare_digest(proof_htu.encode(), expected_htu.encode()):
        raise DPoPError(
            f"DPoP htu mismatch: proof says '{proof_htu}', "
            f"expected '{expected_htu}'"
        )

    # ── Step 11: ath (access token hash) — required on resource requests ──────
    if access_token is not None:
        expected_ath = _compute_ath(access_token)
        proof_ath    = claims.get("ath", "")
        if not proof_ath:
            raise DPoPError("DPoP proof missing 'ath' claim (required when access token present)")
        if not secrets.compare_digest(
            proof_ath.encode("ascii"),
            expected_ath.encode("ascii")
        ):
            raise DPoPError("DPoP ath claim does not match the presented access token")

    # ── Step 12: Compute thumbprint (only reached if signature is valid) ──────
    thumbprint = compute_jwk_thumbprint(embedded_jwk)

    return {
        "claims":     claims,
        "jwk":        embedded_jwk,
        "thumbprint": thumbprint,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Client-Side DPoP Proof Generator  (used in tests to simulate a client)
# ─────────────────────────────────────────────────────────────────────────────

def generate_dpop_proof(
    private_key:  Any,               # EllipticCurvePrivateKey
    public_key:   EllipticCurvePublicKey,
    htm:          str,
    htu:          str,
    access_token: str | None = None,  # If provided, include ath claim
    jti:          str | None = None,  # Override for replay tests
    iat:          int | None = None,  # Override for freshness tests
) -> str:
    """
    Generate a valid DPoP Proof JWT (client-side simulation for tests).

    Header:
      typ  "dpop+jwt"
      alg  "ES256"
      jwk  <embedded public key — NO 'd' field>

    Payload:
      jti  UUID4 (unique per proof — replay detection handle)
      htm  HTTP method
      htu  HTTP URI
      iat  Current Unix time
      ath  BASE64URL(SHA256(access_token))  — only if access_token given
    """
    jwk_embed = ec_public_key_to_jwk(public_key)

    payload: dict[str, Any] = {
        "jti": jti or str(uuid.uuid4()),
        "htm": htm,
        "htu": htu,
        "iat": iat if iat is not None else int(time.time()),
    }

    if access_token is not None:
        payload["ath"] = _compute_ath(access_token)

    return jwt.encode(
        payload,
        key       = private_key,
        algorithm = "ES256",
        headers   = {
            "typ": "dpop+jwt",
            "jwk": jwk_embed,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = s + "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(pad)


def _compute_ath(access_token: str) -> str:
    """BASE64URL(SHA256(ASCII(access_token))) — RFC 9449 §4.2."""
    digest = hashlib.sha256(access_token.encode("ascii")).digest()
    return _b64url_encode(digest)


def generate_client_keypair() -> tuple[Any, EllipticCurvePublicKey]:
    """Generate a fresh ES256 client keypair for DPoP use in tests."""
    private_key = generate_private_key(SECP256R1())
    return private_key, private_key.public_key()
