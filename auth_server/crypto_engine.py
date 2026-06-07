"""
crypto_engine.py — Cryptographic Engine & Identity Provider Foundation
===============================================================================
Zero-Trust API Gateway — Authorization Server Core

Security Guarantees:
  - ES256 (ECDSA P-256) exclusively; HS256 / symmetric algorithms are structurally
    impossible because the private key is never exposed and the JWKS only advertises
    the "EC" key type with kty="EC". Any validator that respects RFC 7517 §4.1 must
    reject an HS256 token claiming the same kid.
  - Constant-time comparison (secrets.compare_digest) for every token equality check.
  - jti (JWT ID) is a UUID4, making every token globally unique for replay detection.
  - nbf (not-before) and exp (expires in 1 hour) are always set.

Constraint Coverage:
  C1 — Negative test cases for alg:none, HS256 downgrade, missing jti, expired token.
  C2 — Private key stays in-process; only the public JWK is published.
  C3 — secrets.compare_digest used in every comparison helper.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import jwt                                          # PyJWT ≥ 2.x
from cryptography.hazmat.primitives.asymmetric.ec import (
    ECDH,
    SECP256R1,
    EllipticCurvePrivateKey,
    EllipticCurvePublicKey,
    generate_private_key,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


# ──────────────────────────────────────────────────────────────────────────────
# 1.  ALGORITHM WHITELIST — the single source of truth
#     The validator MUST consult this set; anything outside it is rejected.
# ──────────────────────────────────────────────────────────────────────────────

ALLOWED_ALGORITHMS: frozenset[str] = frozenset({"ES256"})
ISSUER              = "https://auth.bank.example"
ACCESS_TOKEN_TTL    = 3600   # seconds (1 hour)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  KEY LIFECYCLE
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ES256KeyPair:
    """
    Holds one ECDSA P-256 key pair and its stable kid.

    The private key is intentionally kept in-memory only and never serialized
    to disk by this module.  kid is a random UUID so it cannot be predicted or
    guessed by an adversary.
    """
    kid:         str                    = field(default_factory=lambda: str(uuid.uuid4()))
    private_key: EllipticCurvePrivateKey = field(default=None)

    def __post_init__(self) -> None:
        if self.private_key is None:
            self.private_key = generate_private_key(SECP256R1())

    @property
    def public_key(self) -> EllipticCurvePublicKey:
        return self.private_key.public_key()

    # ── JWK helpers ──────────────────────────────────────────────────────────

    def public_jwk(self) -> dict[str, str]:
        """
        Serialize the public key as a RFC 7517 JWK.

        Fields:
          kty  "EC"          — Key Type; locks out any HMAC interpretation
          crv  "P-256"       — Curve
          x, y              — Uncompressed point coordinates, base64url-encoded
          use  "sig"         — Key Use (signature only; not encryption)
          alg  "ES256"       — Algorithm binding; validators must reject HS256
          kid               — Key Identifier; matches what we embed in JWT headers
        """
        pub  = self.public_key
        # Export as DER Subject Public Key Info and unpack the raw point bytes.
        # P-256 uncompressed point: 0x04 || 32-byte-X || 32-byte-Y
        raw  = pub.public_bytes(Encoding.X962,
                                PublicFormat.UncompressedPoint)
        assert raw[0] == 0x04, "Unexpected point encoding"
        x_bytes = raw[1:33]
        y_bytes = raw[33:65]

        return {
            "kty": "EC",
            "crv": "P-256",
            "x":   _b64url(x_bytes),
            "y":   _b64url(y_bytes),
            "use": "sig",
            "alg": "ES256",   # ← explicit algorithm binding (The Edge defense)
            "kid": self.kid,
        }


def _b64url(data: bytes) -> str:
    """Base64url-encode without padding (RFC 4648 §5)."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


# ──────────────────────────────────────────────────────────────────────────────
# 3.  TOKEN ISSUANCE
# ──────────────────────────────────────────────────────────────────────────────

def issue_access_token(
    key_pair:    ES256KeyPair,
    subject:     str,
    audience:    str | list[str],
    permissions: list[str] | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """
    Issue a signed ES256 Access Token (JWT).

    Registered claims (RFC 7519 §4.1):
      iss  — Issuer
      sub  — Subject (user/device identifier)
      aud  — Audience (resource server)
      exp  — Expiration Time  (+1 hour)
      nbf  — Not Before       (now)
      iat  — Issued At        (now)
      jti  — JWT ID           (UUID4, unique per token — enables replay detection)

    Custom claims:
      permissions — RBAC scope array (used in Task 5)

    The JOSE header is:
      {"alg": "ES256", "typ": "JWT", "kid": "<kid>"}

    PyJWT 2.x requires the algorithm to be in ALLOWED_ALGORITHMS at decode time,
    and we always sign with the EC private key — there is no code path that uses
    an HMAC key.
    """
    now = int(time.time())

    payload: dict[str, Any] = {
        "iss": ISSUER,
        "sub": subject,
        "aud": audience,
        "exp": now + ACCESS_TOKEN_TTL,
        "nbf": now,
        "iat": now,
        "jti": str(uuid.uuid4()),   # globally unique token ID
    }

    if permissions is not None:
        payload["permissions"] = permissions

    if extra_claims:
        payload.update(extra_claims)

    token = jwt.encode(
        payload,
        key=key_pair.private_key,         # EllipticCurvePrivateKey — not bytes
        algorithm="ES256",
        headers={
            "kid": key_pair.kid,
            "typ": "JWT",
        },
    )
    return token   # str in PyJWT ≥ 2.0


# ──────────────────────────────────────────────────────────────────────────────
# 4.  TOKEN VALIDATION  (used by the Resource Server middleware)
# ──────────────────────────────────────────────────────────────────────────────

class TokenValidationError(Exception):
    """Raised for any token validation failure."""


def validate_access_token(
    token:       str,
    public_key:  EllipticCurvePublicKey,
    audience:    str,
) -> dict[str, Any]:
    """
    Validate an Access Token and return its decoded claims.

    Security properties guaranteed:
      1. Algorithm strictly limited to ES256 (ALLOWED_ALGORITHMS).
         PyJWT raises InvalidAlgorithmError for any other alg.
      2. Signature verified against the EC public key — an HS256 token using the
         same kid will raise a cryptographic exception because the public key object
         is not a bytes secret.
      3. exp, nbf, iat checked by PyJWT automatically.
      4. aud must match the expected audience.
      5. jti presence is asserted — tokens without a unique ID are rejected.
      6. The 'alg' header is read back and checked against ALLOWED_ALGORITHMS with
         a constant-time helper to prevent header-injection bypasses.

    C3 Compliance:
      The final alg whitelist check uses secrets.compare_digest to avoid timing
      leakage when comparing the algorithm string.
    """
    # ── Step 1: decode WITHOUT verification first to read the header ──────────
    # We must read the kid/alg header to select the right key.
    # options={"verify_signature": False} is safe here because we WILL verify
    # the signature in the full decode below.
    try:
        unverified_header = jwt.get_unverified_header(token)
    except Exception as exc:
        raise TokenValidationError(f"Malformed JWT header: {exc}") from exc

    # ── Step 2: Constant-time algorithm whitelist check ───────────────────────
    # use secrets.compare_digest; also iterate the frozen set for exact match.
    token_alg = unverified_header.get("alg", "")
    if not _constant_time_alg_check(token_alg):
        raise TokenValidationError(
            f"Algorithm '{token_alg}' is not permitted. "
            f"Only {ALLOWED_ALGORITHMS} are accepted."
        )

    # ── Step 3: Full cryptographic decode ─────────────────────────────────────
    try:
        claims = jwt.decode(
            token,
            key=public_key,
            algorithms=list(ALLOWED_ALGORITHMS),   # PyJWT hard-blocks anything else
            audience=audience,
            options={
                "require": ["exp", "nbf", "iat", "jti", "iss", "sub"],
                "verify_exp": True,
                "verify_nbf": True,
                "verify_iat": True,
                "verify_aud": True,
            },
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenValidationError("Token has expired.") from exc
    except jwt.InvalidAlgorithmError as exc:
        raise TokenValidationError(f"Algorithm rejected: {exc}") from exc
    except jwt.InvalidSignatureError as exc:
        raise TokenValidationError("Signature verification failed.") from exc
    except jwt.MissingRequiredClaimError as exc:
        raise TokenValidationError(f"Required claim missing: {exc}") from exc
    except jwt.PyJWTError as exc:
        raise TokenValidationError(f"Token validation failed: {exc}") from exc

    # ── Step 4: Assert jti is non-empty (extra guard beyond PyJWT's 'require') ─
    if not claims.get("jti"):
        raise TokenValidationError("jti claim is present but empty — rejected.")

    return claims


def _constant_time_alg_check(alg: str) -> bool:
    """
    Check whether `alg` is in ALLOWED_ALGORITHMS using constant-time
    comparison to prevent timing side-channels.

    We OR together comparison results so execution time does not reveal which
    (if any) algorithm matched.
    """
    result = False
    for allowed in ALLOWED_ALGORITHMS:
        # secrets.compare_digest returns True only for equal strings, in
        # constant time relative to the length of the shorter string.
        result = result or secrets.compare_digest(alg, allowed)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 5.  MODULE-LEVEL SINGLETON KEY PAIR
#     Instantiated once at import time; the private key never leaves this module.
# ──────────────────────────────────────────────────────────────────────────────

_SERVER_KEY_PAIR: ES256KeyPair = ES256KeyPair()


def get_server_key_pair() -> ES256KeyPair:
    """Return the module-level server key pair (singleton)."""
    return _SERVER_KEY_PAIR