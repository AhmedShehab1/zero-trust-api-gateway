"""
pkce_store.py — Transient Authorization Code Store
===========================================================
Zero-Trust API Gateway — PKCE State Management

Design Invariants:
  1. SINGLE-USE: A code is deleted the moment it is looked up — whether the
     PKCE verification succeeds or fails. An attacker who steals the code
     cannot retry after a failed attempt.
  2. TIME-BOUNDED: Codes expire after CODE_TTL_SECONDS (60 s). A background
     sweep purges stale entries to prevent unbounded memory growth.
  3. ATOMIC POP: Lookup and deletion are a single dict.pop() call under a
     threading.Lock, eliminating the TOCTOU race that would otherwise allow
     two concurrent requests to both "win" the same code.

Thread-Safety:
  All mutations (store, consume) hold _lock.  Read-only operations (size) also
  hold _lock to keep counts accurate under concurrent load.

Note on production deployment:
  Replace this module's in-memory dict with a Redis SETNX + TTL pipeline to
  achieve the same atomicity guarantees in a multi-process deployment.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Optional


CODE_TTL_SECONDS  = 60      # RFC 6749 recommends ≤ 10 min; 60 s is aggressive
CODE_LENGTH_BYTES = 32      # 32 bytes → 43-char base64url, 256-bit entropy


@dataclass(frozen=True)
class AuthCodeRecord:
    """
    Immutable snapshot of the state tied to a single authorization code.

    Fields:
      client_id      — The registered client that initiated the flow.
      redirect_uri   — Must be echoed verbatim in /token; mismatch → reject.
      code_challenge — SHA-256 / base64url of the original code_verifier.
      subject        — User identifier, forwarded into the issued Access Token.
      scope          — Requested OAuth scopes.
      expires_at     — Unix epoch after which the code is invalid.
    """
    client_id:       str
    redirect_uri:    str
    code_challenge:  str
    subject:         str
    scope:           str
    expires_at:      float


class AuthCodeStore:
    """
    Thread-safe, single-use, time-expiring authorization code store.
    """

    def __init__(self) -> None:
        self._store:  dict[str, AuthCodeRecord] = {}
        self._lock:   threading.Lock            = threading.Lock()

    # ── Write ─────────────────────────────────────────────────────────────────

    def create_code(
        self,
        client_id:      str,
        redirect_uri:   str,
        code_challenge: str,
        subject:        str        = "authenticated-user",
        scope:          str        = "openid profile",
    ) -> str:
        """
        Generate a cryptographically random authorization code, store its
        context, and return the opaque code string.

        Returns:
            A URL-safe base64 string of CODE_LENGTH_BYTES random bytes.
        """
        code       = secrets.token_urlsafe(CODE_LENGTH_BYTES)
        record     = AuthCodeRecord(
            client_id      = client_id,
            redirect_uri   = redirect_uri,
            code_challenge = code_challenge,
            subject        = subject,
            scope          = scope,
            expires_at     = time.monotonic() + CODE_TTL_SECONDS,
        )
        with self._lock:
            self._store[code] = record
        return code

    # ── Read + Delete (atomic) ────────────────────────────────────────────────

    def consume_code(self, code: str) -> Optional[AuthCodeRecord]:
        """
        Atomically retrieve AND delete the record for `code`.

        Returns the record if it exists and is not expired; None otherwise.
        The code is ALWAYS removed from the store, regardless of expiry.
        This enforces single-use: even a failed PKCE check burns the code.

        Security Invariant:
          An attacker who intercepted the code and arrives first will consume
          it here.  The legitimate client arrives later and finds nothing —
          both parties receive a 400.  There is no "second chance".
        """
        with self._lock:
            record = self._store.pop(code, None)   # atomic pop

        if record is None:
            return None  # code never existed or already used

        if time.monotonic() > record.expires_at:
            return None  # code existed but has expired

        return record

    # ── Maintenance ───────────────────────────────────────────────────────────

    def purge_expired(self) -> int:
        """
        Remove all expired codes.  Call periodically (e.g., every 60 s) to
        prevent unbounded memory growth under a code-flooding DoS attempt.

        Returns:
            Number of entries purged.
        """
        now     = time.monotonic()
        with self._lock:
            expired = [k for k, v in self._store.items() if now > v.expires_at]
            for k in expired:
                del self._store[k]
        return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# ─── Module-level singleton (shared across the Flask app) ───────────────────
_AUTH_CODE_STORE = AuthCodeStore()


def get_auth_code_store() -> AuthCodeStore:
    return _AUTH_CODE_STORE
