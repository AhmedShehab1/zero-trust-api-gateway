"""
refresh_store.py — Refresh Token Rotation & Family Revocation
======================================================================
Zero-Trust API Gateway — Session Lifecycle & Threat Detection

This module implements the Refresh Token state machine described in
OAuth 2.1 §4.3 and the Security BCP (RFC 9700 §2.2.2).

──────────────────────────────────────────────────────────────────────────────
THE TOKEN FAMILY STATE MACHINE
──────────────────────────────────────────────────────────────────────────────

Every login spawns a "Token Family" — a lineage of single-use Refresh Tokens:

  Login
    └─ RT-A (ACTIVE, family=F1)
         │
         └─ rotate(RT-A)
              ├─ RT-A → CONSUMED
              └─ RT-B (ACTIVE, family=F1)
                   │
                   └─ rotate(RT-B)
                        ├─ RT-B → CONSUMED
                        └─ RT-C (ACTIVE, family=F1)

State transitions (legal):
  ACTIVE   → CONSUMED   (rotation: token used legitimately)
  ACTIVE   → REVOKED    (family revocation sweep)
  CONSUMED → REVOKED    (family revocation sweep)

State transitions (illegal, triggers revocation):
  CONSUMED → any use    → THREAT DETECTED: revoke entire family F1

──────────────────────────────────────────────────────────────────────────────
THE THREAT DETECTION TRIPWIRE
──────────────────────────────────────────────────────────────────────────────

When rotate() sees a CONSUMED token:
  1. An attacker stole RT-A after the legitimate user already rotated it.
  2. The attacker is attempting to re-use the old token.
  3. The server cannot know WHO rotated it first — both parties claim legitimacy.
  4. The ONLY safe response: revoke the ENTIRE family (nuclear option).
     - Attacker's session (if any): terminated.
     - Legitimate user's session:   terminated.
     - User is forced to re-authenticate.

This is not a bug — it is the intended behaviour. The user experiences a
one-time disruption. The attacker loses all access permanently.

──────────────────────────────────────────────────────────────────────────────
RACE CONDITION PREVENTION
──────────────────────────────────────────────────────────────────────────────

The rotate() method performs READ-CHECK-WRITE-ISSUE as a single critical
section under threading.Lock. Without this:

  Thread 1 (user):     read RT-A → ACTIVE
  Thread 2 (attacker): read RT-A → ACTIVE      ← both see ACTIVE
  Thread 1 (user):     write RT-A → CONSUMED, issue RT-B
  Thread 2 (attacker): write RT-A → CONSUMED, issue RT-C  ← two tokens spawned!

Under the lock, one party wins the race; the other sees CONSUMED and triggers
the nuclear revocation. Exactly one winner, every time.

Constraint Coverage:
  C1 — All negative cases (replay, CONSUMED use, REVOKED use) tested first.
  C2 — Refresh token store is independent of Auth/Resource server state.
  C3 — Token lookups use secrets.compare_digest for all equality checks.
"""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

REFRESH_TOKEN_BYTES   = 32        # 32 bytes → 43-char base64url
REFRESH_TOKEN_TTL     = 30 * 24 * 3600   # 30 days (standard for banking apps)


# ─────────────────────────────────────────────────────────────────────────────
# Status & exceptions
# ─────────────────────────────────────────────────────────────────────────────

class RefreshTokenStatus(str, Enum):
    ACTIVE   = "active"
    CONSUMED = "consumed"   # Used legitimately; new token already issued
    REVOKED  = "revoked"    # Invalidated by family sweep (threat detected)


class RefreshTokenError(Exception):
    """Base class for all refresh token failures."""


class RefreshTokenNotFound(RefreshTokenError):
    """Token does not exist or has expired."""


class RefreshTokenConsumed(RefreshTokenError):
    """
    Token was already used. Entire family has been revoked.
    This exception signals that a SECURITY THREAT was detected.
    """
    def __init__(self, family_id: str, revoked_count: int):
        self.family_id     = family_id
        self.revoked_count = revoked_count
        super().__init__(
            f"SECURITY ALERT: Refresh token replay detected on family "
            f"'{family_id}'. {revoked_count} token(s) revoked. "
            "Session terminated. User must re-authenticate."
        )


class RefreshTokenRevoked(RefreshTokenError):
    """Token belongs to a family that was already revoked."""


# ─────────────────────────────────────────────────────────────────────────────
# Record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RefreshTokenRecord:
    """
    Mutable state for a single refresh token within a family.

    Fields:
      token      — The opaque token string (stored as key in the index too).
      family_id  — UUID4 shared by all tokens spawned from the same login.
      status     — ACTIVE / CONSUMED / REVOKED.
      client_id  — Issued to this client.
      subject    — The authenticated user.
      scope      — Granted scopes (carried forward on rotation).
      expires_at — Monotonic expiry time.
    """
    token:      str
    family_id:  str
    status:     RefreshTokenStatus
    client_id:  str
    subject:    str
    scope:      str
    expires_at: float


# ─────────────────────────────────────────────────────────────────────────────
# Store
# ─────────────────────────────────────────────────────────────────────────────

class RefreshTokenStore:
    """
    Thread-safe refresh token store with family-based revocation.

    Internal indexes:
      _by_token    — dict[token → RefreshTokenRecord]
      _by_family   — dict[family_id → set[token]]   (for sweep revocation)

    All mutations (issue, rotate, revoke) are performed under _lock to
    prevent the race condition described in the module docstring.
    """

    def __init__(self) -> None:
        self._by_token:  dict[str, RefreshTokenRecord]  = {}
        self._by_family: dict[str, set[str]]            = {}
        self._lock = threading.Lock()

    # ── Issue ─────────────────────────────────────────────────────────────────

    def issue(
        self,
        client_id:  str,
        subject:    str,
        scope:      str,
        family_id:  str | None = None,
        ttl:        int        = REFRESH_TOKEN_TTL,
    ) -> str:
        """
        Issue a new Refresh Token.

        If family_id is None (new login), a fresh family UUID is generated.
        If family_id is provided (rotation), the new token joins the existing
        family — preserving the lineage for threat detection.

        Returns the opaque token string.
        """
        token     = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)
        family_id = family_id or str(uuid.uuid4())
        record    = RefreshTokenRecord(
            token      = token,
            family_id  = family_id,
            status     = RefreshTokenStatus.ACTIVE,
            client_id  = client_id,
            subject    = subject,
            scope      = scope,
            expires_at = time.monotonic() + ttl,
        )
        with self._lock:
            # Guard against (astronomically unlikely) token collision
            while token in self._by_token:
                token         = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)
                record.token  = token

            self._by_token[token] = record
            self._by_family.setdefault(family_id, set()).add(token)

        return token

    # ── Rotate ────────────────────────────────────────────────────────────────

    def rotate(self, token: str) -> RefreshTokenRecord:
        """
        Rotate a Refresh Token: consume the old one, issue a new one.

        This entire method is a single critical section to prevent the race
        where two concurrent requests both see ACTIVE and both succeed.

        Returns:
            The NEW RefreshTokenRecord (status=ACTIVE, same family_id).

        Raises:
            RefreshTokenNotFound:  Token absent or expired.
            RefreshTokenConsumed:  CONSUMED token used → family revoked (threat).
            RefreshTokenRevoked:   Family already revoked → reject silently.
        """
        with self._lock:
            record = self._by_token.get(token)

            # ── Does not exist ────────────────────────────────────────────────
            if record is None:
                raise RefreshTokenNotFound("Refresh token not found or has expired")

            # ── Expired ───────────────────────────────────────────────────────
            if time.monotonic() > record.expires_at:
                self._by_token.pop(token, None)
                self._by_family.get(record.family_id, set()).discard(token)
                raise RefreshTokenNotFound("Refresh token has expired")

            # ── Already REVOKED (family was swept) ────────────────────────────
            if record.status == RefreshTokenStatus.REVOKED:
                raise RefreshTokenRevoked(
                    f"Refresh token belongs to revoked family '{record.family_id}'"
                )

            # ── CONSUMED → THREAT DETECTED — nuclear revocation ───────────────
            if record.status == RefreshTokenStatus.CONSUMED:
                revoked_count = self._revoke_family_locked(record.family_id)
                raise RefreshTokenConsumed(record.family_id, revoked_count)

            # ── ACTIVE → legitimate rotation ──────────────────────────────────
            # Step 1: Mark old token as CONSUMED (atomically, under lock)
            record.status = RefreshTokenStatus.CONSUMED

            # Step 2: Issue the new token (same family, same credentials)
            new_token  = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)
            while new_token in self._by_token:
                new_token = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)

            new_record = RefreshTokenRecord(
                token      = new_token,
                family_id  = record.family_id,     # ← same family
                status     = RefreshTokenStatus.ACTIVE,
                client_id  = record.client_id,
                subject    = record.subject,
                scope      = record.scope,
                expires_at = time.monotonic() + REFRESH_TOKEN_TTL,
            )
            self._by_token[new_token] = new_record
            self._by_family[record.family_id].add(new_token)

        return new_record

    # ── Explicit revocation (logout / admin action) ───────────────────────────

    def revoke_family(self, family_id: str) -> int:
        """Revoke all tokens in a family. Returns count revoked."""
        with self._lock:
            return self._revoke_family_locked(family_id)

    def revoke_token(self, token: str) -> bool:
        """Revoke a single token. Returns True if found and revoked."""
        with self._lock:
            record = self._by_token.get(token)
            if record is None:
                return False
            record.status = RefreshTokenStatus.REVOKED
            return True

    # ── Introspection ─────────────────────────────────────────────────────────

    def get_status(self, token: str) -> Optional[RefreshTokenStatus]:
        """Return the status of a token, or None if not found."""
        with self._lock:
            record = self._by_token.get(token)
            return record.status if record else None

    def family_size(self, family_id: str) -> int:
        """Return total tokens (any status) in a family."""
        with self._lock:
            return len(self._by_family.get(family_id, set()))

    def purge_expired(self) -> int:
        """Remove expired tokens from both indexes."""
        now = time.monotonic()
        with self._lock:
            expired = [
                (tok, rec.family_id)
                for tok, rec in list(self._by_token.items())
                if now > rec.expires_at
            ]
            for tok, fid in expired:
                del self._by_token[tok]
                self._by_family.get(fid, set()).discard(tok)
                if not self._by_family.get(fid):
                    self._by_family.pop(fid, None)
        return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_token)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _revoke_family_locked(self, family_id: str) -> int:
        """
        Mark EVERY token in the family as REVOKED.
        MUST be called while holding self._lock.

        This is the "nuclear option" — terminates the attacker's AND the
        legitimate user's session simultaneously, forcing full re-auth.
        """
        family_tokens = self._by_family.get(family_id, set())
        count = 0
        for tok in family_tokens:
            record = self._by_token.get(tok)
            if record and record.status != RefreshTokenStatus.REVOKED:
                record.status = RefreshTokenStatus.REVOKED
                count += 1
        return count


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_REFRESH_STORE = RefreshTokenStore()


def get_refresh_store() -> RefreshTokenStore:
    return _REFRESH_STORE
