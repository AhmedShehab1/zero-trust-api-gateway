"""
device_store.py — Device Authorization Grant State Machine
===================================================================
Zero-Trust API Gateway — RFC 8628 Device Flow Storage

Design Invariants:
  1. RATE-LIMIT FIRST: The slow_down check happens on a mutable DeviceRecord
     under a per-code lock. No database I/O occurs on a rate-limited request.
  2. ATOMIC STATE TRANSITIONS: All mutations (status change, interval bump,
     last_polled_at update) occur inside a single critical section.
  3. SEPARATION: device_code (high-entropy, machine-facing) vs user_code
     (short, human-readable) are different keys in different indexes.
  4. SINGLE-USE APPROVAL: Consuming an "approved" record deletes it atomically
     so a replayed poll cannot receive a second token.

Thread-Safety:
  A global _lock serialises all store mutations.  In production, replace with
  Redis WATCH/MULTI/EXEC or a database row-level lock.

Polling Interval Enforcement (RFC 8628 §3.5):
  - baseline POLL_INTERVAL_SECS = 5
  - On slow_down, interval += SLOW_DOWN_INCREMENT (5 s) — no cap; abusers
    accumulate ever-longer backoff, neutralising sustained DoS.
  - last_polled_at is updated on EVERY poll attempt, whether valid or not,
    preventing a client from "resetting" the window by backing off once.
"""

from __future__ import annotations

import secrets
import string
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEVICE_CODE_BYTES    = 32       # 32 random bytes → 43-char base64url
USER_CODE_LENGTH     = 8        # e.g. "BANK-XY72"
USER_CODE_ALPHABET   = string.ascii_uppercase + string.digits   # 36 chars, ~41 bits
DEVICE_TTL_SECS      = 600      # 10 minutes before the flow expires
POLL_INTERVAL_SECS   = 5        # baseline minimum seconds between polls
SLOW_DOWN_INCREMENT  = 5        # seconds added to interval on each violation


class DeviceStatus(str, Enum):
    PENDING  = "pending"
    APPROVED = "approved"
    DENIED   = "denied"


# ─────────────────────────────────────────────────────────────────────────────
# Record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DeviceRecord:
    """
    Mutable state for a single device authorization session.

    Fields:
      client_id         — The device's registered client identifier.
      user_code         — Short human-readable code shown on the device display.
      expires_at        — Absolute monotonic time after which the flow is void.
      status            — Tracks the user's authorization decision.
      last_polled_at    — Monotonic timestamp of the most recent poll attempt.
                          Initialized to 0.0 so the first poll is always free.
      current_interval  — Minimum seconds required between polls; increases on
                          every slow_down violation.
      subject           — Populated when the user approves (their user ID).
      scope             — Requested scopes.
    """
    client_id:        str
    user_code:        str
    expires_at:       float
    status:           DeviceStatus = DeviceStatus.PENDING
    last_polled_at:   float        = 0.0     # 0 → first poll always allowed
    current_interval: int          = POLL_INTERVAL_SECS
    subject:          str          = ""
    scope:            str          = "openid profile"


# ─────────────────────────────────────────────────────────────────────────────
# Store
# ─────────────────────────────────────────────────────────────────────────────

class DeviceStore:
    """
    Thread-safe device authorization store.

    Internally maintains two indexes:
      _by_device_code  — keyed by the high-entropy device_code (machine use)
      _by_user_code    — keyed by the short user_code (human use / /device/verify)
    """

    def __init__(self) -> None:
        self._by_device_code: dict[str, DeviceRecord] = {}
        self._by_user_code:   dict[str, DeviceRecord] = {}
        self._lock = threading.Lock()

    # ── Write ─────────────────────────────────────────────────────────────────

    def create_device_session(
        self,
        client_id: str,
        scope:     str = "openid profile",
    ) -> tuple[str, str]:
        """
        Create a new device authorization session.

        Returns:
            (device_code, user_code) — both stored in the corresponding index.
        """
        device_code = secrets.token_urlsafe(DEVICE_CODE_BYTES)
        user_code   = _generate_user_code()
        record      = DeviceRecord(
            client_id  = client_id,
            user_code  = user_code,
            expires_at = time.monotonic() + DEVICE_TTL_SECS,
            scope      = scope,
        )
        with self._lock:
            # Extremely unlikely collision; guard anyway.
            while device_code in self._by_device_code:
                device_code = secrets.token_urlsafe(DEVICE_CODE_BYTES)
            while user_code in self._by_user_code:
                user_code = _generate_user_code()
                record = DeviceRecord(
                    client_id  = record.client_id,
                    user_code  = user_code,
                    expires_at = record.expires_at,
                    scope      = record.scope,
                )

            self._by_device_code[device_code] = record
            self._by_user_code[user_code]     = record
        return device_code, user_code

    # ── Rate-limit + status check (the hot path on every poll) ───────────────

    class PollResult(str, Enum):
        SLOW_DOWN            = "slow_down"
        AUTHORIZATION_PENDING = "authorization_pending"
        ACCESS_DENIED        = "access_denied"
        APPROVED             = "approved"
        NOT_FOUND            = "not_found"
        EXPIRED              = "expired"

    def poll(self, device_code: str, client_id: str) -> tuple["DeviceStore.PollResult", Optional[DeviceRecord]]:
        """
        Atomically enforce the rate limit and return the current status.

        This is the ONLY entry point for the /token polling path.  All
        state transitions (slow_down bump, last_polled_at update) happen
        inside the lock so concurrent polls cannot race.

        Returns:
            (PollResult, record_if_approved_else_None)
            When PollResult == APPROVED the record has already been removed
            from both indexes — the caller owns it and must issue a token.
        """
        now = time.monotonic()

        with self._lock:
            record = self._by_device_code.get(device_code)

            if record is None:
                return self.PollResult.NOT_FOUND, None

            if now > record.expires_at:
                # Lazy expiry — remove from both indexes
                self._remove_locked(device_code, record.user_code)
                return self.PollResult.EXPIRED, None

            # ── Rate-limit check (The Edge defence) ───────────────────────────
            elapsed = now - record.last_polled_at
            record.last_polled_at = now      # always update — no free resets

            if elapsed < record.current_interval:
                # Punish abuser: increase the required interval.
                record.current_interval += SLOW_DOWN_INCREMENT
                return self.PollResult.SLOW_DOWN, None

            # ── Status dispatch ───────────────────────────────────────────────
            if record.status == DeviceStatus.DENIED:
                self._remove_locked(device_code, record.user_code)
                return self.PollResult.ACCESS_DENIED, None

            if record.status == DeviceStatus.APPROVED:
                # Single-use: remove before returning so a replay gets NOT_FOUND
                self._remove_locked(device_code, record.user_code)
                return self.PollResult.APPROVED, record

            # Still pending
            return self.PollResult.AUTHORIZATION_PENDING, None

    def _remove_locked(self, device_code: str, user_code: str) -> None:
        """Remove entries from both indexes. MUST be called under self._lock."""
        self._by_device_code.pop(device_code, None)
        self._by_user_code.pop(user_code, None)

    # ── User verification (/device/verify) ────────────────────────────────────

    def set_status(
        self,
        user_code: str,
        status:    DeviceStatus,
        subject:   str = "verified-user",
    ) -> bool:
        """
        Update the status of a session by user_code (the human-readable code).

        Called by /device/verify after the user authenticates on their phone.
        Returns True if the record was found and updated; False otherwise.
        """
        with self._lock:
            record = self._by_user_code.get(user_code)
            if record is None or time.monotonic() > record.expires_at:
                return False
            record.status  = status
            record.subject = subject
            return True

    # ── Introspection ─────────────────────────────────────────────────────────

    def get_current_interval(self, device_code: str) -> Optional[int]:
        """Return the current required interval for a device_code, or None."""
        with self._lock:
            r = self._by_device_code.get(device_code)
            return r.current_interval if r else None

    def purge_expired(self) -> int:
        """Remove all expired sessions. Call periodically to bound memory."""
        now = time.monotonic()
        with self._lock:
            expired_dc = [
                (dc, r.user_code)
                for dc, r in list(self._by_device_code.items())
                if now > r.expires_at
            ]
            for dc, uc in expired_dc:
                self._by_device_code.pop(dc, None)
                self._by_user_code.pop(uc, None)
        return len(expired_dc)

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_device_code)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _generate_user_code() -> str:
    """
    Generate a short, human-readable user code.

    Format: XXXX-XXXX  (8 alphanum chars, uppercase, split for readability)
    Alphabet: A-Z + 0-9 (36 chars) → ~41 bits of entropy for 8 chars.
    Ambiguous characters (0/O, 1/I/L) are included; a production system
    would exclude them to reduce transcription errors.
    """
    raw = "".join(secrets.choice(USER_CODE_ALPHABET) for _ in range(USER_CODE_LENGTH))
    return f"{raw[:4]}-{raw[4:]}"   # e.g. "BANK-XY72"


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_DEVICE_STORE = DeviceStore()


def get_device_store() -> DeviceStore:
    return _DEVICE_STORE
