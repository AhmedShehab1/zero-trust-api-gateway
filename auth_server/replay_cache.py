"""
replay_cache.py — DPoP Replay Prevention Cache
=======================================================
Zero-Trust API Gateway — RFC 9449 §11.1 Replay Attack Prevention

Design Invariants:
  1. ATOMIC CHECK-AND-ADD: Checking for a jti and inserting it in the same
     critical section under a threading.Lock. No TOCTOU gap exists between
     the check and the write — two concurrent identical requests cannot both
     "win" (one must lose the lock race and see the jti already present).

  2. TTL-BOUNDED MEMORY: jti entries are retained for DPOP_PROOF_TTL_SECS
     seconds (matching the DPoP proof's own validity window). Since expired
     proofs are already rejected at signature validation, we only need to
     track jti values for live proofs. This bounds memory to:
       max_entries ≈ (max_requests_per_second × DPOP_PROOF_TTL_SECS)
     Under load: 10,000 req/s × 60s = 600,000 entries × ~100 bytes ≈ 60 MB.
     Acceptable for a gateway; configurable via TTL.

  3. MONOTONIC CLOCK: Uses time.monotonic() for expiry comparisons.
     Immune to system clock adjustments (NTP slew, DST, leap seconds) that
     could shrink the window and allow replay of still-valid proofs.

  4. LAZY PURGE: Expired entries are swept during add_jti() calls with a
     configurable sweep_every frequency, keeping the hot path (is_seen)
     free of purge overhead.

Thread-Safety:
  A single threading.Lock serialises all dict mutations. In production,
  replace with Redis SETNX + EXPIREAT for multi-process deployments:
    result = redis.set(f"dpop_jti:{jti}", "1", nx=True, ex=TTL_SECS)
    # nx=True → only sets if key does NOT exist (atomic check-and-add)
"""

from __future__ import annotations

import threading
import time
from typing import NamedTuple


# ─────────────────────────────────────────────────────────────────────────────
# Internal record
# ─────────────────────────────────────────────────────────────────────────────

class _JtiRecord(NamedTuple):
    expires_at: float   # monotonic time after which this entry is purgeable


# ─────────────────────────────────────────────────────────────────────────────
# Cache
# ─────────────────────────────────────────────────────────────────────────────

class DPoPReplayCache:
    """
    Thread-safe, TTL-bounded jti replay detection cache.

    Usage (atomic check-and-add):
        accepted = cache.add_jti(jti, proof_iat, ttl_seconds)
        if not accepted:
            raise ReplayError("DPoP jti already seen — replay attack detected")
    """

    def __init__(
        self,
        default_ttl_secs: int  = 60,
        sweep_every:      int  = 200,    # sweep for expired entries every N adds
    ) -> None:
        self._store:       dict[str, _JtiRecord] = {}
        self._lock:        threading.Lock        = threading.Lock()
        self._default_ttl: int                   = default_ttl_secs
        self._sweep_every: int                   = sweep_every
        self._add_count:   int                   = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def add_jti(
        self,
        jti:         str,
        proof_iat:   int,
        ttl_seconds: int | None = None,
    ) -> bool:
        """
        Atomically check if `jti` has been seen before and add it.

        The check and insert occur under the same lock acquisition — there
        is no window between them where a second thread could race.

        Args:
            jti:         The DPoP proof's jti claim.
            proof_iat:   The DPoP proof's iat (Unix time). Used to compute
                         the natural expiry: iat + ttl_seconds.
            ttl_seconds: Override the default TTL. Defaults to default_ttl_secs.

        Returns:
            True  — jti was NOT seen before; it has been recorded. Request OK.
            False — jti WAS already present and is not yet expired. REPLAY.

        Side effect:
            Periodically (every sweep_every calls) purges expired entries to
            bound memory growth.
        """
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        # Expiry anchored to proof_iat (UTC epoch) converted to monotonic time.
        # We use monotonic() + (iat + ttl - now_utc) to bridge the two clocks
        # without depending on absolute wall-clock values.
        now_utc       = int(time.time())
        remaining_ttl = max(0, (proof_iat + ttl) - now_utc)
        expires_at    = time.monotonic() + remaining_ttl

        with self._lock:
            existing = self._store.get(jti)
            if existing is not None and time.monotonic() < existing.expires_at:
                # jti exists AND is not yet expired → REPLAY
                return False

            # Not seen (or previously expired — safe to re-use after TTL).
            self._store[jti] = _JtiRecord(expires_at=expires_at)
            self._add_count += 1

            # Lazy sweep: purge expired entries periodically
            if self._add_count % self._sweep_every == 0:
                self._purge_expired_locked()

        return True

    def is_seen(self, jti: str) -> bool:
        """
        Non-mutating check: returns True if jti is in the cache and live.

        Used for introspection and testing. The production path uses
        add_jti() which is atomic.
        """
        with self._lock:
            rec = self._store.get(jti)
            return rec is not None and time.monotonic() < rec.expires_at

    def purge_expired(self) -> int:
        """Manually trigger a purge. Returns count of removed entries."""
        with self._lock:
            return self._purge_expired_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _purge_expired_locked(self) -> int:
        """MUST be called under self._lock."""
        now     = time.monotonic()
        expired = [k for k, v in self._store.items() if now >= v.expires_at]
        for k in expired:
            del self._store[k]
        return len(expired)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton  (shared across all Resource Server middleware)
# ─────────────────────────────────────────────────────────────────────────────

_REPLAY_CACHE = DPoPReplayCache()


def get_replay_cache() -> DPoPReplayCache:
    return _REPLAY_CACHE
