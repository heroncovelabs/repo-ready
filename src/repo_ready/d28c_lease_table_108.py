"""Deterministic in-memory worker lease table (variant d28c-108).

The table grants time-limited leases to workers. Every grant receives a
strictly increasing fencing token taken from a table-wide counter, so a
holder whose lease expired (or was superseded) can be detected by presenting
a stale token. Time is supplied explicitly by the caller as an integer tick,
which keeps every operation deterministic and free of wall-clock access.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

__all__ = [
    "MAX_TICK",
    "Lease",
    "LeaseError",
    "LeaseTable",
    "grant_lease",
]

#: Largest accepted tick / expiry value. Keeps all arithmetic in 64-bit range.
MAX_TICK = 2**63 - 1


class LeaseError(ValueError):
    """Raised when a lease operation is refused (conflict, stale token, expiry)."""


def _check_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int:  # rejects bool, float, numpy-like subclasses
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if value > MAX_TICK:
        raise ValueError(f"{name} must be <= {MAX_TICK}, got {value}")
    return value


def _check_worker_id(worker_id: object) -> str:
    if type(worker_id) is not str:
        raise TypeError(f"worker_id must be a str, got {type(worker_id).__name__}")
    if not worker_id or worker_id != worker_id.strip():
        raise ValueError("worker_id must be non-empty and without surrounding whitespace")
    return worker_id


@dataclass(frozen=True)
class Lease:
    """An immutable lease record.

    The lease is active at tick ``t`` when ``granted_at <= t < expires_at``.
    """

    worker_id: str
    token: int
    granted_at: int
    expires_at: int

    def __post_init__(self) -> None:
        _check_worker_id(self.worker_id)
        _check_int("token", self.token, minimum=1)
        _check_int("granted_at", self.granted_at)
        _check_int("expires_at", self.expires_at)
        if self.expires_at <= self.granted_at:
            raise ValueError("expires_at must be greater than granted_at")

    def is_active(self, now: int) -> bool:
        _check_int("now", now)
        return self.granted_at <= now < self.expires_at


class LeaseTable:
    """Manage leases for many workers with fencing tokens.

    Rules:
    * A worker holds at most one active lease at a time.
    * Tokens are issued from a strictly increasing table-wide counter; they
      are never reused, even after expiry or release.
    * ``renew`` and ``release`` require the current token; any other token is
      stale and is refused.
    * ``sweep`` removes expired leases and returns them ordered by
      ``(expires_at, worker_id)``.
    """

    def __init__(self) -> None:
        self._leases: Dict[str, Lease] = {}
        self._last_token: int = 0

    def __len__(self) -> int:
        return len(self._leases)

    def __contains__(self, worker_id: object) -> bool:
        return isinstance(worker_id, str) and worker_id in self._leases

    def grant(self, worker_id: str, now: int, ttl: int) -> Lease:
        """Grant a new lease for ``worker_id`` lasting ``ttl`` ticks from ``now``.

        Raises LeaseError if the worker already holds an active lease at ``now``.
        An expired lease that was not yet swept is replaced silently.
        """
        _check_worker_id(worker_id)
        _check_int("now", now)
        _check_int("ttl", ttl, minimum=1)
        expires_at = now + ttl
        if expires_at > MAX_TICK:
            raise ValueError(f"expires_at must be <= {MAX_TICK}, got {expires_at}")
        current = self._leases.get(worker_id)
        if current is not None and current.is_active(now):
            raise LeaseError(f"worker {worker_id!r} already holds an active lease")
        if self._last_token >= MAX_TICK:
            raise LeaseError("fencing token space exhausted")
        self._last_token += 1
        lease = Lease(worker_id, self._last_token, now, expires_at)
        self._leases[worker_id] = lease
        return lease

    def get(self, worker_id: str, now: int) -> Optional[Lease]:
        """Return the active lease for ``worker_id`` at ``now``, or None."""
        _check_worker_id(worker_id)
        _check_int("now", now)
        lease = self._leases.get(worker_id)
        if lease is None or not lease.is_active(now):
            return None
        return lease

    def is_current(self, worker_id: str, token: int, now: int) -> bool:
        """Return True only if ``token`` is the active fencing token for the worker."""
        _check_worker_id(worker_id)
        _check_int("token", token, minimum=1)
        _check_int("now", now)
        lease = self.get(worker_id, now)
        return lease is not None and lease.token == token

    def renew(self, worker_id: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease to expire ``ttl`` ticks after ``now``.

        Raises LeaseError if the token is stale, or the lease is not active.
        The renewed lease keeps its original token.
        """
        _check_worker_id(worker_id)
        _check_int("token", token, minimum=1)
        _check_int("now", now)
        _check_int("ttl", ttl, minimum=1)
        lease = self._require_current(worker_id, token, now)
        expires_at = now + ttl
        if expires_at > MAX_TICK:
            raise ValueError(f"expires_at must be <= {MAX_TICK}, got {expires_at}")
        renewed = Lease(lease.worker_id, lease.token, lease.granted_at, expires_at)
        self._leases[worker_id] = renewed
        return renewed

    def release(self, worker_id: str, token: int, now: int) -> Lease:
        """Release the active lease. Raises LeaseError for a stale token."""
        _check_worker_id(worker_id)
        _check_int("token", token, minimum=1)
        _check_int("now", now)
        lease = self._require_current(worker_id, token, now)
        del self._leases[worker_id]
        return lease

    def sweep(self, now: int) -> List[Lease]:
        """Remove leases that have expired at ``now``; return them sorted."""
        _check_int("now", now)
        expired = [lease for lease in self._leases.values() if not lease.is_active(now)]
        for lease in expired:
            del self._leases[lease.worker_id]
        return sorted(expired, key=lambda item: (item.expires_at, item.worker_id))

    def active(self, now: int) -> Tuple[Lease, ...]:
        """Return all leases active at ``now``, sorted by worker_id."""
        _check_int("now", now)
        return tuple(
            sorted(
                (lease for lease in self._leases.values() if lease.is_active(now)),
                key=lambda item: item.worker_id,
            )
        )

    def _require_current(self, worker_id: str, token: int, now: int) -> Lease:
        lease = self.get(worker_id, now)
        if lease is None:
            raise LeaseError(f"no active lease for worker {worker_id!r}")
        if lease.token != token:
            raise LeaseError(
                f"stale token {token} for worker {worker_id!r} (current {lease.token})"
            )
        return lease


def grant_lease(table: LeaseTable, worker_ids: Iterable[str], now: int, ttl: int) -> Tuple[Lease, ...]:
    """Grant leases to several workers in iteration order; return them sorted by worker_id.

    Validation of every worker_id happens before any grant, so a malformed
    entry leaves the table unchanged. Duplicate ids raise LeaseError.
    """
    if not isinstance(table, LeaseTable):
        raise TypeError(f"table must be a LeaseTable, got {type(table).__name__}")
    if isinstance(worker_ids, (str, bytes)) or not isinstance(worker_ids, Iterable):
        raise TypeError("worker_ids must be an iterable of str")
    ids = list(worker_ids)
    for worker_id in ids:
        _check_worker_id(worker_id)
    if len(set(ids)) != len(ids):
        raise LeaseError("duplicate worker_id in grant request")
    _check_int("now", now)
    _check_int("ttl", ttl, minimum=1)
    if now + ttl > MAX_TICK:
        raise ValueError(f"expires_at must be <= {MAX_TICK}, got {now + ttl}")
    for worker_id in ids:
        if table.get(worker_id, now) is not None:
            raise LeaseError(f"worker {worker_id!r} already holds an active lease")
    granted = [table.grant(worker_id, now, ttl) for worker_id in ids]
    return tuple(sorted(granted, key=lambda item: item.worker_id))
