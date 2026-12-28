"""Deterministic in-memory worker lease table (variant d28c-198).

A :class:`LeaseTable` hands out at most one live lease per worker.  Every
grant carries a fencing token drawn from a strictly increasing counter, so a
holder whose lease was superseded (or expired and swept) can be detected by
comparing its token with the current one.

Time is supplied by the caller as an integer tick (``now``); the module never
reads a clock, which keeps every result reproducible.  A lease granted at
tick ``t`` with ``ttl`` ticks expires at ``t + ttl``; it is live while
``now < expires_at`` and expired when ``now >= expires_at``.

Standard library only.  Invalid arguments raise :class:`TypeError` when the
type is wrong and :class:`ValueError` when the value is out of range.
Lease violations raise :class:`LeaseError` subclasses.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "LeaseError",
    "LeaseConflictError",
    "StaleLeaseError",
    "LeaseRecord",
    "LeaseTable",
]


class LeaseError(Exception):
    """Base class for lease-table rule violations."""


class LeaseConflictError(LeaseError):
    """Raised when a worker already holds a live lease."""


class StaleLeaseError(LeaseError):
    """Raised when a token is not the current live token for its worker."""


def _check_worker_id(value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"worker_id must be str, got {type(value).__name__}")
    if not value:
        raise ValueError("worker_id must be a non-empty string")
    return value


def _check_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class LeaseRecord:
    """An immutable lease grant.

    ``expires_at`` is the first tick at which the lease is no longer live.
    """

    worker_id: str
    token: int
    granted_at: int
    expires_at: int

    def __post_init__(self) -> None:
        _check_worker_id(self.worker_id)
        _check_int("token", self.token, 1)
        _check_int("granted_at", self.granted_at, 0)
        _check_int("expires_at", self.expires_at, self.granted_at + 1)

    def is_live(self, now: int) -> bool:
        """Return True when the lease is still valid at tick ``now``."""
        _check_int("now", now, 0)
        return now < self.expires_at


class LeaseTable:
    """In-memory lease table with monotonic fencing tokens.

    Tokens are issued from a counter that never decreases, so a token from an
    older grant is always different from the current one.
    """

    def __init__(self) -> None:
        self._leases: dict[str, LeaseRecord] = {}
        self._last_token = 0

    def grant(self, worker_id: str, now: int, ttl: int) -> LeaseRecord:
        """Grant a new lease to ``worker_id`` for ``ttl`` ticks from ``now``.

        Raises :class:`LeaseConflictError` if the worker holds a live lease.
        An expired lease that has not been swept is replaced.
        """
        worker_id = _check_worker_id(worker_id)
        now = _check_int("now", now, 0)
        ttl = _check_int("ttl", ttl, 1)
        current = self._leases.get(worker_id)
        if current is not None and current.is_live(now):
            raise LeaseConflictError(
                f"worker {worker_id!r} holds live lease token {current.token}"
            )
        self._last_token += 1
        record = LeaseRecord(
            worker_id=worker_id,
            token=self._last_token,
            granted_at=now,
            expires_at=now + ttl,
        )
        self._leases[worker_id] = record
        return record

    def renew(self, worker_id: str, token: int, now: int, ttl: int) -> LeaseRecord:
        """Extend the live lease identified by ``token`` to ``now + ttl``.

        Raises :class:`StaleLeaseError` if the token is not the current one
        for the worker or if the lease has already expired.
        """
        worker_id = _check_worker_id(worker_id)
        token = _check_int("token", token, 1)
        now = _check_int("now", now, 0)
        ttl = _check_int("ttl", ttl, 1)
        self.require_current(worker_id, token, now)
        old = self._leases[worker_id]
        record = LeaseRecord(
            worker_id=worker_id,
            token=old.token,
            granted_at=old.granted_at,
            expires_at=now + ttl,
        )
        self._leases[worker_id] = record
        return record

    def is_current(self, worker_id: str, token: int, now: int) -> bool:
        """Return True when ``token`` is the live token for ``worker_id`` at ``now``."""
        worker_id = _check_worker_id(worker_id)
        token = _check_int("token", token, 1)
        now = _check_int("now", now, 0)
        record = self._leases.get(worker_id)
        return record is not None and record.token == token and record.is_live(now)

    def require_current(self, worker_id: str, token: int, now: int) -> None:
        """Raise :class:`StaleLeaseError` unless :meth:`is_current` holds."""
        if not self.is_current(worker_id, token, now):
            raise StaleLeaseError(
                f"token {token} is stale or expired for worker {worker_id!r} at tick {now}"
            )

    def sweep(self, now: int) -> tuple[LeaseRecord, ...]:
        """Remove every lease that has expired by tick ``now``.

        Returns the removed records sorted by ``(expires_at, worker_id)``.
        """
        now = _check_int("now", now, 0)
        expired = [r for r in self._leases.values() if not r.is_live(now)]
        for record in expired:
            del self._leases[record.worker_id]
        return tuple(sorted(expired, key=lambda r: (r.expires_at, r.worker_id)))

    def active(self, now: int) -> tuple[LeaseRecord, ...]:
        """Return live leases at tick ``now`` sorted by ``worker_id``."""
        now = _check_int("now", now, 0)
        live = [r for r in self._leases.values() if r.is_live(now)]
        return tuple(sorted(live, key=lambda r: r.worker_id))

    def __len__(self) -> int:
        return len(self._leases)
