"""Deterministic in-memory worker lease table with fencing tokens.

Pure standard library.  :class:`LeaseTable` grants exclusive, time-bounded
leases on named resources to workers.  Time is always injected by the caller
as an integer ``now`` (for example seconds on a monotonic clock), so behaviour
is fully deterministic.

Each grant receives a fencing token that is strictly increasing across the
whole table.  Renewals and releases must present the token of the current
holder; any other token is *stale* and is rejected with
:class:`StaleTokenError`, so a worker whose lease expired cannot clobber the
state of its successor.

- :meth:`LeaseTable.grant` acquires a free (or expired) resource.
- :meth:`LeaseTable.renew` extends a live lease from ``now``.
- :meth:`LeaseTable.release` frees a lease early.
- :meth:`LeaseTable.sweep` removes leases whose expiry is ``<= now`` and
  returns them ordered by ``(expires_at, resource, token)``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

__all__ = [
    "Lease",
    "LeaseError",
    "LeaseHeldError",
    "LeaseTable",
    "StaleTokenError",
    "MAX_TTL",
]

#: Largest accepted lease duration, in the caller's time units.
MAX_TTL = 10**9


class LeaseError(Exception):
    """Base class for lease table errors."""


class LeaseHeldError(LeaseError):
    """Raised when a resource is already held by a live lease."""


class StaleTokenError(LeaseError):
    """Raised when a renew or release presents a non-current fencing token."""


@dataclass(frozen=True)
class Lease:
    """An active lease on ``resource`` held by ``worker``."""

    resource: str
    worker: str
    token: int
    granted_at: int
    expires_at: int


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    return value


def _require_now(value: object) -> int:
    now = _require_int(value, "now")
    if now < 0:
        raise ValueError(f"now must be >= 0, got {now}")
    return now


def _require_ttl(value: object) -> int:
    ttl = _require_int(value, "ttl")
    if ttl <= 0:
        raise ValueError(f"ttl must be > 0, got {ttl}")
    if ttl > MAX_TTL:
        raise ValueError(f"ttl must be <= {MAX_TTL}, got {ttl}")
    return ttl


class LeaseTable:
    """Deterministic table of leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._next_token = 1

    def __len__(self) -> int:
        return len(self._leases)

    def __contains__(self, resource: object) -> bool:
        return isinstance(resource, str) and resource.strip() in self._leases

    def __iter__(self) -> Iterator[Lease]:
        """Iterate leases ordered by ``(resource, token)``."""
        return iter(sorted(self._leases.values(), key=lambda l: (l.resource, l.token)))

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the live lease on ``resource`` at ``now``, or ``None``."""
        name = _require_text(resource, "resource")
        now = _require_now(now)
        lease = self._leases.get(name)
        if lease is None or lease.expires_at <= now:
            return None
        return lease

    def grant(self, resource: str, worker: str, *, now: int, ttl: int) -> Lease:
        """Grant a lease on ``resource`` to ``worker`` for ``ttl`` units.

        A resource whose lease has expired by ``now`` is free and is re-granted
        with a new, larger token.  Raises :class:`LeaseHeldError` when a live
        lease exists.
        """
        name = _require_text(resource, "resource")
        holder = _require_text(worker, "worker")
        now = _require_now(now)
        duration = _require_ttl(ttl)
        current = self._leases.get(name)
        if current is not None and current.expires_at > now:
            raise LeaseHeldError(
                f"{name} is held by {current.worker} until {current.expires_at}"
            )
        lease = Lease(
            resource=name,
            worker=holder,
            token=self._next_token,
            granted_at=now,
            expires_at=now + duration,
        )
        self._next_token += 1
        self._leases[name] = lease
        return lease

    def renew(self, resource: str, token: int, *, now: int, ttl: int) -> Lease:
        """Extend the live lease on ``resource`` to ``now + ttl``.

        Raises :class:`StaleTokenError` when ``token`` is not the current
        token, or when the lease has already expired at ``now``.
        """
        lease = self._check_token(resource, token, now)
        duration = _require_ttl(ttl)
        renewed = Lease(
            resource=lease.resource,
            worker=lease.worker,
            token=lease.token,
            granted_at=lease.granted_at,
            expires_at=now + duration,
        )
        self._leases[lease.resource] = renewed
        return renewed

    def release(self, resource: str, token: int, *, now: int) -> Lease:
        """Release the live lease on ``resource`` and return it.

        Raises :class:`StaleTokenError` for a stale token or an expired lease.
        """
        lease = self._check_token(resource, token, now)
        del self._leases[lease.resource]
        return lease

    def sweep(self, *, now: int) -> list[Lease]:
        """Remove leases with ``expires_at <= now`` and return them.

        Output is ordered by ``(expires_at, resource, token)``.
        """
        now = _require_now(now)
        expired = [l for l in self._leases.values() if l.expires_at <= now]
        for lease in expired:
            del self._leases[lease.resource]
        return sorted(expired, key=lambda l: (l.expires_at, l.resource, l.token))

    def _check_token(self, resource: str, token: int, now: int) -> Lease:
        name = _require_text(resource, "resource")
        tok = _require_int(token, "token")
        now = _require_now(now)
        lease = self._leases.get(name)
        if lease is None or lease.token != tok:
            raise StaleTokenError(f"token {tok} is not current for {name}")
        if lease.expires_at <= now:
            raise StaleTokenError(f"lease on {name} expired at {lease.expires_at}")
        return lease
