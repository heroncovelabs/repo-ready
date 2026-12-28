"""Deterministic in-memory worker lease table (variant d28c-098).

A ``LeaseTable`` hands out exclusive, time-limited leases on named resources
to workers:

- ``grant`` gives a resource to a holder if nobody holds an active lease on it;
- ``renew`` extends a lease, but only for the holder presenting its current
  fencing token before the lease expires;
- ``release`` gives a lease back early;
- ``sweep`` removes every lease that has expired at a given time;
- ``check_fence`` rejects tokens that have been superseded by a newer grant.

Time is supplied by the caller as non-negative integers (e.g. epoch seconds),
so behaviour never depends on the wall clock.  A lease is active while
``now < expires_at``.  Fencing tokens increase strictly per resource and are
never reused, even after a lease is released or swept.  Every collection the
table returns is sorted by resource name.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Lease",
    "LeaseConflictError",
    "LeaseError",
    "LeaseTable",
    "StaleTokenError",
]

RECORD_FIELDS: frozenset[str] = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid input or a lease operation that cannot be applied."""


class LeaseConflictError(LeaseError):
    """Raised when a resource is already held by an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a fencing token is no longer the current one."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        return _check_int("now", now) < self.expires_at


def _check_name(field: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise LeaseError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def _check_int(field: str, value: object, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LeaseError(f"{field} must be an integer >= {minimum}")
    return value


class LeaseTable:
    """Exclusive leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token: dict[str, int] = {}

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Build a table from lease records such as those produced by ``to_records``.

        Each record must have exactly the ``Lease`` fields; resources must be
        unique and ``expires_at`` must be later than ``granted_at``.
        """
        table = cls()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping) or set(record) != RECORD_FIELDS:
                raise LeaseError(f"record {index} must be a mapping with fields {sorted(RECORD_FIELDS)}")
            lease = Lease(
                resource=_check_name("resource", record["resource"]),
                holder=_check_name("holder", record["holder"]),
                token=_check_int("token", record["token"], minimum=1),
                granted_at=_check_int("granted_at", record["granted_at"]),
                expires_at=_check_int("expires_at", record["expires_at"]),
            )
            if lease.expires_at <= lease.granted_at:
                raise LeaseError(f"record {index} must expire after it is granted")
            if lease.resource in table._leases:
                raise LeaseError(f"record {index} duplicates resource {lease.resource!r}")
            table._leases[lease.resource] = lease
            table._last_token[lease.resource] = lease.token
        return table

    def to_records(self) -> list[dict[str, Any]]:
        """Return every stored lease as a plain dict, sorted by resource."""
        return [
            {
                "resource": lease.resource,
                "holder": lease.holder,
                "token": lease.token,
                "granted_at": lease.granted_at,
                "expires_at": lease.expires_at,
            }
            for lease in self.leases()
        ]

    def leases(self) -> tuple[Lease, ...]:
        """Return every stored lease, including expired ones not yet swept."""
        return tuple(self._leases[resource] for resource in sorted(self._leases))

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return the leases still active at ``now``."""
        _check_int("now", now)
        return tuple(lease for lease in self.leases() if lease.is_active(now))

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the active lease on ``resource`` at ``now``, if any."""
        _check_int("now", now)
        lease = self._leases.get(_check_name("resource", resource))
        if lease is None or not lease.is_active(now):
            return None
        return lease

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` time units from ``now``."""
        _check_name("holder", holder)
        _check_int("ttl", ttl, minimum=1)
        current = self.get(resource, now)
        if current is not None:
            raise LeaseConflictError(f"resource {resource!r} is held by {current.holder!r}")
        token = self._last_token.get(resource, 0) + 1
        lease = Lease(resource, holder, token, now, now + ttl)
        self._leases[resource] = lease
        self._last_token[resource] = token
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the holder's active lease to expire ``ttl`` units after ``now``."""
        _check_int("ttl", ttl, minimum=1)
        lease = self._owned(resource, holder, token)
        if not lease.is_active(now):
            raise LeaseError(f"lease on {resource!r} expired at {lease.expires_at}")
        renewed = Lease(resource, holder, token, lease.granted_at, now + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int) -> Lease:
        """Remove the holder's lease on ``resource`` and return it."""
        lease = self._owned(resource, holder, token)
        del self._leases[resource]
        return lease

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove and return every lease that has expired at ``now``."""
        _check_int("now", now)
        expired = tuple(lease for lease in self.leases() if not lease.is_active(now))
        for lease in expired:
            del self._leases[lease.resource]
        return expired

    def check_fence(self, resource: str, token: int) -> None:
        """Raise ``StaleTokenError`` unless ``token`` is the newest issued for ``resource``."""
        _check_name("resource", resource)
        _check_int("token", token, minimum=1)
        last = self._last_token.get(resource, 0)
        if token > last:
            raise LeaseError(f"token {token} was never issued for {resource!r}")
        if token < last:
            raise StaleTokenError(f"token {token} for {resource!r} is superseded by {last}")

    def _owned(self, resource: str, holder: str, token: int) -> Lease:
        _check_name("holder", holder)
        self.check_fence(resource, token)
        lease = self._leases.get(resource)
        if lease is None:
            raise LeaseError(f"resource {resource!r} has no lease")
        if lease.holder != holder:
            raise LeaseError(f"resource {resource!r} is not held by {holder!r}")
        return lease
