"""Deterministic in-memory worker lease table (variant d28c-148).

A ``LeaseTable`` hands out exclusive, time-bounded leases on named resources:

- ``grant`` gives a free (or expired) resource to a holder and issues a new
  fencing token that is strictly greater than every token previously issued
  for that resource;
- ``renew`` extends an active lease, keeping its token;
- ``release`` gives an active lease back early;
- ``sweep`` removes every lease whose expiry has been reached;
- ``check_token`` fences out stale holders: only the token of the current,
  unexpired lease is accepted.

Time is an explicit integer ``now`` supplied by the caller (no clock is read),
so every operation is reproducible.  A lease is active while
``now < expires_at``.  Listings are sorted, never in insertion order.  All
invalid input raises ``LeaseError``.  Only the Python standard library is used.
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
    "load_leases",
]

RECORD_FIELDS: frozenset[str] = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid input or a lease operation that cannot be applied."""


class LeaseConflictError(LeaseError):
    """Raised when a resource is already held by an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder or token no longer matches the active lease."""


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise LeaseError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LeaseError(f"{field} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, order=True)
class Lease:
    """One granted lease; ordering is by resource, then token."""

    resource: str
    token: int
    holder: str
    granted_at: int
    expires_at: int

    def __post_init__(self) -> None:
        _check_name(self.resource, "resource")
        _check_name(self.holder, "holder")
        _check_int(self.token, "token", 1)
        _check_int(self.granted_at, "granted_at", 0)
        _check_int(self.expires_at, "expires_at", 0)
        if self.expires_at <= self.granted_at:
            raise LeaseError("expires_at must be greater than granted_at")

    def is_active(self, now: int) -> bool:
        """Return whether the lease is still valid at time ``now``."""
        return _check_int(now, "now", 0) < self.expires_at

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record accepted by ``load_leases``."""
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }


class LeaseTable:
    """Exclusive leases keyed by resource, with per-resource fencing tokens."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token: dict[str, int] = {}

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` time units from ``now``.

        An expired lease on the resource is replaced; an active one, even if
        held by the same holder, raises ``LeaseConflictError`` (use ``renew``).
        """
        _check_name(resource, "resource")
        _check_name(holder, "holder")
        _check_int(now, "now", 0)
        _check_int(ttl, "ttl", 1)
        current = self._leases.get(resource)
        if current is not None and current.is_active(now):
            raise LeaseConflictError(f"resource {resource!r} is held by {current.holder!r} until {current.expires_at}")
        token = self._last_token.get(resource, 0) + 1
        lease = Lease(resource=resource, token=token, holder=holder, granted_at=now, expires_at=now + ttl)
        self._leases[resource] = lease
        self._last_token[resource] = token
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease to ``now + ttl`` (never shortening it), keeping its token."""
        _check_int(ttl, "ttl", 1)
        current = self._require_active(resource, holder, token, now)
        renewed = Lease(
            resource=resource,
            token=current.token,
            holder=current.holder,
            granted_at=current.granted_at,
            expires_at=max(current.expires_at, now + ttl),
        )
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, now: int) -> Lease:
        """Remove the active lease and return it."""
        current = self._require_active(resource, holder, token, now)
        del self._leases[resource]
        return current

    def sweep(self, now: int) -> list[Lease]:
        """Remove and return expired leases, ordered by expiry then resource."""
        _check_int(now, "now", 0)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(now)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return expired

    def check_token(self, resource: str, token: int, now: int) -> bool:
        """Return whether ``token`` is the token of the active lease on ``resource``."""
        _check_name(resource, "resource")
        _check_int(token, "token", 1)
        _check_int(now, "now", 0)
        current = self._leases.get(resource)
        return current is not None and current.is_active(now) and current.token == token

    def get(self, resource: str) -> Lease | None:
        """Return the stored lease on ``resource`` (possibly expired), if any."""
        return self._leases.get(_check_name(resource, "resource"))

    def active(self, now: int) -> list[Lease]:
        """Return leases active at ``now``, sorted by resource."""
        _check_int(now, "now", 0)
        return sorted(lease for lease in self._leases.values() if lease.is_active(now))

    def snapshot(self) -> list[dict[str, Any]]:
        """Return every stored lease as a record, sorted by resource."""
        return [lease.to_dict() for lease in sorted(self._leases.values())]

    def _require_active(self, resource: str, holder: str, token: int, now: int) -> Lease:
        _check_name(resource, "resource")
        _check_name(holder, "holder")
        _check_int(token, "token", 1)
        _check_int(now, "now", 0)
        current = self._leases.get(resource)
        if current is None or not current.is_active(now):
            raise StaleTokenError(f"resource {resource!r} has no active lease")
        if current.holder != holder or current.token != token:
            raise StaleTokenError(f"holder {holder!r} with token {token} does not own {resource!r}")
        return current


def load_leases(records: Iterable[Mapping[str, Any]]) -> LeaseTable:
    """Build a ``LeaseTable`` from records shaped like ``Lease.to_dict()``.

    Each record must have exactly the lease fields; resources must be unique.
    New grants continue the fencing sequence after each loaded token.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise LeaseError("records must be an iterable of mappings")
    table = LeaseTable()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise LeaseError(f"record {index} must be a mapping")
        keys = set(record)
        if keys != RECORD_FIELDS:
            missing = sorted(RECORD_FIELDS - keys)
            unknown = sorted(str(key) for key in keys - RECORD_FIELDS)
            raise LeaseError(f"record {index} has missing fields {missing} and unknown fields {unknown}")
        try:
            lease = Lease(**record)
        except LeaseError as exc:
            raise LeaseError(f"record {index}: {exc}") from None
        if lease.resource in table._leases:
            raise LeaseError(f"record {index} duplicates resource {lease.resource!r}")
        table._leases[lease.resource] = lease
        table._last_token[lease.resource] = lease.token
    return table
