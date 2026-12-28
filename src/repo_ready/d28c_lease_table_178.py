"""Deterministic in-memory worker lease table (variant d28c-178).

A lease grants one holder exclusive use of a resource until ``expires_at``.
Time is supplied by the caller as integer ticks, so every operation is
deterministic and free of wall-clock reads. A lease is active while
``now < expires_at``; at ``now == expires_at`` it has expired.

Every grant issues a fencing token from a single counter that only grows, so
a newer lease on a resource always carries a larger token than any older one.
Callers pass the token with each protected write; ``check_fence`` rejects
tokens that no longer belong to the active lease.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

RECORD_FIELDS = ("resource", "holder", "token", "granted_at", "expires_at")


class LeaseError(ValueError):
    """Raised for invalid input or a lease operation that cannot proceed."""


class LeaseConflictError(LeaseError):
    """Raised when a resource already has an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder or fencing token no longer owns the lease."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        return now < self.expires_at


def _require_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise LeaseError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _require_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{label} must be an integer")
    if value < minimum:
        raise LeaseError(f"{label} must be >= {minimum}")
    return value


def parse_lease_record(record: Mapping[str, object]) -> Lease:
    """Build a ``Lease`` from a mapping with exactly the ``RECORD_FIELDS`` keys."""
    if not isinstance(record, Mapping):
        raise LeaseError("lease record must be a mapping")
    keys = set(record)
    if keys != set(RECORD_FIELDS):
        missing = sorted(set(RECORD_FIELDS) - keys, key=str)
        extra = sorted(keys - set(RECORD_FIELDS), key=str)
        raise LeaseError(f"lease record fields mismatch: missing={missing} extra={extra}")
    granted_at = _require_int(record["granted_at"], "granted_at", 0)
    expires_at = _require_int(record["expires_at"], "expires_at", granted_at + 1)
    return Lease(
        resource=_require_name(record["resource"], "resource"),
        holder=_require_name(record["holder"], "holder"),
        token=_require_int(record["token"], "token", 1),
        granted_at=granted_at,
        expires_at=expires_at,
    )


class LeaseTable:
    """Holds at most one lease per resource and issues fencing tokens."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> LeaseTable:
        """Restore a table from lease records; resources must be unique."""
        table = cls()
        for record in records:
            lease = parse_lease_record(record)
            if lease.resource in table._leases:
                raise LeaseError(f"duplicate lease record for resource {lease.resource!r}")
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
        return table

    @property
    def last_token(self) -> int:
        return self._last_token

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the active lease on ``resource``, or ``None``."""
        _require_name(resource, "resource")
        _require_int(now, "now", 0)
        lease = self._leases.get(resource)
        return lease if lease is not None and lease.is_active(now) else None

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant a new lease with a fresh token; replaces an expired lease."""
        _require_name(holder, "holder")
        _require_int(ttl, "ttl", 1)
        current = self.get(resource, now)
        if current is not None:
            raise LeaseConflictError(
                f"resource {resource!r} is leased by {current.holder!r} until {current.expires_at}"
            )
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, now, now + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease to ``now + ttl``; the token is unchanged."""
        _require_int(ttl, "ttl", 1)
        lease = self._owned(resource, holder, token, now)
        renewed = replace(lease, expires_at=now + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, now: int) -> Lease:
        """Drop the active lease held by ``holder`` with ``token``."""
        lease = self._owned(resource, holder, token, now)
        del self._leases[resource]
        return lease

    def check_fence(self, resource: str, token: int, now: int) -> Lease:
        """Return the active lease if ``token`` is its fencing token."""
        _require_int(token, "token", 1)
        lease = self.get(resource, now)
        if lease is None:
            raise StaleTokenError(f"resource {resource!r} has no active lease")
        if token != lease.token:
            raise StaleTokenError(
                f"token {token} is stale for resource {resource!r} (current {lease.token})"
            )
        return lease

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove and return expired leases, ordered by resource."""
        _require_int(now, "now", 0)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(now)),
            key=lambda lease: lease.resource,
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return active leases ordered by resource."""
        _require_int(now, "now", 0)
        return tuple(
            sorted(
                (lease for lease in self._leases.values() if lease.is_active(now)),
                key=lambda lease: lease.resource,
            )
        )

    def _owned(self, resource: str, holder: str, token: int, now: int) -> Lease:
        _require_name(holder, "holder")
        lease = self.check_fence(resource, token, now)
        if lease.holder != holder:
            raise StaleTokenError(f"resource {resource!r} is not leased by {holder!r}")
        return lease
