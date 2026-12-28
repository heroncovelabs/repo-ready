"""Deterministic in-memory lease table for worker coordination (variant d28c-118).

A :class:`LeaseTable` grants each resource to at most one worker at a time.
Every grant receives a fencing token drawn from a counter that only moves
forward, so a worker holding an old token can be detected and rejected even
after its lease has been re-granted to someone else.

Time is never read from the system clock: every operation takes an explicit
integer ``now`` and leases are expired when ``now >= expires_at``.  All
collections returned by the table are ordered by resource name, so identical
call sequences always produce identical results.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

_RECORD_FIELDS = ("resource", "holder", "token", "granted_at", "expires_at")


class LeaseError(ValueError):
    """Raised for invalid arguments or malformed lease records."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder or fencing token does not match the active lease."""


def _require_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LeaseError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise LeaseError(f"{field} must not have leading or trailing whitespace")
    return value


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{field} must be an integer")
    if value < minimum:
        raise LeaseError(f"{field} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class Lease:
    """A grant of ``resource`` to ``holder`` valid for ``granted_at <= now < expires_at``."""

    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def __post_init__(self) -> None:
        _require_name(self.resource, "resource")
        _require_name(self.holder, "holder")
        _require_int(self.token, "token", 1)
        _require_int(self.granted_at, "granted_at", 0)
        _require_int(self.expires_at, "expires_at", 0)
        if self.expires_at <= self.granted_at:
            raise LeaseError("expires_at must be greater than granted_at")

    def is_expired(self, now: int) -> bool:
        """Return whether the lease has lapsed at time ``now``."""
        return _require_int(now, "now", 0) >= self.expires_at


class LeaseTable:
    """Tracks at most one lease per resource and issues fencing tokens."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Build a table from serialized leases, as produced by :meth:`to_records`.

        Each record must be a mapping with exactly the lease fields.  Duplicate
        resources and reused tokens are rejected.  New grants continue from the
        highest token seen.
        """
        table = cls()
        seen_tokens: set[int] = set()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise LeaseError(f"record {index} must be a mapping")
            keys = set(record)
            if keys != set(_RECORD_FIELDS):
                missing = sorted(set(_RECORD_FIELDS) - keys)
                unknown = sorted(str(key) for key in keys - set(_RECORD_FIELDS))
                raise LeaseError(
                    f"record {index} has missing fields {missing} and unknown fields {unknown}"
                )
            lease = Lease(**{field: record[field] for field in _RECORD_FIELDS})
            if lease.resource in table._leases:
                raise LeaseError(f"record {index} duplicates resource {lease.resource!r}")
            if lease.token in seen_tokens:
                raise LeaseError(f"record {index} reuses token {lease.token}")
            seen_tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
        return table

    def to_records(self) -> list[dict[str, Any]]:
        """Serialize every stored lease, expired or not, ordered by resource."""
        return [asdict(self._leases[resource]) for resource in sorted(self._leases)]

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the active lease on ``resource`` at ``now``, if any."""
        _require_int(now, "now", 0)
        lease = self._leases.get(_require_name(resource, "resource"))
        if lease is None or lease.is_expired(now):
            return None
        return lease

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return all leases still active at ``now``, ordered by resource."""
        _require_int(now, "now", 0)
        return tuple(
            self._leases[resource]
            for resource in sorted(self._leases)
            if not self._leases[resource].is_expired(now)
        )

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` time units with a fresh token.

        Raises :class:`LeaseConflictError` if the resource has an active lease,
        even one held by ``holder``; use :meth:`renew` to extend it instead.
        """
        _require_name(holder, "holder")
        _require_int(ttl, "ttl", 1)
        current = self.get(resource, now)
        if current is not None:
            raise LeaseConflictError(
                f"resource {resource!r} is leased to {current.holder!r} "
                f"until {current.expires_at}"
            )
        lease = Lease(resource, holder, self._last_token + 1, now, now + ttl)
        self._last_token = lease.token
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease to ``now + ttl``, keeping its fencing token."""
        _require_int(ttl, "ttl", 1)
        current = self._require_current(resource, holder, token, now)
        renewed = Lease(resource, holder, token, current.granted_at, now + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, now: int) -> Lease:
        """Remove the active lease and return it."""
        current = self._require_current(resource, holder, token, now)
        del self._leases[resource]
        return current

    def check_fence(self, resource: str, token: int, now: int) -> Lease:
        """Return the active lease if ``token`` is its fencing token.

        Raises :class:`StaleTokenError` for older, newer or unknown tokens and
        for resources with no active lease.
        """
        _require_int(token, "token", 1)
        current = self.get(resource, now)
        if current is None:
            raise StaleTokenError(f"resource {resource!r} has no active lease")
        if current.token != token:
            raise StaleTokenError(
                f"token {token} is stale for resource {resource!r} (current {current.token})"
            )
        return current

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove and return every lease expired at ``now``, ordered by resource."""
        _require_int(now, "now", 0)
        expired = tuple(
            self._leases[resource]
            for resource in sorted(self._leases)
            if self._leases[resource].is_expired(now)
        )
        for lease in expired:
            del self._leases[lease.resource]
        return expired

    def _require_current(self, resource: str, holder: str, token: int, now: int) -> Lease:
        _require_name(holder, "holder")
        current = self.check_fence(resource, token, now)
        if current.holder != holder:
            raise StaleTokenError(
                f"resource {resource!r} is leased to {current.holder!r}, not {holder!r}"
            )
        return current
