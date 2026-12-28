"""Deterministic in-memory worker lease table (variant d28c-138).

Workers obtain a lease on a named resource for a fixed time-to-live and receive
a fencing token. Tokens increase monotonically across the table, so a token
issued earlier can never be mistaken for the current one. Time is supplied by
the caller as non-negative integers (for example seconds since an epoch) and
must never move backwards; a lease is active while ``now < expires_at``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "Lease",
    "LeaseConflictError",
    "LeaseError",
    "LeaseTable",
    "StaleTokenError",
    "lease_from_record",
]

RECORD_FIELDS = frozenset({"resource", "holder", "token", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid input or an invalid lease operation."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder/token pair is not the current active lease."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    token: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        return now < self.expires_at

    def to_record(self) -> dict[str, object]:
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "expires_at": self.expires_at,
        }


def _check_name(label: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise LeaseError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _check_int(label: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{label} must be an integer")
    if value < minimum:
        raise LeaseError(f"{label} must be >= {minimum}")
    return value


def lease_from_record(record: object) -> Lease:
    """Build a validated :class:`Lease` from a mapping with exactly the lease fields."""
    if not isinstance(record, Mapping):
        raise LeaseError("lease record must be a mapping")
    keys = set(record)
    if keys != RECORD_FIELDS:
        missing = sorted(RECORD_FIELDS - keys, key=str)
        unknown = sorted(keys - RECORD_FIELDS, key=str)
        raise LeaseError(f"lease record fields invalid: missing={missing} unknown={unknown}")
    return Lease(
        resource=_check_name("resource", record["resource"]),
        holder=_check_name("holder", record["holder"]),
        token=_check_int("token", record["token"], 1),
        expires_at=_check_int("expires_at", record["expires_at"], 0),
    )


class LeaseTable:
    """Tracks at most one lease per resource and issues fencing tokens."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0
        self._last_now = 0

    @classmethod
    def from_records(cls, records: Iterable[object]) -> LeaseTable:
        """Restore a table from lease records; tokens continue after the highest one."""
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise LeaseError("records must be an iterable of lease records")
        table = cls()
        seen_tokens: set[int] = set()
        for record in records:
            lease = lease_from_record(record)
            if lease.resource in table._leases:
                raise LeaseError(f"duplicate lease for resource {lease.resource!r}")
            if lease.token in seen_tokens:
                raise LeaseError(f"duplicate fencing token {lease.token}")
            seen_tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
        return table

    def _observe(self, now: object) -> int:
        checked = _check_int("now", now, 0)
        if checked < self._last_now:
            raise LeaseError(f"now must not move backwards (last seen {self._last_now})")
        self._last_now = checked
        return checked

    def _current(self, resource: str, holder: str, token: int, now: int) -> Lease:
        lease = self._leases.get(resource)
        if lease is None or not lease.is_active(now) or (lease.holder, lease.token) != (holder, token):
            raise StaleTokenError(f"token {token} is not the active lease for {resource!r}")
        return lease

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant a new lease, replacing an expired one; active leases conflict."""
        _check_name("resource", resource)
        _check_name("holder", holder)
        _check_int("ttl", ttl, 1)
        now = self._observe(now)
        existing = self._leases.get(resource)
        if existing is not None and existing.is_active(now):
            raise LeaseConflictError(f"resource {resource!r} is leased until {existing.expires_at}")
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, now + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend an active lease to at least ``now + ttl``, keeping its fencing token."""
        _check_name("resource", resource)
        _check_name("holder", holder)
        _check_int("token", token, 1)
        _check_int("ttl", ttl, 1)
        now = self._observe(now)
        lease = self._current(resource, holder, token, now)
        renewed = Lease(resource, holder, token, max(lease.expires_at, now + ttl))
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, now: int) -> Lease:
        """Remove an active lease held by ``holder`` with ``token`` and return it."""
        _check_name("resource", resource)
        _check_name("holder", holder)
        _check_int("token", token, 1)
        now = self._observe(now)
        lease = self._current(resource, holder, token, now)
        del self._leases[resource]
        return lease

    def check_fence(self, resource: str, token: int, now: int) -> Lease:
        """Return the active lease if ``token`` is current, else raise :class:`StaleTokenError`."""
        _check_name("resource", resource)
        _check_int("token", token, 1)
        now = self._observe(now)
        lease = self._leases.get(resource)
        if lease is None or not lease.is_active(now) or lease.token != token:
            raise StaleTokenError(f"token {token} is stale for {resource!r}")
        return lease

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Drop expired leases, returning them ordered by (expires_at, resource)."""
        now = self._observe(now)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(now)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def leases(self) -> tuple[Lease, ...]:
        """Return all tracked leases ordered by resource name."""
        return tuple(self._leases[name] for name in sorted(self._leases))

    def to_records(self) -> list[dict[str, object]]:
        return [lease.to_record() for lease in self.leases()]
