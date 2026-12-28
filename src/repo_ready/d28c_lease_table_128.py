"""Deterministic in-memory worker lease table (variant d28c-128).

A lease grants one holder exclusive use of a named resource for a bounded
number of logical ticks.  Time is supplied by the caller as an integer tick
count, so the table never reads a wall clock and every result is reproducible.

Each grant is assigned a fencing token from a strictly increasing counter.
Renewals keep the token; a new grant always receives a larger one.  Writers
that carry an outdated token can be rejected with :meth:`LeaseTable.fence`.

Rules:

* A lease is active while ``now < expires_at``; it is expired at
  ``now >= expires_at``.
* ``grant`` fails with :class:`LeaseConflictError` while another holder's
  lease on the resource is active.  An expired lease may be replaced.
* ``renew`` and ``release`` require the current holder and token of an active
  lease; anything else raises :class:`StaleLeaseError`.
* ``sweep`` removes expired leases and returns them ordered by
  ``(expires_at, resource)``.  ``active`` lists live leases ordered by resource.

Invalid arguments raise ``TypeError`` (wrong type, including ``bool`` for an
integer) or ``ValueError`` (wrong value, including out-of-range integers).
Lease errors derive from :class:`LeaseError`.  No input values are echoed into
error messages.  Only the stdlib is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

MAX_TICK = 2**63 - 1
MAX_TOKEN = 2**63 - 1
_RECORD_FIELDS = ("resource", "holder", "token", "granted_at", "expires_at")


class LeaseError(Exception):
    """Base class for lease-table failures."""


class LeaseConflictError(LeaseError):
    """The resource is held by an active lease of another holder."""


class StaleLeaseError(LeaseError):
    """The holder, token or resource does not match the current active lease."""


@dataclass(frozen=True)
class Lease:
    """An immutable lease record."""

    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        """Return True while ``now`` is strictly before ``expires_at``."""
        _check_tick(now, "now")
        return now < self.expires_at


def _check_name(value: Any, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _check_int(value: Any, field: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int")
    if value < low or value > high:
        raise ValueError(f"{field} is out of range")
    return value


def _check_tick(value: Any, field: str) -> int:
    return _check_int(value, field, 0, MAX_TICK)


def _check_token(value: Any, field: str) -> int:
    return _check_int(value, field, 1, MAX_TOKEN)


def _check_ttl(value: Any) -> int:
    return _check_int(value, "ttl", 1, MAX_TICK)


class LeaseTable:
    """In-memory table of at most one active lease per resource."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    def __len__(self) -> int:
        return len(self._leases)

    def grant(self, resource: Any, holder: Any, now: Any, ttl: Any) -> Lease:
        """Grant ``holder`` a lease on ``resource`` lasting ``ttl`` ticks."""
        resource = _check_name(resource, "resource")
        holder = _check_name(holder, "holder")
        now = _check_tick(now, "now")
        ttl = _check_ttl(ttl)
        expires_at = now + ttl
        if expires_at > MAX_TICK:
            raise ValueError("ttl runs past the maximum tick")
        current = self._leases.get(resource)
        if current is not None and current.is_active(now):
            raise LeaseConflictError(f"resource {resource!r} is held")
        if self._last_token >= MAX_TOKEN:
            raise ValueError("fencing token space is exhausted")
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, now, expires_at)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: Any, holder: Any, token: Any, now: Any, ttl: Any) -> Lease:
        """Extend the active lease to ``now + ttl``; the token is kept."""
        now = _check_tick(now, "now")
        current = self._require_current(resource, holder, token, now)
        ttl = _check_ttl(ttl)
        expires_at = now + ttl
        if expires_at > MAX_TICK:
            raise ValueError("ttl runs past the maximum tick")
        lease = Lease(current.resource, current.holder, current.token, current.granted_at, expires_at)
        self._leases[lease.resource] = lease
        return lease

    def release(self, resource: Any, holder: Any, token: Any, now: Any) -> Lease:
        """Remove the active lease and return it."""
        current = self._require_current(resource, holder, token, now)
        del self._leases[current.resource]
        return current

    def is_current(self, resource: Any, token: Any, now: Any) -> bool:
        """Return True if ``token`` is the active token for ``resource`` at ``now``."""
        resource = _check_name(resource, "resource")
        token = _check_token(token, "token")
        now = _check_tick(now, "now")
        lease = self._leases.get(resource)
        return lease is not None and lease.is_active(now) and lease.token == token

    def fence(self, resource: Any, token: Any, now: Any) -> None:
        """Raise :class:`StaleLeaseError` unless ``token`` is current."""
        if not self.is_current(resource, token, now):
            raise StaleLeaseError(f"token is not current for resource {resource!r}")

    def sweep(self, now: Any) -> tuple[Lease, ...]:
        """Remove expired leases and return them ordered by (expires_at, resource)."""
        now = _check_tick(now, "now")
        expired = [lease for lease in self._leases.values() if not lease.is_active(now)]
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(sorted(expired, key=lambda lease: (lease.expires_at, lease.resource)))

    def active(self, now: Any) -> tuple[Lease, ...]:
        """Return leases active at ``now``, ordered by resource."""
        now = _check_tick(now, "now")
        live = [lease for lease in self._leases.values() if lease.is_active(now)]
        return tuple(sorted(live, key=lambda lease: lease.resource))

    def snapshot(self) -> tuple[Lease, ...]:
        """Return every stored lease, active or not, ordered by resource."""
        return tuple(sorted(self._leases.values(), key=lambda lease: lease.resource))

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Build a table from lease records (see :func:`lease_from_record`).

        Duplicate resources and tokens are rejected.  The token counter resumes
        above the largest stored token.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise TypeError("records must be an iterable of mappings")
        table = cls()
        seen_tokens: set[int] = set()
        for record in records:
            lease = lease_from_record(record)
            if lease.resource in table._leases:
                raise ValueError("duplicate resource in records")
            if lease.token in seen_tokens:
                raise ValueError("duplicate token in records")
            seen_tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
        return table

    def _require_current(self, resource: Any, holder: Any, token: Any, now: Any) -> Lease:
        resource = _check_name(resource, "resource")
        holder = _check_name(holder, "holder")
        token = _check_token(token, "token")
        now = _check_tick(now, "now")
        lease = self._leases.get(resource)
        if lease is None or not lease.is_active(now) or lease.token != token or lease.holder != holder:
            raise StaleLeaseError(f"no matching active lease for resource {resource!r}")
        return lease


def lease_from_record(record: Any) -> Lease:
    """Validate a mapping with exactly the lease fields and return a :class:`Lease`."""
    if not isinstance(record, Mapping):
        raise TypeError("lease record must be a mapping")
    keys = set(record.keys())
    if keys != set(_RECORD_FIELDS):
        raise ValueError("lease record has missing or unknown fields")
    resource = _check_name(record["resource"], "resource")
    holder = _check_name(record["holder"], "holder")
    token = _check_token(record["token"], "token")
    granted_at = _check_tick(record["granted_at"], "granted_at")
    expires_at = _check_tick(record["expires_at"], "expires_at")
    if expires_at <= granted_at:
        raise ValueError("expires_at must be after granted_at")
    return Lease(resource, holder, token, granted_at, expires_at)
