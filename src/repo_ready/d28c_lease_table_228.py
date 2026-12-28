"""Deterministic in-memory worker lease table (variant d28c-228).

A :class:`LeaseTable` grants each resource to at most one worker at a time.
Time is never read from a clock: every operation takes an explicit integer
``now`` and the table rejects time that moves backwards, so the same calls
always produce the same results.

Every grant hands out a *fencing token*, a per-resource integer that only
ever increases (it survives release and expiry).  Workers attach the token to
their writes and the storage side calls :meth:`LeaseTable.fence`, which
raises :class:`StaleTokenError` for any token other than the current live
one, so a worker whose lease lapsed cannot clobber its successor.

A lease is live while ``now < expires_at``; at ``now == expires_at`` it has
expired.  All collections are returned sorted by resource name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_RECORD_KEYS = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for malformed input or an operation the table cannot perform."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has a live lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder/token pair does not match the live lease."""


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LeaseError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise LeaseError(f"{field} must not have leading or trailing whitespace")
    return value


def _check_int(value: object, field: str, *, minimum: int) -> int:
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
        _check_name(self.resource, "resource")
        _check_name(self.holder, "holder")
        _check_int(self.token, "token", minimum=1)
        _check_int(self.granted_at, "granted_at", minimum=0)
        _check_int(self.expires_at, "expires_at", minimum=0)
        if self.expires_at <= self.granted_at:
            raise LeaseError("expires_at must be greater than granted_at")

    def is_live(self, now: int) -> bool:
        """Return whether the lease is still valid at ``now``."""
        return now < self.expires_at

    def to_record(self) -> dict[str, Any]:
        """Return the lease as a plain, JSON-serialisable mapping."""
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_record(cls, record: object) -> Lease:
        """Build a lease from a mapping with exactly the :meth:`to_record` keys."""
        if not isinstance(record, Mapping):
            raise LeaseError("lease record must be a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            unknown = sorted(keys - _RECORD_KEYS, key=str)
            raise LeaseError(f"lease record keys invalid: missing={missing} unknown={unknown}")
        return cls(**{key: record[key] for key in _RECORD_KEYS})


class LeaseTable:
    """Grants, renews, releases and sweeps leases at caller-supplied times."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token: dict[str, int] = {}
        self._clock = 0

    @classmethod
    def from_records(cls, records: Iterable[object]) -> LeaseTable:
        """Rebuild a table from :meth:`Lease.to_record` mappings.

        Each resource may appear once.  Fencing continues from the highest
        loaded token and the clock starts at the latest ``granted_at``.
        """
        if not isinstance(records, Iterable) or isinstance(records, (str, bytes, Mapping)):
            raise LeaseError("records must be an iterable of lease records")
        table = cls()
        for record in records:
            lease = Lease.from_record(record)
            if lease.resource in table._leases:
                raise LeaseError(f"duplicate record for resource {lease.resource!r}")
            table._leases[lease.resource] = lease
            table._last_token[lease.resource] = lease.token
            table._clock = max(table._clock, lease.granted_at)
        return table

    def _advance(self, now: object) -> int:
        now = _check_int(now, "now", minimum=0)
        if now < self._clock:
            raise LeaseError(f"now={now} is earlier than the last observed time {self._clock}")
        self._clock = now
        return now

    def _live(self, resource: str, now: int) -> Lease | None:
        lease = self._leases.get(resource)
        return lease if lease is not None and lease.is_live(now) else None

    def _require_holder(self, resource: object, holder: object, token: object, now: int) -> Lease:
        resource = _check_name(resource, "resource")
        holder = _check_name(holder, "holder")
        token = _check_int(token, "token", minimum=1)
        lease = self._live(resource, now)
        if lease is None or lease.holder != holder or lease.token != token:
            raise StaleTokenError(f"{holder!r} does not hold {resource!r} with token {token}")
        return lease

    def grant(self, resource: str, holder: str, *, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` time units with a fresh token."""
        now = self._advance(now)
        resource = _check_name(resource, "resource")
        holder = _check_name(holder, "holder")
        ttl = _check_int(ttl, "ttl", minimum=1)
        current = self._live(resource, now)
        if current is not None:
            raise LeaseConflictError(f"{resource!r} is leased to {current.holder!r} until {current.expires_at}")
        token = self._last_token.get(resource, 0) + 1
        lease = Lease(resource, holder, token, now, now + ttl)
        self._leases[resource] = lease
        self._last_token[resource] = token
        return lease

    def renew(self, resource: str, holder: str, token: int, *, now: int, ttl: int) -> Lease:
        """Extend a live lease to ``now + ttl``, keeping its token."""
        now = self._advance(now)
        ttl = _check_int(ttl, "ttl", minimum=1)
        lease = self._require_holder(resource, holder, token, now)
        renewed = Lease(lease.resource, lease.holder, lease.token, now, now + ttl)
        self._leases[lease.resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, *, now: int) -> Lease:
        """Give up a live lease early and return it."""
        now = self._advance(now)
        lease = self._require_holder(resource, holder, token, now)
        del self._leases[lease.resource]
        return lease

    def fence(self, resource: str, token: int, *, now: int) -> Lease:
        """Return the live lease if ``token`` is current, else raise :class:`StaleTokenError`."""
        now = self._advance(now)
        resource = _check_name(resource, "resource")
        token = _check_int(token, "token", minimum=1)
        lease = self._live(resource, now)
        if lease is None or lease.token != token:
            raise StaleTokenError(f"token {token} is stale for {resource!r}")
        return lease

    def sweep(self, *, now: int) -> tuple[Lease, ...]:
        """Remove and return every lease expired at ``now``, sorted by resource."""
        now = self._advance(now)
        expired = tuple(sorted((lease for lease in self._leases.values() if not lease.is_live(now)), key=_by_resource))
        for lease in expired:
            del self._leases[lease.resource]
        return expired

    def leases(self) -> tuple[Lease, ...]:
        """Return all stored leases (live or not yet swept), sorted by resource."""
        return tuple(sorted(self._leases.values(), key=_by_resource))

    def to_records(self) -> list[dict[str, Any]]:
        """Return stored leases as records, sorted by resource."""
        return [lease.to_record() for lease in self.leases()]


def _by_resource(lease: Lease) -> str:
    return lease.resource
