"""Deterministic in-memory worker lease table (variant d28c-028).

A :class:`LeaseTable` grants exclusive, time-bounded leases on named
resources to workers.  Time is an explicit integer tick supplied by the
caller (``now``), so behaviour is fully deterministic and never reads a
clock.  Ticks may not move backwards between calls.

Every grant receives a fencing token from a counter that only ever
increases, so a token is never reused, even across resources.  A worker
whose lease expired or was re-granted holds a *stale* token: renewals,
releases and :meth:`LeaseTable.check_token` reject it with
:class:`StaleTokenError`.

A lease is active while ``now < expires_at``; at ``now == expires_at`` it
has expired.  All multi-lease results are returned in a stable order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_RECORD_FIELDS = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid arguments, malformed records or bad lease state."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has an active lease."""


class LeaseNotFoundError(LeaseError):
    """Raised when a resource has no lease at all."""


class StaleTokenError(LeaseError):
    """Raised when a fencing token is not the resource's current active token."""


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
        raise LeaseError(f"{field} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Lease:
    """An exclusive lease on ``resource`` held by ``holder`` until ``expires_at``."""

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

    def is_active(self, now: int) -> bool:
        """Return whether the lease is still held at tick ``now``."""
        return _require_int(now, "now", 0) < self.expires_at

    def to_record(self) -> dict[str, Any]:
        """Return the lease as a plain JSON-serializable mapping."""
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Lease:
        """Build a lease from a mapping with exactly the lease fields."""
        if not isinstance(record, Mapping):
            raise LeaseError("lease record must be a mapping")
        keys = set(record)
        missing = sorted(_RECORD_FIELDS - keys)
        unknown = sorted(keys - _RECORD_FIELDS, key=str)
        if missing:
            raise LeaseError(f"lease record missing field(s): {', '.join(missing)}")
        if unknown:
            raise LeaseError(f"lease record has unknown field(s): {', '.join(map(str, unknown))}")
        return cls(**record)


class LeaseTable:
    """In-memory table of resource leases with fencing tokens."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0
        self._last_now = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Restore a table from lease records, e.g. the output of :meth:`to_records`.

        Resources and tokens must be unique.  The next token issued is one
        greater than the largest restored token, and the clock starts at the
        latest restored ``granted_at``.
        """
        if isinstance(records, (str, bytes, Mapping)):
            raise LeaseError("records must be an iterable of lease mappings")
        try:
            items = list(records)
        except TypeError:
            raise LeaseError("records must be an iterable of lease mappings") from None
        leases = [Lease.from_record(record) for record in items]
        table = cls()
        tokens: set[int] = set()
        for lease in leases:
            if lease.resource in table._leases:
                raise LeaseError(f"duplicate lease for resource {lease.resource!r}")
            if lease.token in tokens:
                raise LeaseError(f"duplicate fencing token {lease.token}")
            tokens.add(lease.token)
            table._leases[lease.resource] = lease
        table._last_token = max(tokens, default=0)
        table._last_now = max((lease.granted_at for lease in leases), default=0)
        return table

    def _advance(self, now: object) -> int:
        tick = _require_int(now, "now", 0)
        if tick < self._last_now:
            raise LeaseError(f"now must not move backwards (last {self._last_now}, got {tick})")
        self._last_now = tick
        return tick

    def _fenced(self, resource: str, holder: str | None, token: object, now: int) -> Lease:
        _require_int(token, "token", 1)
        lease = self._leases.get(resource)
        if lease is None:
            raise LeaseNotFoundError(f"no lease for resource {resource!r}")
        if lease.token != token:
            raise StaleTokenError(f"token {token} is stale for {resource!r} (current {lease.token})")
        if not lease.is_active(now):
            raise StaleTokenError(f"lease on {resource!r} with token {token} expired at {lease.expires_at}")
        if holder is not None and lease.holder != holder:
            raise StaleTokenError(f"token {token} for {resource!r} is not held by {holder!r}")
        return lease

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` ticks with a fresh token.

        Raises :class:`LeaseConflictError` if the resource has an active lease,
        including one held by ``holder`` (use :meth:`renew` instead).
        """
        _require_name(resource, "resource")
        _require_name(holder, "holder")
        _require_int(ttl, "ttl", 1)
        tick = self._advance(now)
        current = self._leases.get(resource)
        if current is not None and current.is_active(tick):
            raise LeaseConflictError(
                f"resource {resource!r} is leased to {current.holder!r} until {current.expires_at}"
            )
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, tick, tick + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend an active lease to ``now + ttl``, keeping its fencing token."""
        _require_name(resource, "resource")
        _require_name(holder, "holder")
        _require_int(ttl, "ttl", 1)
        tick = self._advance(now)
        lease = self._fenced(resource, holder, token, tick)
        renewed = Lease(resource, holder, lease.token, lease.granted_at, tick + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, now: int) -> Lease:
        """Release an active lease early and return it."""
        _require_name(resource, "resource")
        _require_name(holder, "holder")
        tick = self._advance(now)
        lease = self._fenced(resource, holder, token, tick)
        del self._leases[resource]
        return lease

    def check_token(self, resource: str, token: int, now: int) -> Lease:
        """Return the active lease if ``token`` is current, else raise :class:`StaleTokenError`.

        Guarded writers call this before acting so that a worker whose lease
        lapsed or was taken over cannot make changes.
        """
        _require_name(resource, "resource")
        tick = self._advance(now)
        return self._fenced(resource, None, token, tick)

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the active lease on ``resource``, or ``None``."""
        _require_name(resource, "resource")
        tick = self._advance(now)
        lease = self._leases.get(resource)
        return lease if lease is not None and lease.is_active(tick) else None

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return all active leases sorted by resource."""
        tick = self._advance(now)
        return tuple(
            lease for _, lease in sorted(self._leases.items()) if lease.is_active(tick)
        )

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove expired leases and return them sorted by ``(expires_at, resource)``."""
        tick = self._advance(now)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(tick)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def to_records(self) -> list[dict[str, Any]]:
        """Return every stored lease (active or not yet swept) sorted by resource."""
        return [lease.to_record() for _, lease in sorted(self._leases.items())]

    def __len__(self) -> int:
        return len(self._leases)
