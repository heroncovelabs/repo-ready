"""Deterministic in-memory worker lease table (variant d28c-168).

A :class:`LeaseTable` hands out exclusive, time-limited leases on named
resources to workers.  Time is an explicit integer tick supplied by the caller,
so behaviour never depends on the wall clock, and the table rejects ticks that
move backwards.

Every grant receives a fencing token drawn from a counter that only increases
across the whole table.  Renewing keeps the token; re-granting after expiry or
release issues a new one.  A token is therefore valid exactly while it belongs
to the resource's current, unexpired lease, and :meth:`LeaseTable.check_token`
lets a downstream store reject writes from a worker whose lease was lost.

A lease is active while ``now < expires_at``; at ``now == expires_at`` it has
expired.  Every method that returns several leases orders them deterministically.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_RECORD_FIELDS = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid arguments, malformed records or missing leases."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder or fencing token no longer owns the active lease."""


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise LeaseError(f"{field} must be a string, got {type(value).__name__}")
    if not value or value != value.strip():
        raise LeaseError(f"{field} must be non-empty without surrounding whitespace: {value!r}")
    if not value.isprintable():
        raise LeaseError(f"{field} must not contain control characters: {value!r}")
    return value


def _check_int(value: object, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{field} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise LeaseError(f"{field} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Lease:
    """An exclusive lease on ``resource`` held by ``holder``."""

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
        _check_int(self.expires_at, "expires_at", minimum=self.granted_at + 1)

    def is_active(self, now: int) -> bool:
        """Return whether the lease is still held at tick ``now``."""
        return _check_int(now, "now", minimum=0) < self.expires_at

    def to_record(self) -> dict[str, Any]:
        """Return the lease as a plain mapping accepted by :meth:`LeaseTable.from_records`."""
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }


class LeaseTable:
    """In-memory table of leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0
        self._clock = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Build a table from lease records such as those from :meth:`snapshot`.

        Each record must have exactly the :class:`Lease` fields.  Resources and
        tokens must be unique.  New tokens continue after the highest loaded one.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise LeaseError("records must be an iterable of mappings")
        table = cls()
        tokens: set[int] = set()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise LeaseError(f"record {index} must be a mapping, got {type(record).__name__}")
            keys = set(record)
            if keys != _RECORD_FIELDS:
                missing = sorted(_RECORD_FIELDS - keys, key=str)
                extra = sorted(keys - _RECORD_FIELDS, key=str)
                raise LeaseError(f"record {index} has missing fields {missing} and unknown fields {extra}")
            try:
                lease = Lease(**record)
            except LeaseError as exc:
                raise LeaseError(f"record {index}: {exc}") from None
            if lease.resource in table._leases:
                raise LeaseError(f"record {index}: duplicate resource {lease.resource!r}")
            if lease.token in tokens:
                raise LeaseError(f"record {index}: duplicate token {lease.token}")
            tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
            table._clock = max(table._clock, lease.granted_at)
        return table

    def _advance(self, now: object) -> int:
        tick = _check_int(now, "now", minimum=0)
        if tick < self._clock:
            raise LeaseError(f"now must not move backwards: {tick} < {self._clock}")
        self._clock = tick
        return tick

    def _current(self, resource: str, holder: str, token: int, now: int) -> Lease:
        lease = self._leases.get(resource)
        if lease is None:
            raise StaleTokenError(f"no lease is held on {resource!r}")
        if not lease.is_active(now):
            raise StaleTokenError(f"lease on {resource!r} expired at {lease.expires_at}")
        if lease.holder != holder or lease.token != token:
            raise StaleTokenError(f"{holder!r} with token {token} does not hold {resource!r}")
        return lease

    def grant(self, resource: str, holder: str, *, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` ticks with a fresh token.

        An expired lease on the resource is replaced; an active one raises
        :class:`LeaseConflictError`, even for the same holder (use :meth:`renew`).
        """
        _check_name(resource, "resource")
        _check_name(holder, "holder")
        _check_int(ttl, "ttl", minimum=1)
        tick = self._advance(now)
        existing = self._leases.get(resource)
        if existing is not None and existing.is_active(tick):
            raise LeaseConflictError(
                f"{resource!r} is held by {existing.holder!r} until {existing.expires_at}"
            )
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, tick, tick + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, *, now: int, ttl: int) -> Lease:
        """Extend the active lease to ``now + ttl`` (never shortening it), keeping its token.

        Raises :class:`StaleTokenError` if the lease expired or ``holder`` and
        ``token`` do not match it.
        """
        _check_name(resource, "resource")
        _check_name(holder, "holder")
        _check_int(token, "token", minimum=1)
        _check_int(ttl, "ttl", minimum=1)
        tick = self._advance(now)
        lease = self._current(resource, holder, token, tick)
        renewed = Lease(resource, holder, lease.token, lease.granted_at, max(lease.expires_at, tick + ttl))
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, *, now: int) -> Lease:
        """Remove and return the active lease held by ``holder`` with ``token``."""
        _check_name(resource, "resource")
        _check_name(holder, "holder")
        _check_int(token, "token", minimum=1)
        tick = self._advance(now)
        lease = self._current(resource, holder, token, tick)
        del self._leases[resource]
        return lease

    def check_token(self, resource: str, token: int, *, now: int) -> Lease:
        """Return the active lease if ``token`` fences it, else raise :class:`StaleTokenError`."""
        _check_name(resource, "resource")
        _check_int(token, "token", minimum=1)
        tick = self._advance(now)
        lease = self._leases.get(resource)
        if lease is None or not lease.is_active(tick) or lease.token != token:
            raise StaleTokenError(f"token {token} is stale for {resource!r}")
        return lease

    def get(self, resource: str, *, now: int) -> Lease | None:
        """Return the active lease on ``resource``, or ``None``."""
        _check_name(resource, "resource")
        tick = self._advance(now)
        lease = self._leases.get(resource)
        return lease if lease is not None and lease.is_active(tick) else None

    def active(self, *, now: int) -> tuple[Lease, ...]:
        """Return the active leases ordered by resource."""
        tick = self._advance(now)
        return tuple(
            lease for _, lease in sorted(self._leases.items()) if lease.is_active(tick)
        )

    def sweep(self, *, now: int) -> tuple[Lease, ...]:
        """Remove expired leases and return them ordered by ``(expires_at, resource)``."""
        tick = self._advance(now)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(tick)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def snapshot(self) -> list[dict[str, Any]]:
        """Return every stored lease, expired or not, as records ordered by resource."""
        return [lease.to_record() for _, lease in sorted(self._leases.items())]
