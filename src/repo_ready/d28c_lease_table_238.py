"""Deterministic in-memory worker lease table (variant d28c-238).

A :class:`LeaseTable` grants each resource to at most one holder at a time.
Time is never read from a clock: every operation takes an explicit integer
``now`` (for example seconds since some epoch), so behaviour is fully
reproducible.  A lease is active while ``now < expires_at``.

Every grant receives a fencing token that is strictly greater than any token
the table has issued before.  Renewal keeps the token; a new grant after
release or expiry gets a fresh one, so a worker still holding an old token is
rejected with :class:`StaleTokenError` by :meth:`LeaseTable.renew`,
:meth:`LeaseTable.release` and :meth:`LeaseTable.check_fence`.

All results that list several leases are sorted, so output order never depends
on insertion order.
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
    """Raised when a fencing token is not the current active one."""


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LeaseError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise LeaseError(f"{field} must not have surrounding whitespace")
    return value


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{field} must be an integer")
    if value < minimum:
        raise LeaseError(f"{field} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class Lease:
    """A grant of ``resource`` to ``holder`` valid until ``expires_at``."""

    resource: str
    holder: str
    token: int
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
        return _check_int(now, "now", 0) < self.expires_at

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


class LeaseTable:
    """Mutable table of leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Rebuild a table from :meth:`to_records` output.

        Records must have exactly the lease fields, and resources and tokens
        must be unique.  New tokens continue after the highest loaded token.
        """
        table = cls()
        tokens: set[int] = set()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise LeaseError(f"record {index} must be a mapping")
            if set(record) != set(_RECORD_FIELDS):
                raise LeaseError(f"record {index} must have exactly the fields {', '.join(_RECORD_FIELDS)}")
            try:
                lease = Lease(**{field: record[field] for field in _RECORD_FIELDS})
            except LeaseError as exc:
                raise LeaseError(f"record {index}: {exc}") from None
            if lease.resource in table._leases:
                raise LeaseError(f"record {index}: duplicate resource {lease.resource!r}")
            if lease.token in tokens:
                raise LeaseError(f"record {index}: duplicate token {lease.token}")
            tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
        return table

    def to_records(self) -> list[dict[str, Any]]:
        """Return every stored lease (active or not) sorted by resource."""
        return [self._leases[name].to_record() for name in sorted(self._leases)]

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the active lease on ``resource``, or ``None``."""
        lease = self._leases.get(_check_name(resource, "resource"))
        if lease is None or not lease.is_active(now):
            return None
        return lease

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return all active leases sorted by resource."""
        _check_int(now, "now", 0)
        return tuple(self._leases[name] for name in sorted(self._leases) if self._leases[name].is_active(now))

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` units with a new token."""
        _check_name(holder, "holder")
        _check_int(ttl, "ttl", 1)
        current = self.get(resource, now)
        if current is not None:
            raise LeaseConflictError(
                f"resource {resource!r} is leased to {current.holder!r} until {current.expires_at}"
            )
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, now, now + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease identified by ``token`` to ``now + ttl``."""
        _check_int(ttl, "ttl", 1)
        current = self.check_fence(resource, token, now)
        renewed = Lease(resource, current.holder, current.token, current.granted_at, now + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, token: int, now: int) -> Lease:
        """Remove the active lease identified by ``token`` and return it."""
        current = self.check_fence(resource, token, now)
        del self._leases[resource]
        return current

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Drop expired leases, returning them sorted by (expires_at, resource)."""
        _check_int(now, "now", 0)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(now)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def check_fence(self, resource: str, token: int, now: int) -> Lease:
        """Return the active lease if ``token`` is current, else raise."""
        _check_int(token, "token", 1)
        current = self.get(resource, now)
        if current is None:
            raise StaleTokenError(f"resource {resource!r} has no active lease")
        if token != current.token:
            raise StaleTokenError(f"token {token} is stale for resource {resource!r} (current {current.token})")
        return current
