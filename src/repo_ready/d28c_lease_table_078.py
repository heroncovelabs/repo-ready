"""Deterministic in-memory worker lease table (variant d28c-078).

``LeaseTable`` grants exclusive, time-limited leases on named resources to
workers.  Time is a caller-supplied logical clock (non-negative integers), so
behaviour never depends on wall-clock time:

- a lease is active while ``now < expires_at``;
- ``grant`` fails while another active lease holds the resource, and issues a
  fencing token that is strictly greater than every token previously issued for
  that resource, even after expiry or release;
- ``renew``, ``release`` and ``check_token`` reject stale tokens (superseded,
  expired, or never issued) with ``StaleTokenError``;
- ``sweep`` removes expired leases and returns them;
- the clock may not move backwards.

Every listing is sorted by resource name, so identical call sequences always
produce identical results.  ``LeaseTable.from_records`` rebuilds a table from
plain mappings and rejects malformed records with ``LeaseError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

RECORD_FIELDS = ("resource", "holder", "token", "granted_at", "expires_at")


class LeaseError(ValueError):
    """Raised for invalid arguments or malformed lease records."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a fencing token is not the current active token."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        return now < self.expires_at

    def to_record(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in RECORD_FIELDS}


def _require_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LeaseError(f"{label} must be a non-empty string")
    if value != value.strip():
        raise LeaseError(f"{label} must not have surrounding whitespace")
    return value


def _require_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{label} must be an integer")
    if value < minimum:
        raise LeaseError(f"{label} must be >= {minimum}")
    return value


class LeaseTable:
    """Exclusive leases keyed by resource, driven by an explicit logical clock."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token: dict[str, int] = {}
        self._clock = 0

    def _advance(self, now: object) -> int:
        current = _require_int(now, "now", 0)
        if current < self._clock:
            raise LeaseError(f"now must not go backwards (last seen {self._clock})")
        self._clock = current
        return current

    def _current(self, resource: object, token: object, now: int) -> Lease:
        name = _require_name(resource, "resource")
        fencing = _require_int(token, "token", 1)
        lease = self._leases.get(name)
        if lease is None or lease.token != fencing or not lease.is_active(now):
            raise StaleTokenError(f"token {fencing} is not the active token for {name!r}")
        return lease

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        name = _require_name(resource, "resource")
        worker = _require_name(holder, "holder")
        duration = _require_int(ttl, "ttl", 1)
        current = self._advance(now)
        existing = self._leases.get(name)
        if existing is not None and existing.is_active(current):
            raise LeaseConflictError(f"{name!r} is leased by {existing.holder!r}")
        token = self._last_token.get(name, 0) + 1
        lease = Lease(name, worker, token, current, current + duration)
        self._leases[name] = lease
        self._last_token[name] = token
        return lease

    def renew(self, resource: str, token: int, now: int, ttl: int) -> Lease:
        duration = _require_int(ttl, "ttl", 1)
        current = self._advance(now)
        lease = self._current(resource, token, current)
        renewed = Lease(lease.resource, lease.holder, lease.token, lease.granted_at, current + duration)
        self._leases[lease.resource] = renewed
        return renewed

    def release(self, resource: str, token: int, now: int) -> Lease:
        current = self._advance(now)
        lease = self._current(resource, token, current)
        del self._leases[lease.resource]
        return lease

    def check_token(self, resource: str, token: int, now: int) -> Lease:
        """Fence a write: return the lease if ``token`` is current, else raise."""
        return self._current(resource, token, self._advance(now))

    def sweep(self, now: int) -> tuple[Lease, ...]:
        current = self._advance(now)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(current)),
            key=lambda lease: lease.resource,
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: int) -> tuple[Lease, ...]:
        current = self._advance(now)
        return tuple(
            lease
            for _, lease in sorted(self._leases.items())
            if lease.is_active(current)
        )

    def to_records(self) -> list[dict[str, Any]]:
        return [lease.to_record() for _, lease in sorted(self._leases.items())]

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]], now: int = 0) -> LeaseTable:
        """Rebuild a table from ``to_records`` output; the clock starts at ``now``."""
        table = cls()
        table._advance(now)
        for index, record in enumerate(records):
            lease = _parse_record(record, index)
            if lease.granted_at > table._clock:
                raise LeaseError(f"record {index}: granted_at must not be after now")
            if lease.resource in table._leases:
                raise LeaseError(f"record {index}: duplicate resource {lease.resource!r}")
            table._leases[lease.resource] = lease
            table._last_token[lease.resource] = lease.token
        return table


def _parse_record(record: object, index: int) -> Lease:
    if not isinstance(record, Mapping):
        raise LeaseError(f"record {index}: must be a mapping")
    if set(record) != set(RECORD_FIELDS):
        raise LeaseError(f"record {index}: fields must be exactly {', '.join(RECORD_FIELDS)}")
    try:
        lease = Lease(
            resource=_require_name(record["resource"], "resource"),
            holder=_require_name(record["holder"], "holder"),
            token=_require_int(record["token"], "token", 1),
            granted_at=_require_int(record["granted_at"], "granted_at", 0),
            expires_at=_require_int(record["expires_at"], "expires_at", 0),
        )
    except LeaseError as exc:
        raise LeaseError(f"record {index}: {exc}") from None
    if lease.expires_at <= lease.granted_at:
        raise LeaseError(f"record {index}: expires_at must be after granted_at")
    return lease
