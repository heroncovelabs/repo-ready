"""Deterministic in-memory worker lease table (variant d28c-248).

A ``LeaseTable`` hands out exclusive, time-bounded leases on named resources
to workers.  Time is never read from the system clock: every operation takes
an explicit integer ``now`` (for example seconds since an epoch chosen by the
caller), and ``now`` may never move backwards, so a given sequence of calls
always produces the same result.

- ``grant`` gives a free (or expired) resource to a holder and issues a new
  fencing token.  Tokens increase strictly across the whole table.
- ``renew`` extends a live lease; the caller must present the current token.
- ``release`` drops a live lease held by the caller.
- ``sweep`` removes every expired lease and reports them.
- ``check_fence`` rejects writes guarded by a stale token.

A lease is live while ``now < expires_at``; at ``now == expires_at`` it has
expired.  Leases can be exported with ``to_records`` and restored with
``LeaseTable.from_records``, which validates every record strictly.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_TTL",
    "Lease",
    "LeaseConflictError",
    "LeaseError",
    "LeaseTable",
    "StaleTokenError",
]

MAX_TTL = 86_400

RECORD_KEYS = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid input or an operation the table cannot perform."""


class LeaseConflictError(LeaseError):
    """Raised when a resource is already leased to a live holder."""


class StaleTokenError(LeaseError):
    """Raised when a holder or token does not match the live lease."""


@dataclass(frozen=True, order=True)
class Lease:
    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def is_live(self, now: int) -> bool:
        return now < self.expires_at

    def to_record(self) -> dict[str, Any]:
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }


def _check_name(field: str, value: object) -> str:
    if not isinstance(value, str):
        raise LeaseError(f"{field} must be a string")
    if not value or value.strip() != value or not value.isprintable():
        raise LeaseError(f"{field} must be non-empty printable text without surrounding whitespace")
    return value


def _check_int(field: str, value: object, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{field} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise LeaseError(f"{field} must be {bound}")
    return value


class LeaseTable:
    """Exclusive leases keyed by resource name, driven by an explicit clock."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0
        self._last_now = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Rebuild a table from ``to_records`` output, rejecting malformed records."""
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise LeaseError("records must be an iterable of mappings")
        table = cls()
        tokens: set[int] = set()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise LeaseError(f"record {index} must be a mapping")
            keys = set(record)
            if keys != RECORD_KEYS:
                missing = sorted(RECORD_KEYS - keys, key=str)
                extra = sorted(keys - RECORD_KEYS, key=str)
                raise LeaseError(f"record {index} has missing keys {missing} and unknown keys {extra}")
            lease = Lease(
                resource=_check_name("resource", record["resource"]),
                holder=_check_name("holder", record["holder"]),
                token=_check_int("token", record["token"], 1),
                granted_at=_check_int("granted_at", record["granted_at"], 0),
                expires_at=_check_int("expires_at", record["expires_at"], 0),
            )
            if not 0 < lease.expires_at - lease.granted_at <= MAX_TTL:
                raise LeaseError(f"record {index} must expire within 1..{MAX_TTL} of being granted")
            if lease.resource in table._leases:
                raise LeaseError(f"record {index} duplicates resource {lease.resource!r}")
            if lease.token in tokens:
                raise LeaseError(f"record {index} duplicates token {lease.token}")
            tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
            table._last_now = max(table._last_now, lease.granted_at)
        return table

    def _advance(self, now: object) -> int:
        now = _check_int("now", now, 0)
        if now < self._last_now:
            raise LeaseError(f"now must not move backwards (last seen {self._last_now})")
        self._last_now = now
        return now

    def _live(self, resource: str, holder: str, token: object, now: int) -> Lease:
        token = _check_int("token", token, 1)
        lease = self._leases.get(resource)
        if lease is None or not lease.is_live(now):
            raise StaleTokenError(f"no live lease on {resource!r}")
        if lease.holder != holder or lease.token != token:
            raise StaleTokenError(f"holder or token does not match the live lease on {resource!r}")
        return lease

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Lease ``resource`` to ``holder`` until ``now + ttl`` with a fresh token."""
        resource = _check_name("resource", resource)
        holder = _check_name("holder", holder)
        ttl = _check_int("ttl", ttl, 1, MAX_TTL)
        now = self._advance(now)
        current = self._leases.get(resource)
        if current is not None and current.is_live(now):
            raise LeaseConflictError(f"{resource!r} is leased to {current.holder!r} until {current.expires_at}")
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, now, now + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the live lease to ``now + ttl``, keeping its token."""
        resource = _check_name("resource", resource)
        holder = _check_name("holder", holder)
        ttl = _check_int("ttl", ttl, 1, MAX_TTL)
        now = self._advance(now)
        lease = self._live(resource, holder, token, now)
        renewed = Lease(resource, holder, lease.token, now, now + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, holder: str, token: int, now: int) -> Lease:
        """Drop the live lease held by ``holder`` and return it."""
        resource = _check_name("resource", resource)
        holder = _check_name("holder", holder)
        now = self._advance(now)
        lease = self._live(resource, holder, token, now)
        del self._leases[resource]
        return lease

    def check_fence(self, resource: str, token: int, now: int) -> Lease:
        """Return the live lease if ``token`` is current, else raise ``StaleTokenError``."""
        resource = _check_name("resource", resource)
        token = _check_int("token", token, 1)
        now = self._advance(now)
        lease = self._leases.get(resource)
        if lease is None or not lease.is_live(now) or lease.token != token:
            raise StaleTokenError(f"token {token} is stale for {resource!r}")
        return lease

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove expired leases, returned ordered by ``(expires_at, resource)``."""
        now = self._advance(now)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_live(now)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return live leases ordered by resource without modifying the table."""
        now = self._advance(now)
        return tuple(sorted(lease for lease in self._leases.values() if lease.is_live(now)))

    def to_records(self) -> list[dict[str, Any]]:
        """Export every stored lease, live or not, ordered by resource."""
        return [lease.to_record() for lease in sorted(self._leases.values())]
