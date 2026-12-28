"""Deterministic in-memory worker lease table (variant d28c-218).

A ``LeaseTable`` grants each resource to at most one holder at a time.  Time is
never read from a clock: every operation takes an explicit integer ``now`` and
a lease is active while ``now < expires_at``.  Each grant receives a fresh
fencing token from a strictly increasing counter, so a worker presenting a
token from an earlier grant is rejected with ``StaleTokenError`` even after the
resource has been re-granted to it.

Renewals keep the token and extend the expiry; ``sweep`` drops expired leases
and returns them sorted by ``(expires_at, resource)``.  ``from_records`` and
``to_records`` round-trip plain mappings, validating every field.  All listings
are sorted so identical inputs always produce identical outputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

RECORD_FIELDS = ("resource", "holder", "token", "granted_at", "expires_at")


class LeaseError(ValueError):
    """Raised for invalid arguments, malformed records, or misuse of a lease."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that another active lease still holds."""


class StaleTokenError(LeaseError):
    """Raised when a fencing token is not the current, unexpired grant."""


@dataclass(frozen=True)
class Lease:
    """One granted lease on ``resource`` held by ``holder``."""

    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        return _time("now", now) < self.expires_at


def _name(label: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise LeaseError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _int(label: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LeaseError(f"{label} must be an integer >= {minimum}")
    return value


def _time(label: str, value: object) -> int:
    return _int(label, value, 0)


class LeaseTable:
    """Mutable table of leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> LeaseTable:
        """Build a table from mappings with exactly the ``RECORD_FIELDS`` keys.

        The next token issued is one greater than the largest loaded token.
        """
        table = cls()
        seen_tokens: set[int] = set()
        for index, record in enumerate(records):
            label = f"record {index}"
            if not isinstance(record, Mapping):
                raise LeaseError(f"{label} must be a mapping")
            if set(record) != set(RECORD_FIELDS):
                raise LeaseError(f"{label} must have exactly the fields {', '.join(RECORD_FIELDS)}")
            resource = _name(f"{label} resource", record["resource"])
            holder = _name(f"{label} holder", record["holder"])
            token = _int(f"{label} token", record["token"], 1)
            granted_at = _time(f"{label} granted_at", record["granted_at"])
            expires_at = _time(f"{label} expires_at", record["expires_at"])
            if expires_at <= granted_at:
                raise LeaseError(f"{label} expires_at must be greater than granted_at")
            if resource in table._leases:
                raise LeaseError(f"{label} duplicates resource {resource!r}")
            if token in seen_tokens:
                raise LeaseError(f"{label} duplicates token {token}")
            seen_tokens.add(token)
            table._leases[resource] = Lease(resource, holder, token, granted_at, expires_at)
            table._last_token = max(table._last_token, token)
        return table

    def to_records(self) -> list[dict[str, object]]:
        """Return every stored lease (active or not) as records sorted by resource."""
        return [
            {field: getattr(lease, field) for field in RECORD_FIELDS}
            for lease in self._sorted(self._leases.values())
        ]

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` ticks with a new token.

        An expired lease on the resource is replaced; an active one, even if
        held by ``holder``, raises ``LeaseConflictError`` (use ``renew``).
        """
        resource = _name("resource", resource)
        holder = _name("holder", holder)
        now = _time("now", now)
        ttl = _int("ttl", ttl, 1)
        current = self._leases.get(resource)
        if current is not None and current.is_active(now):
            raise LeaseConflictError(f"resource {resource!r} is leased until {current.expires_at}")
        self._last_token += 1
        lease = Lease(resource, holder, self._last_token, now, now + ttl)
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the current lease to ``now + ttl``, keeping its token."""
        ttl = _int("ttl", ttl, 1)
        current = self.check(resource, token, now)
        lease = Lease(current.resource, current.holder, current.token, current.granted_at, now + ttl)
        self._leases[resource] = lease
        return lease

    def release(self, resource: str, token: int, now: int) -> Lease:
        """Remove the current lease and return it."""
        current = self.check(resource, token, now)
        del self._leases[resource]
        return current

    def check(self, resource: str, token: int, now: int) -> Lease:
        """Return the lease if ``token`` is the current unexpired grant.

        This is the fencing check a guarded resource performs before accepting
        a write; any older or unknown token raises ``StaleTokenError``.
        """
        resource = _name("resource", resource)
        token = _int("token", token, 1)
        now = _time("now", now)
        current = self._leases.get(resource)
        if current is None or current.token != token:
            raise StaleTokenError(f"token {token} is not the current lease on {resource!r}")
        if not current.is_active(now):
            raise StaleTokenError(f"token {token} on {resource!r} expired at {current.expires_at}")
        return current

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the active lease on ``resource``, or ``None``."""
        resource = _name("resource", resource)
        now = _time("now", now)
        current = self._leases.get(resource)
        return current if current is not None and current.is_active(now) else None

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return all active leases sorted by resource."""
        now = _time("now", now)
        return self._sorted(lease for lease in self._leases.values() if lease.is_active(now))

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Drop expired leases and return them sorted by ``(expires_at, resource)``."""
        now = _time("now", now)
        expired = [lease for lease in self._leases.values() if not lease.is_active(now)]
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(sorted(expired, key=lambda lease: (lease.expires_at, lease.resource)))

    @staticmethod
    def _sorted(leases: Iterable[Lease]) -> tuple[Lease, ...]:
        return tuple(sorted(leases, key=lambda lease: lease.resource))
