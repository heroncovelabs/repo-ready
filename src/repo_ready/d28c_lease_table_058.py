"""Deterministic in-memory worker lease table (variant d28c-058).

A :class:`LeaseTable` hands out exclusive, time-limited leases on named
resources to workers.  Time is never read from a clock: every operation takes
an explicit integer ``now`` (for example a tick counter or epoch seconds), so
results are fully reproducible.

Every grant receives a *fencing token* that is strictly greater than any token
the table has issued before.  Renewing keeps the token; a re-grant after expiry
or release issues a new one.  :meth:`LeaseTable.check_token` lets a protected
resource reject writes from a worker whose lease was lost (a stale token), and
:meth:`LeaseTable.sweep` removes expired leases.

A lease is active while ``now < expires_at``; at ``now == expires_at`` it has
expired.  All listings are ordered by resource name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_RECORD_KEYS = frozenset({"resource", "holder", "token", "granted_at", "expires_at"})


class LeaseError(ValueError):
    """Raised for invalid arguments or malformed lease records."""


class LeaseConflictError(LeaseError):
    """Raised when granting a resource that already has an active lease."""


class StaleTokenError(LeaseError):
    """Raised when a fencing token is not the resource's current active token."""


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LeaseError(f"{field} must be a non-empty string")
    return value


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{field} must be an integer")
    if value < minimum:
        raise LeaseError(f"{field} must be >= {minimum}")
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
        _check_int(self.token, "token", 1)
        _check_int(self.granted_at, "granted_at", 0)
        _check_int(self.expires_at, "expires_at", 0)
        if self.expires_at <= self.granted_at:
            raise LeaseError("expires_at must be greater than granted_at")

    def is_expired(self, now: int) -> bool:
        """Return whether the lease has expired at time ``now``."""
        return _check_int(now, "now", 0) >= self.expires_at

    def to_record(self) -> dict[str, Any]:
        """Return the lease as a plain dictionary."""
        return {
            "resource": self.resource,
            "holder": self.holder,
            "token": self.token,
            "granted_at": self.granted_at,
            "expires_at": self.expires_at,
        }


class LeaseTable:
    """Exclusive leases keyed by resource name, with monotonic fencing tokens."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    @property
    def last_token(self) -> int:
        """The highest fencing token issued so far (``0`` if none)."""
        return self._last_token

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``holder`` for ``ttl`` time units from ``now``.

        An expired lease on the resource is replaced.  An active lease, even
        one held by the same holder, raises :class:`LeaseConflictError`; use
        :meth:`renew` to extend it.
        """
        _check_name(resource, "resource")
        _check_name(holder, "holder")
        _check_int(now, "now", 0)
        _check_int(ttl, "ttl", 1)
        current = self._leases.get(resource)
        if current is not None and not current.is_expired(now):
            raise LeaseConflictError(
                f"resource {resource!r} is leased to {current.holder!r} "
                f"until {current.expires_at}"
            )
        lease = Lease(resource, holder, self._last_token + 1, now, now + ttl)
        self._last_token = lease.token
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease identified by ``token`` to ``now + ttl``."""
        _check_int(ttl, "ttl", 1)
        current = self._active_lease(resource, token, now)
        renewed = Lease(resource, current.holder, token, current.granted_at, now + ttl)
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, token: int, now: int) -> Lease:
        """Remove the active lease identified by ``token`` and return it."""
        current = self._active_lease(resource, token, now)
        del self._leases[resource]
        return current

    def check_token(self, resource: str, token: int, now: int) -> Lease:
        """Return the active lease if ``token`` is current, else raise.

        Raises :class:`StaleTokenError` when the lease has expired, was
        released, or was superseded by a newer grant.
        """
        return self._active_lease(resource, token, now)

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove and return every lease expired at ``now``, sorted by resource."""
        _check_int(now, "now", 0)
        expired = tuple(
            lease for _, lease in sorted(self._leases.items()) if lease.is_expired(now)
        )
        for lease in expired:
            del self._leases[lease.resource]
        return expired

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return every lease still active at ``now``, sorted by resource."""
        _check_int(now, "now", 0)
        return tuple(
            lease for _, lease in sorted(self._leases.items()) if not lease.is_expired(now)
        )

    def to_records(self) -> list[dict[str, Any]]:
        """Return all stored leases (including unswept expired ones) as records."""
        return [lease.to_record() for _, lease in sorted(self._leases.items())]

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> LeaseTable:
        """Build a table from records shaped like :meth:`Lease.to_record` output.

        Records must have exactly the lease fields, distinct resources and
        distinct tokens.  New grants continue after the highest loaded token.
        """
        table = cls()
        seen_tokens: set[int] = set()
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise LeaseError(f"record {index} must be a mapping")
            keys = set(record)
            if keys != _RECORD_KEYS:
                missing = sorted(_RECORD_KEYS - keys, key=str)
                extra = sorted(keys - _RECORD_KEYS, key=str)
                raise LeaseError(
                    f"record {index} has missing fields {missing} and unknown fields {extra}"
                )
            try:
                lease = Lease(**record)
            except LeaseError as exc:
                raise LeaseError(f"record {index}: {exc}") from None
            if lease.resource in table._leases:
                raise LeaseError(f"record {index}: duplicate resource {lease.resource!r}")
            if lease.token in seen_tokens:
                raise LeaseError(f"record {index}: duplicate token {lease.token}")
            seen_tokens.add(lease.token)
            table._leases[lease.resource] = lease
            table._last_token = max(table._last_token, lease.token)
        return table

    def _active_lease(self, resource: str, token: int, now: int) -> Lease:
        _check_name(resource, "resource")
        _check_int(token, "token", 1)
        _check_int(now, "now", 0)
        current = self._leases.get(resource)
        if current is None or current.token != token or current.is_expired(now):
            raise StaleTokenError(f"token {token} is not active for resource {resource!r}")
        return current
