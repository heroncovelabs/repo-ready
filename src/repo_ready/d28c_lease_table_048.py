"""Deterministic in-memory worker lease table (variant d28c-048).

Workers obtain time-bounded leases on named resources. Each grant carries a
monotonically increasing fencing token; renewals and releases must present the
current token, so a worker holding a stale token is rejected. Time is an
explicit integer supplied by the caller, which keeps behaviour deterministic.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "LeaseError",
    "LeaseHeldError",
    "LeaseExpiredError",
    "StaleTokenError",
    "LeaseGrant",
    "LeaseTable",
]


class LeaseError(Exception):
    """Base class for lease table failures."""


class LeaseHeldError(LeaseError):
    """The resource is held by an unexpired lease."""


class LeaseExpiredError(LeaseError):
    """The lease exists but has expired at the supplied time."""


class StaleTokenError(LeaseError):
    """The presented fencing token or holder does not match the current lease."""


def _check_name(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _check_int(value: object, field: str, *, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True, order=True)
class LeaseGrant:
    """An immutable record of a lease on ``resource`` held by ``worker``."""

    resource: str
    worker: str
    token: int
    issued_at: int
    expires_at: int

    def __post_init__(self) -> None:
        _check_name(self.resource, "resource")
        _check_name(self.worker, "worker")
        _check_int(self.token, "token", minimum=1)
        _check_int(self.issued_at, "issued_at", minimum=0)
        _check_int(self.expires_at, "expires_at", minimum=0)
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be greater than issued_at")

    def is_active(self, now: int) -> bool:
        """Return True while ``now`` is strictly before ``expires_at``."""
        _check_int(now, "now", minimum=0)
        return now < self.expires_at


class LeaseTable:
    """Tracks at most one active lease per resource.

    Fencing tokens are issued from a single counter that only increases, so a
    token never repeats for the life of the table.
    """

    def __init__(self, ttl: int = 30) -> None:
        self._ttl = _check_int(ttl, "ttl", minimum=1)
        self._leases: dict[str, LeaseGrant] = {}
        self._next_token = 1

    @property
    def ttl(self) -> int:
        return self._ttl

    def __len__(self) -> int:
        return len(self._leases)

    def grant(self, resource: str, worker: str, now: int) -> LeaseGrant:
        """Grant a new lease on ``resource`` to ``worker``.

        Raises ``LeaseHeldError`` if an unexpired lease already exists.
        An expired lease is replaced and its token is never reused.
        """
        _check_name(resource, "resource")
        _check_name(worker, "worker")
        _check_int(now, "now", minimum=0)
        current = self._leases.get(resource)
        if current is not None and current.is_active(now):
            raise LeaseHeldError(
                f"resource {resource!r} is held by {current.worker!r} until {current.expires_at}"
            )
        lease = LeaseGrant(
            resource=resource,
            worker=worker,
            token=self._next_token,
            issued_at=now,
            expires_at=now + self._ttl,
        )
        self._next_token += 1
        self._leases[resource] = lease
        return lease

    def _current_active(self, resource: str, worker: str, token: int, now: int) -> LeaseGrant:
        _check_name(resource, "resource")
        _check_name(worker, "worker")
        _check_int(token, "token", minimum=1)
        _check_int(now, "now", minimum=0)
        current = self._leases.get(resource)
        if current is None or current.worker != worker or current.token != token:
            raise StaleTokenError(
                f"token {token} for {resource!r} held by {worker!r} is not current"
            )
        if not current.is_active(now):
            raise LeaseExpiredError(f"lease on {resource!r} expired at {current.expires_at}")
        return current

    def renew(self, resource: str, worker: str, token: int, now: int) -> LeaseGrant:
        """Extend the lease for ``ttl`` from ``now``, keeping the same token."""
        current = self._current_active(resource, worker, token, now)
        renewed = LeaseGrant(
            resource=current.resource,
            worker=current.worker,
            token=current.token,
            issued_at=now,
            expires_at=now + self._ttl,
        )
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, worker: str, token: int, now: int) -> LeaseGrant:
        """Release an active lease held with the current token."""
        current = self._current_active(resource, worker, token, now)
        del self._leases[resource]
        return current

    def check(self, resource: str, token: int, now: int) -> LeaseGrant:
        """Fencing check: return the active lease if ``token`` is current.

        Raises ``StaleTokenError`` for a token that is not the current one and
        ``LeaseExpiredError`` if the current lease has expired.
        """
        _check_name(resource, "resource")
        _check_int(token, "token", minimum=1)
        _check_int(now, "now", minimum=0)
        current = self._leases.get(resource)
        if current is None or current.token != token:
            raise StaleTokenError(f"token {token} is not current for {resource!r}")
        if not current.is_active(now):
            raise LeaseExpiredError(f"lease on {resource!r} expired at {current.expires_at}")
        return current

    def sweep(self, now: int) -> tuple[LeaseGrant, ...]:
        """Remove leases that have expired at ``now``.

        Returns the removed grants ordered by ``(expires_at, resource)``.
        """
        _check_int(now, "now", minimum=0)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(now)),
            key=lambda lease: (lease.expires_at, lease.resource),
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: int) -> tuple[LeaseGrant, ...]:
        """Return unexpired leases at ``now`` ordered by resource name."""
        _check_int(now, "now", minimum=0)
        return tuple(
            sorted(
                (lease for lease in self._leases.values() if lease.is_active(now)),
                key=lambda lease: lease.resource,
            )
        )
