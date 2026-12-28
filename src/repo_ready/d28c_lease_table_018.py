"""Deterministic in-memory lease table (variant d28c-018).

Supports lease grants, renewals, expiry sweeps and stale-token fencing.
Time is always passed in explicitly (integer seconds), never read from a clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field

VARIANT = "d28c-018"


class LeaseError(ValueError):
    """Raised for invalid input or invalid lease operations."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    token: int
    granted_at: int
    expires_at: int


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise LeaseError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseError(f"{label} must be an integer")
    if value < minimum:
        raise LeaseError(f"{label} must be >= {minimum}")
    return value


@dataclass
class LeaseTable:
    """Lease state. Fencing tokens increase strictly per resource."""

    _leases: dict[str, Lease] = field(default_factory=dict)
    _last_token: dict[str, int] = field(default_factory=dict)

    def grant(self, resource: str, holder: str, now: int, ttl: int) -> Lease:
        """Grant a lease; fails if an unexpired lease exists (expiry is exclusive)."""
        _name(resource, "resource")
        _name(holder, "holder")
        _int(now, "now", 0)
        _int(ttl, "ttl", 1)
        current = self._leases.get(resource)
        if current is not None and now < current.expires_at:
            raise LeaseError(f"resource {resource!r} is already leased")
        token = self._last_token.get(resource, 0) + 1
        lease = Lease(resource, holder, token, now, now + ttl)
        self._last_token[resource] = token
        self._leases[resource] = lease
        return lease

    def check(self, resource: str, token: int, now: int) -> Lease:
        """Fence: return the live lease or raise if token is stale/expired."""
        _name(resource, "resource")
        _int(token, "token", 1)
        _int(now, "now", 0)
        current = self._leases.get(resource)
        if current is None:
            raise LeaseError(f"resource {resource!r} has no lease")
        if token != current.token:
            raise LeaseError(f"stale token {token} for resource {resource!r}")
        if now >= current.expires_at:
            raise LeaseError(f"lease for resource {resource!r} has expired")
        return current

    def renew(self, resource: str, token: int, now: int, ttl: int) -> Lease:
        """Extend a live lease to now + ttl, keeping the same token."""
        _int(ttl, "ttl", 1)
        current = self.check(resource, token, now)
        lease = Lease(resource, current.holder, current.token, current.granted_at, now + ttl)
        self._leases[resource] = lease
        return lease

    def release(self, resource: str, token: int, now: int) -> Lease:
        """Release a live lease."""
        current = self.check(resource, token, now)
        del self._leases[resource]
        return current

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove expired leases; return them sorted by resource."""
        _int(now, "now", 0)
        expired = sorted(
            (l for l in self._leases.values() if now >= l.expires_at),
            key=lambda l: l.resource,
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: int) -> tuple[Lease, ...]:
        """Unexpired leases sorted by resource."""
        _int(now, "now", 0)
        return tuple(
            sorted(
                (l for l in self._leases.values() if now < l.expires_at),
                key=lambda l: l.resource,
            )
        )
