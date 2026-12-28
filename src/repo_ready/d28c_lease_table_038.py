"""Deterministic in-memory worker lease table (variant d28c-038).

Time is always passed in explicitly (``now``), so behaviour is reproducible.
A lease is active while ``now < expires_at``.  Every grant for a resource gets
a strictly increasing fencing token (never reused, even after expiry or
release), so writes carrying a stale token can be rejected with
``is_token_current``.  Invalid input raises ``LeaseError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_TTL_S = 86400


class LeaseError(ValueError):
    """Raised for invalid input or a refused lease operation."""


@dataclass(frozen=True)
class Lease:
    resource: str
    holder: str
    token: int
    granted_at: float
    expires_at: float


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise LeaseError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LeaseError(f"{label} must be a number")
    if not math.isfinite(value):
        raise LeaseError(f"{label} must be finite")
    return value


def _now(value: object) -> float:
    if _number(value, "now") < 0:
        raise LeaseError("now must be >= 0")
    return value  # type: ignore[return-value]


def _ttl(value: object) -> float:
    ttl = _number(value, "ttl")
    if ttl <= 0:
        raise LeaseError("ttl must be > 0")
    if ttl > MAX_TTL_S:
        raise LeaseError(f"ttl must be <= {MAX_TTL_S}")
    return ttl


def _token(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise LeaseError("token must be a positive integer")
    return value


class LeaseTable:
    """Grants, renews, releases and sweeps leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token: dict[str, int] = {}

    def grant(self, resource: str, holder: str, now: float, ttl: float) -> Lease:
        """Grant a new lease; refused while another lease is still active."""
        resource = _name(resource, "resource")
        holder = _name(holder, "holder")
        now = _now(now)
        ttl = _ttl(ttl)
        current = self._leases.get(resource)
        if current is not None and now < current.expires_at:
            raise LeaseError(f"resource {resource!r} is already leased")
        token = self._last_token.get(resource, 0) + 1
        lease = Lease(resource, holder, token, now, now + ttl)
        self._last_token[resource] = token
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, holder: str, token: int, now: float, ttl: float) -> Lease:
        """Extend an active lease to ``now + ttl``; the token is unchanged."""
        resource = _name(resource, "resource")
        holder = _name(holder, "holder")
        token = _token(token)
        now = _now(now)
        ttl = _ttl(ttl)
        current = self._leases.get(resource)
        if current is None or now >= current.expires_at:
            raise LeaseError(f"no active lease for resource {resource!r}")
        if current.holder != holder or current.token != token:
            raise LeaseError(f"stale or mismatched lease for resource {resource!r}")
        lease = Lease(resource, holder, token, current.granted_at, now + ttl)
        self._leases[resource] = lease
        return lease

    def release(self, resource: str, holder: str, token: int) -> bool:
        """Remove a matching lease; returns False if nothing matched."""
        resource = _name(resource, "resource")
        holder = _name(holder, "holder")
        token = _token(token)
        current = self._leases.get(resource)
        if current is None or current.holder != holder or current.token != token:
            return False
        del self._leases[resource]
        return True

    def sweep(self, now: float) -> tuple[Lease, ...]:
        """Remove and return expired leases, sorted by resource name."""
        now = _now(now)
        expired = sorted(
            (l for l in self._leases.values() if now >= l.expires_at),
            key=lambda l: l.resource,
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def is_token_current(self, resource: str, token: int, now: float) -> bool:
        """True only if ``token`` belongs to the active lease on ``resource``."""
        resource = _name(resource, "resource")
        token = _token(token)
        now = _now(now)
        current = self._leases.get(resource)
        return current is not None and current.token == token and now < current.expires_at

    def get(self, resource: str, now: float) -> Lease | None:
        """Return the active lease for ``resource`` or None."""
        resource = _name(resource, "resource")
        now = _now(now)
        current = self._leases.get(resource)
        if current is None or now >= current.expires_at:
            return None
        return current

    def active(self, now: float) -> tuple[Lease, ...]:
        """Active leases sorted by resource name."""
        now = _now(now)
        return tuple(
            l for _, l in sorted(self._leases.items()) if now < l.expires_at
        )
