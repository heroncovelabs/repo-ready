"""Deterministic in-memory worker lease table (variant d28c-158).

A ``LeaseTable`` hands out exclusive, time-limited leases on named resources.
Every grant carries a fencing token from a strictly increasing counter, so a
worker that kept using a lease after it expired (or was superseded) presents
an old token and is rejected by ``validate``/``renew``.

Time is supplied by the caller as an integer tick; the table never reads a
clock, so identical call sequences always produce identical results.

Public API:

- ``Lease``: frozen record of one grant.
- ``LeaseTable``: ``grant``, ``renew``, ``release``, ``validate``, ``get``,
  ``sweep`` and ``active``.
- ``LeaseError`` and its subclasses ``LeaseHeldError``, ``LeaseExpiredError``,
  ``StaleTokenError``, ``LeaseNotFoundError``; all invalid arguments raise
  ``LeaseError`` subclasses of ``ValueError`` or ``TypeError`` as described on
  each method.

Lease semantics: a lease granted at tick ``t`` with ttl ``d`` is active for
ticks ``t <= now < t + d``.  At ``now == t + d`` it has expired.
"""

from __future__ import annotations

from dataclasses import dataclass

VARIANT = "d28c-158"

MAX_TICK = 2**63 - 1
MAX_TTL = 2**63 - 1
MAX_NAME_LENGTH = 1024


class LeaseError(Exception):
    """Base class for lease table failures."""


class LeaseHeldError(LeaseError):
    """The resource is held by a lease that has not expired."""


class LeaseExpiredError(LeaseError):
    """The lease exists but its time-to-live has run out."""


class StaleTokenError(LeaseError):
    """The presented token does not match the current lease on the resource."""


class LeaseNotFoundError(LeaseError):
    """No lease is recorded for the resource."""


@dataclass(frozen=True)
class Lease:
    """One grant of a resource to a worker."""

    resource: str
    worker: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        """Return True when the lease covers tick ``now``."""
        return self.granted_at <= now < self.expires_at


def _check_name(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must not be empty or whitespace")
    if len(value) > MAX_NAME_LENGTH:
        raise ValueError(f"{field} must be at most {MAX_NAME_LENGTH} characters")
    return value


def _check_int(value: object, field: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if not low <= value <= high:
        raise ValueError(f"{field} must be between {low} and {high}, got {value}")
    return value


def _check_tick(value: object, field: str) -> int:
    return _check_int(value, field, 0, MAX_TICK)


def _check_ttl(value: object) -> int:
    return _check_int(value, "ttl", 1, MAX_TTL)


def _check_token(value: object) -> int:
    return _check_int(value, "token", 1, MAX_TICK)


class LeaseTable:
    """Exclusive leases keyed by resource name, with fencing tokens.

    Tokens start at 1 and increase by one for every successful grant, so a
    token is never reused within one table.  ``expires_at`` is computed as
    ``now + ttl`` and must not exceed ``MAX_TICK``.
    """

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._next_token = 1

    def __len__(self) -> int:
        return len(self._leases)

    def grant(self, resource: str, worker: str, now: int, ttl: int) -> Lease:
        """Grant ``resource`` to ``worker`` for ``ttl`` ticks starting at ``now``.

        Raises ``LeaseHeldError`` if an unexpired lease already covers the
        resource.  An expired lease on the resource is replaced.
        """
        resource = _check_name(resource, "resource")
        worker = _check_name(worker, "worker")
        now = _check_tick(now, "now")
        ttl = _check_ttl(ttl)
        expires_at = now + ttl
        if expires_at > MAX_TICK:
            raise ValueError(f"now + ttl must be at most {MAX_TICK}, got {expires_at}")
        current = self._leases.get(resource)
        if current is not None and current.is_active(now):
            raise LeaseHeldError(
                f"resource {resource!r} is held until tick {current.expires_at}"
            )
        lease = Lease(
            resource=resource,
            worker=worker,
            token=self._next_token,
            granted_at=now,
            expires_at=expires_at,
        )
        self._next_token += 1
        self._leases[resource] = lease
        return lease

    def _current(self, resource: str, token: int, now: int) -> Lease:
        """Return the lease matching ``token`` and ``now`` or raise."""
        lease = self._leases.get(resource)
        if lease is None:
            raise LeaseNotFoundError(f"no lease recorded for resource {resource!r}")
        if token != lease.token:
            raise StaleTokenError(
                f"token {token} is stale for resource {resource!r}"
            )
        if now < lease.granted_at:
            raise ValueError(
                f"now {now} precedes the grant of resource {resource!r} at tick {lease.granted_at}"
            )
        if not lease.is_active(now):
            raise LeaseExpiredError(
                f"lease on resource {resource!r} expired at tick {lease.expires_at}"
            )
        return lease

    def renew(self, resource: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease identified by ``token`` to ``now + ttl``.

        The new expiry replaces the old one; it is not added to it.  Raises
        ``StaleTokenError`` for a superseded token, ``LeaseExpiredError`` if the
        lease already ran out, and ``LeaseNotFoundError`` if nothing is recorded.
        """
        resource = _check_name(resource, "resource")
        token = _check_token(token)
        now = _check_tick(now, "now")
        ttl = _check_ttl(ttl)
        expires_at = now + ttl
        if expires_at > MAX_TICK:
            raise ValueError(f"now + ttl must be at most {MAX_TICK}, got {expires_at}")
        lease = self._current(resource, token, now)
        renewed = Lease(
            resource=lease.resource,
            worker=lease.worker,
            token=lease.token,
            granted_at=lease.granted_at,
            expires_at=expires_at,
        )
        self._leases[resource] = renewed
        return renewed

    def validate(self, resource: str, token: int, now: int) -> Lease:
        """Check that ``token`` still fences ``resource`` at tick ``now``.

        Returns the active lease, or raises ``StaleTokenError``,
        ``LeaseExpiredError`` or ``LeaseNotFoundError``.
        """
        resource = _check_name(resource, "resource")
        token = _check_token(token)
        now = _check_tick(now, "now")
        return self._current(resource, token, now)

    def release(self, resource: str, token: int) -> Lease:
        """Remove the lease identified by ``token`` and return it.

        Only the current token may release; anything else raises
        ``StaleTokenError`` or ``LeaseNotFoundError``.
        """
        resource = _check_name(resource, "resource")
        token = _check_token(token)
        lease = self._leases.get(resource)
        if lease is None:
            raise LeaseNotFoundError(f"no lease recorded for resource {resource!r}")
        if token != lease.token:
            raise StaleTokenError(
                f"token {token} is stale for resource {resource!r}"
            )
        del self._leases[resource]
        return lease

    def get(self, resource: str) -> Lease | None:
        """Return the recorded lease for ``resource`` (active or not), or None."""
        resource = _check_name(resource, "resource")
        return self._leases.get(resource)

    def sweep(self, now: int) -> tuple[Lease, ...]:
        """Remove every lease that has expired by tick ``now``.

        Returns the removed leases sorted by resource name.
        """
        now = _check_tick(now, "now")
        expired = sorted(
            (lease for lease in self._leases.values() if now >= lease.expires_at),
            key=lambda lease: lease.resource,
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: int) -> tuple[Lease, ...]:
        """Return leases covering tick ``now``, sorted by resource name."""
        now = _check_tick(now, "now")
        return tuple(
            sorted(
                (lease for lease in self._leases.values() if lease.is_active(now)),
                key=lambda lease: lease.resource,
            )
        )
