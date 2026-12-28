"""Deterministic in-memory worker lease table with stale-token fencing (d28c-088).

A :class:`LeaseTable` grants exclusive, time-limited leases on named resources
to named workers.  Time is an integer tick supplied by the caller, so behavior
never depends on the wall clock.  Every grant on a resource receives a fencing
token that is strictly larger than any token issued for that resource before;
renewals and releases must present the current token, and a downstream writer
can use :meth:`LeaseTable.accept_fence` to reject writes carrying a token older
than one it has already accepted.

A lease is active while ``now < expires_at``; at ``now == expires_at`` it is
already expired.  All public methods validate their arguments and raise
:class:`LeaseError` (a ``ValueError``) on wrong types, wrong values, or
out-of-range numbers.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "MAX_TICK",
    "MAX_TTL",
    "Lease",
    "LeaseError",
    "LeaseTable",
]

MAX_TICK = 2**63 - 1
"""Largest accepted tick value (``now`` / expiry)."""

MAX_TTL = 2**62
"""Largest accepted lease duration in ticks."""


class LeaseError(ValueError):
    """Raised for invalid arguments and rejected lease operations."""


@dataclass(frozen=True)
class Lease:
    """An immutable lease record.

    ``token`` is the fencing token; ``expires_at`` is the first tick at which
    the lease is no longer active.
    """

    resource: str
    worker: str
    token: int
    expires_at: int


def _check_name(value: object, field: str) -> str:
    if type(value) is not str:
        raise LeaseError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise LeaseError(f"{field} must be a non-empty string")
    return value


def _check_tick(value: object, field: str) -> int:
    if type(value) is not int:
        raise LeaseError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0 or value > MAX_TICK:
        raise LeaseError(f"{field} must be between 0 and {MAX_TICK}, got {value}")
    return value


def _check_ttl(value: object) -> int:
    if type(value) is not int:
        raise LeaseError(f"ttl must be an int, got {type(value).__name__}")
    if value < 1 or value > MAX_TTL:
        raise LeaseError(f"ttl must be between 1 and {MAX_TTL}, got {value}")
    return value


def _check_token(value: object) -> int:
    if type(value) is not int:
        raise LeaseError(f"token must be an int, got {type(value).__name__}")
    if value < 1:
        raise LeaseError(f"token must be at least 1, got {value}")
    return value


def _expiry(now: int, ttl: int, field: str = "now + ttl") -> int:
    expires_at = now + ttl
    if expires_at > MAX_TICK:
        raise LeaseError(f"{field} exceeds {MAX_TICK}")
    return expires_at


class LeaseTable:
    """Mutable table of leases keyed by resource name.

    At most one unexpired lease exists per resource.  Expired leases are
    treated as absent by every query, and :meth:`sweep` removes them.
    """

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token: dict[str, int] = {}
        self._fence: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._leases)

    def grant(self, resource: str, worker: str, now: int, ttl: int) -> Lease:
        """Grant a lease on ``resource`` to ``worker`` for ``ttl`` ticks.

        Raises :class:`LeaseError` if the resource is held by an unexpired lease.
        """
        resource = _check_name(resource, "resource")
        worker = _check_name(worker, "worker")
        now = _check_tick(now, "now")
        ttl = _check_ttl(ttl)
        current = self.get(resource, now)
        if current is not None:
            raise LeaseError(
                f"resource {resource!r} is held by {current.worker!r} "
                f"until tick {current.expires_at}"
            )
        token = self._last_token.get(resource, 0) + 1
        lease = Lease(resource, worker, token, _expiry(now, ttl))
        self._last_token[resource] = token
        self._leases[resource] = lease
        return lease

    def renew(self, resource: str, worker: str, token: int, now: int, ttl: int) -> Lease:
        """Extend the active lease on ``resource`` from ``now`` for ``ttl`` ticks.

        The caller must present the current holder and token.  A stale token,
        a different worker, or an already expired lease raises :class:`LeaseError`.
        """
        resource = _check_name(resource, "resource")
        worker = _check_name(worker, "worker")
        token = _check_token(token)
        now = _check_tick(now, "now")
        ttl = _check_ttl(ttl)
        current = self.get(resource, now)
        if current is None:
            raise LeaseError(f"no active lease on {resource!r} at tick {now}")
        if current.worker != worker or current.token != token:
            raise LeaseError(f"stale or foreign lease on {resource!r}")
        renewed = Lease(resource, worker, token, _expiry(now, ttl))
        self._leases[resource] = renewed
        return renewed

    def release(self, resource: str, worker: str, token: int, now: int) -> bool:
        """Release the active lease if it matches ``worker`` and ``token``.

        Returns ``True`` when a lease was removed.  Returns ``False`` when no
        active lease matches; stale or foreign releases never remove a lease.
        """
        resource = _check_name(resource, "resource")
        worker = _check_name(worker, "worker")
        token = _check_token(token)
        now = _check_tick(now, "now")
        current = self.get(resource, now)
        if current is None or current.worker != worker or current.token != token:
            return False
        del self._leases[resource]
        return True

    def get(self, resource: str, now: int) -> Lease | None:
        """Return the lease active on ``resource`` at tick ``now``, if any."""
        resource = _check_name(resource, "resource")
        now = _check_tick(now, "now")
        lease = self._leases.get(resource)
        if lease is None or lease.expires_at <= now:
            return None
        return lease

    def active(self, now: int) -> list[Lease]:
        """Return all leases active at ``now``, sorted by resource name."""
        now = _check_tick(now, "now")
        return [
            self._leases[name]
            for name in sorted(self._leases)
            if self._leases[name].expires_at > now
        ]

    def sweep(self, now: int) -> list[Lease]:
        """Remove expired leases and return them sorted by ``(expires_at, resource)``."""
        now = _check_tick(now, "now")
        expired = [lease for lease in self._leases.values() if lease.expires_at <= now]
        for lease in expired:
            del self._leases[lease.resource]
        return sorted(expired, key=lambda lease: (lease.expires_at, lease.resource))

    def accept_fence(self, resource: str, token: int) -> bool:
        """Accept a write carrying ``token`` for ``resource`` unless it is stale.

        Returns ``True`` and records the token when it is at least as large as
        every token previously accepted for the resource; returns ``False``
        for an older (stale) token, which must not be applied.
        """
        resource = _check_name(resource, "resource")
        token = _check_token(token)
        highest = self._fence.get(resource, 0)
        if token < highest:
            return False
        self._fence[resource] = token
        return True
