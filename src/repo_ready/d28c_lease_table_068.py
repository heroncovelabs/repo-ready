"""Deterministic in-memory worker lease table (variant d28c-068).

A :class:`LeaseTable` maps a resource name to at most one active
:class:`Lease`.  Time is supplied by the caller as an integer tick, so every
result is reproducible.  A lease is *active* while ``now < expires_at``.

Operations
----------
* :meth:`LeaseTable.grant` gives a free (or expired) resource to an owner and
  issues a fencing token.  Tokens are strictly increasing across the table.
* :meth:`LeaseTable.renew` extends the current holder's lease from ``now``.
  The token is unchanged.  Expired leases cannot be renewed.
* :meth:`LeaseTable.release` drops an active lease held with a matching token.
* :meth:`LeaseTable.sweep` removes expired leases and reports them.
* :meth:`LeaseTable.require_fence` rejects any token that is not the current
  active token for a resource (stale or forged tokens).

Errors
------
Wrong types raise :class:`TypeError`; out-of-range or empty values raise
:class:`ValueError`; state conflicts (resource held, stale token, expired
lease) raise :class:`LeaseError`, a ``ValueError`` subclass.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "Lease",
    "LeaseError",
    "LeaseTable",
]


class LeaseError(ValueError):
    """A lease operation conflicts with the table state."""


@dataclass(frozen=True)
class Lease:
    """One grant of ``resource`` to ``owner`` identified by ``token``."""

    resource: str
    owner: str
    token: int
    granted_at: int
    expires_at: int

    def is_active(self, now: int) -> bool:
        """Return True while ``now`` is strictly before ``expires_at``."""
        return now < self.expires_at


def _check_name(name: object, field: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{field} must be a str, not {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{field} must not be empty or whitespace")
    if name != name.strip():
        raise ValueError(f"{field} must not have leading or trailing whitespace")
    return name


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


class LeaseTable:
    """Mutable table of leases keyed by resource name."""

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        self._last_token = 0

    def __len__(self) -> int:
        return len(self._leases)

    def grant(self, resource: object, owner: object, now: object, ttl: object) -> Lease:
        """Grant ``resource`` to ``owner`` for ``ttl`` ticks starting at ``now``.

        Raises :class:`LeaseError` if another owner holds an active lease.
        Re-granting to the same owner while active is also refused; use
        :meth:`renew` instead.
        """
        res = _check_name(resource, "resource")
        own = _check_name(owner, "owner")
        tick = _check_int(now, "now", 0)
        duration = _check_int(ttl, "ttl", 1)
        current = self._leases.get(res)
        if current is not None and current.is_active(tick):
            raise LeaseError(f"resource {res!r} is held by {current.owner!r}")
        self._last_token += 1
        lease = Lease(
            resource=res,
            owner=own,
            token=self._last_token,
            granted_at=tick,
            expires_at=tick + duration,
        )
        self._leases[res] = lease
        return lease

    def renew(self, resource: object, owner: object, token: object, now: object, ttl: object) -> Lease:
        """Extend the active lease to ``now + ttl``; the token is kept.

        Raises :class:`LeaseError` if the lease is missing, expired, or held by
        another owner or under another token.
        """
        res = _check_name(resource, "resource")
        own = _check_name(owner, "owner")
        fence = _check_int(token, "token", 1)
        tick = _check_int(now, "now", 0)
        duration = _check_int(ttl, "ttl", 1)
        lease = self._require_held(res, own, fence, tick)
        renewed = Lease(
            resource=res,
            owner=own,
            token=fence,
            granted_at=tick,
            expires_at=tick + duration,
        )
        self._leases[res] = renewed
        return renewed

    def release(self, resource: object, owner: object, token: object, now: object) -> Lease:
        """Drop the active lease held by ``owner`` under ``token`` and return it."""
        res = _check_name(resource, "resource")
        own = _check_name(owner, "owner")
        fence = _check_int(token, "token", 1)
        tick = _check_int(now, "now", 0)
        lease = self._require_held(res, own, fence, tick)
        del self._leases[res]
        return lease

    def sweep(self, now: object) -> tuple[Lease, ...]:
        """Remove every lease expired at ``now``; return them sorted by resource."""
        tick = _check_int(now, "now", 0)
        expired = sorted(
            (lease for lease in self._leases.values() if not lease.is_active(tick)),
            key=lambda lease: lease.resource,
        )
        for lease in expired:
            del self._leases[lease.resource]
        return tuple(expired)

    def active(self, now: object) -> tuple[Lease, ...]:
        """Return leases active at ``now``, sorted by resource name."""
        tick = _check_int(now, "now", 0)
        return tuple(
            sorted(
                (lease for lease in self._leases.values() if lease.is_active(tick)),
                key=lambda lease: lease.resource,
            )
        )

    def require_fence(self, resource: object, token: object, now: object) -> Lease:
        """Return the active lease for ``resource`` if ``token`` is its current token.

        Raises :class:`LeaseError` for a missing, expired, or stale token.
        """
        res = _check_name(resource, "resource")
        fence = _check_int(token, "token", 1)
        tick = _check_int(now, "now", 0)
        lease = self._leases.get(res)
        if lease is None or not lease.is_active(tick):
            raise LeaseError(f"no active lease on {res!r}")
        if lease.token != fence:
            raise LeaseError(f"stale token {fence} for {res!r}; current is {lease.token}")
        return lease

    def _require_held(self, resource: str, owner: str, token: int, now: int) -> Lease:
        lease = self._leases.get(resource)
        if lease is None:
            raise LeaseError(f"no lease on {resource!r}")
        if not lease.is_active(now):
            raise LeaseError(f"lease on {resource!r} expired at {lease.expires_at}")
        if lease.owner != owner:
            raise LeaseError(f"resource {resource!r} is held by {lease.owner!r}, not {owner!r}")
        if lease.token != token:
            raise LeaseError(f"stale token {token} for {resource!r}; current is {lease.token}")
        return lease
