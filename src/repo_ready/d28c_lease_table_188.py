"""Deterministic in-memory worker lease table (variant d28c-188).

A :class:`LeaseTable` grants at most one unexpired lease per resource.  Each
grant carries a fencing token drawn from a strictly increasing counter, so a
worker that still holds an older token after its lease expired or was taken
over can be detected and refused by :meth:`LeaseTable.check_token`.

Time is an explicit integer supplied by the caller (for example milliseconds
on any monotonic clock).  The table never reads a clock itself, and the time
passed to each operation must not go backwards, which keeps every result
reproducible.  A lease with ``expires_at`` is live while ``now < expires_at``
and expired once ``now >= expires_at``.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "LeaseError",
    "LeaseGrant",
    "LeaseHeldError",
    "LeaseTable",
    "StaleTokenError",
]

MAX_TIME = 2**63 - 1
MAX_TTL = 2**31 - 1
MAX_TEXT_LENGTH = 256


class LeaseError(Exception):
    """Base class for lease conflicts and stale-token rejections."""


class LeaseHeldError(LeaseError):
    """Raised when a resource already has an unexpired lease."""


class StaleTokenError(LeaseError):
    """Raised when a holder, token or lease is no longer current."""


@dataclass(frozen=True)
class LeaseGrant:
    """An immutable record of one lease."""

    resource: str
    worker_id: str
    token: int
    granted_at: int
    expires_at: int

    def is_expired(self, now: int) -> bool:
        """Return True when the lease is no longer live at ``now``."""
        return now >= self.expires_at


def _check_text(name: str, value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty without surrounding whitespace")
    if len(value) > MAX_TEXT_LENGTH:
        raise ValueError(f"{name} must be at most {MAX_TEXT_LENGTH} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _check_int(name: str, value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


class LeaseTable:
    """In-memory table of leases keyed by resource name.

    ``ttl`` is the lease duration in the caller's time units.  Every mutating
    or querying method takes ``now``; it must be an int in ``[0, MAX_TIME]``
    and must not be smaller than the ``now`` of any earlier call.
    """

    def __init__(self, ttl: int) -> None:
        self._ttl = _check_int("ttl", ttl, 1, MAX_TTL)
        self._leases: dict[str, LeaseGrant] = {}
        self._next_token = 1
        self._last_now = 0

    @property
    def ttl(self) -> int:
        return self._ttl

    def _validate_now(self, now: object) -> int:
        checked = _check_int("now", now, 0, MAX_TIME)
        if checked < self._last_now:
            raise ValueError(f"now must not go backwards (last was {self._last_now}, got {checked})")
        return checked

    def _commit_now(self, now: int) -> None:
        self._last_now = now

    def _expiry(self, t: int) -> int:
        expires = t + self._ttl
        if expires > MAX_TIME:
            raise ValueError("lease would expire after MAX_TIME")
        return expires

    def acquire(self, resource: object, worker_id: object, now: object) -> LeaseGrant:
        """Grant a new lease on ``resource`` unless a live lease already exists."""
        res = _check_text("resource", resource)
        worker = _check_text("worker_id", worker_id)
        t = self._validate_now(now)
        current = self._leases.get(res)
        if current is not None and not current.is_expired(t):
            raise LeaseHeldError(
                f"resource {res!r} is held by {current.worker_id!r} until {current.expires_at}"
            )
        expires = self._expiry(t)
        self._commit_now(t)
        grant = LeaseGrant(res, worker, self._next_token, t, expires)
        self._next_token += 1
        self._leases[res] = grant
        return grant

    def _current(self, res: str, worker: str, token: int, t: int) -> LeaseGrant:
        current = self._leases.get(res)
        if current is None:
            raise StaleTokenError(f"no lease exists for resource {res!r}")
        if current.worker_id != worker or current.token != token:
            raise StaleTokenError(f"token {token} for {res!r} is stale")
        if current.is_expired(t):
            raise StaleTokenError(f"lease on {res!r} expired at {current.expires_at}")
        return current

    def renew(self, resource: object, worker_id: object, token: object, now: object) -> LeaseGrant:
        """Extend a live lease held by ``worker_id`` with the matching ``token``."""
        res = _check_text("resource", resource)
        worker = _check_text("worker_id", worker_id)
        tok = _check_int("token", token, 1, MAX_TIME)
        t = self._validate_now(now)
        current = self._current(res, worker, tok, t)
        expires = self._expiry(t)
        self._commit_now(t)
        grant = LeaseGrant(res, worker, tok, current.granted_at, expires)
        self._leases[res] = grant
        return grant

    def release(self, resource: object, worker_id: object, token: object, now: object) -> LeaseGrant:
        """Drop a live lease early and return the released grant."""
        res = _check_text("resource", resource)
        worker = _check_text("worker_id", worker_id)
        tok = _check_int("token", token, 1, MAX_TIME)
        t = self._validate_now(now)
        current = self._current(res, worker, tok, t)
        self._commit_now(t)
        del self._leases[res]
        return current

    def check_token(self, resource: object, token: object, now: object) -> bool:
        """Return True only if ``token`` is the live fencing token for ``resource``."""
        res = _check_text("resource", resource)
        tok = _check_int("token", token, 1, MAX_TIME)
        t = self._validate_now(now)
        self._commit_now(t)
        current = self._leases.get(res)
        return current is not None and current.token == tok and not current.is_expired(t)

    def sweep(self, now: object) -> tuple[LeaseGrant, ...]:
        """Remove expired leases and return them ordered by resource name."""
        t = self._validate_now(now)
        self._commit_now(t)
        expired = sorted(
            (g for g in self._leases.values() if g.is_expired(t)),
            key=lambda g: g.resource,
        )
        for grant in expired:
            del self._leases[grant.resource]
        return tuple(expired)

    def active(self, now: object) -> tuple[LeaseGrant, ...]:
        """Return live leases at ``now`` ordered by resource name (no mutation)."""
        t = self._validate_now(now)
        self._commit_now(t)
        return tuple(
            sorted(
                (g for g in self._leases.values() if not g.is_expired(t)),
                key=lambda g: g.resource,
            )
        )

    def __len__(self) -> int:
        return len(self._leases)
