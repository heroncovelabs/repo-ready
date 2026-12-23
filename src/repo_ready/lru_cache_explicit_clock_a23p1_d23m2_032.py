"""Bounded LRU cache with optional per-entry TTL driven by an injected clock.

Every operation is O(1): entries live in an :class:`collections.OrderedDict`
ordered from least to most recently used. Time is never read from the system;
the cache calls the injected ``clock`` (any zero-argument callable returning a
finite number of seconds) and rejects readings that go backwards, so behaviour
is fully deterministic under a fake clock.

An entry stored with a TTL of ``t`` seconds at time ``now`` expires at
``now + t``: it is live while ``clock() < now + t`` and treated as absent from
that instant on. Expired entries are dropped lazily when touched, or eagerly via
:meth:`LRUCache.purge_expired`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Final, Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
D = TypeVar("D")

Clock = Callable[[], float]


class _UseDefault:
    """Sentinel type meaning "use the cache's ``default_ttl``"."""

    def __repr__(self) -> str:
        return "USE_DEFAULT_TTL"


USE_DEFAULT_TTL: Final = _UseDefault()


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_ttl(ttl: object, name: str) -> float | None:
    if ttl is None:
        return None
    if not _is_number(ttl):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:  # type: ignore[arg-type]
        raise ValueError(f"{name} must be a finite number > 0, got {ttl!r}")
    return float(ttl)  # type: ignore[arg-type]


class LRUCache(Generic[K, V]):
    """Fixed-capacity least-recently-used cache with optional expiry."""

    def __init__(self, capacity: int, clock: Clock, default_ttl: float | None = None) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool):
            raise TypeError(f"capacity must be an int, got {type(capacity).__name__}")
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if not callable(clock):
            raise TypeError("clock must be a zero-argument callable")
        self._capacity = capacity
        self._clock = clock
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._last_now = -math.inf
        # key -> (value, expires_at); expires_at is None for entries that never expire.
        self._entries: OrderedDict[K, tuple[V, float | None]] = OrderedDict()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def _now(self) -> float:
        now = self._clock()
        if not _is_number(now) or not math.isfinite(now):
            raise ValueError(f"clock must return a finite number, got {now!r}")
        if now < self._last_now:
            raise ValueError(f"clock went backwards: {now!r} < {self._last_now!r}")
        self._last_now = now
        return float(now)

    def _live_entry(self, key: K, now: float) -> tuple[V, float | None] | None:
        """Return the entry for ``key``, dropping it first if it has expired."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at = entry[1]
        if expires_at is not None and now >= expires_at:
            del self._entries[key]
            return None
        return entry

    def put(self, key: K, value: V, ttl: float | None | _UseDefault = USE_DEFAULT_TTL) -> None:
        """Store ``value`` as the most recently used entry for ``key``.

        ``ttl`` defaults to the cache's ``default_ttl``; pass ``None`` to store an
        entry that never expires. When a new key is added to a full cache, the
        least recently used entry is evicted.
        """
        effective_ttl = self._default_ttl if isinstance(ttl, _UseDefault) else _validate_ttl(ttl, "ttl")
        now = self._now()
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def get(self, key: K, default: D | None = None) -> V | D | None:
        """Return the live value for ``key`` and mark it most recently used."""
        entry = self._live_entry(key, self._now())
        if entry is None:
            return default
        self._entries.move_to_end(key)
        return entry[0]

    def peek(self, key: K, default: D | None = None) -> V | D | None:
        """Return the live value for ``key`` without changing recency."""
        entry = self._live_entry(key, self._now())
        return default if entry is None else entry[0]

    def remaining_ttl(self, key: K) -> float | None:
        """Return seconds until ``key`` expires, or ``None`` if it never expires.

        Raises :class:`KeyError` if ``key`` is absent or expired.
        """
        now = self._now()
        entry = self._live_entry(key, now)
        if entry is None:
            raise KeyError(key)
        expires_at = entry[1]
        return None if expires_at is None else expires_at - now

    def delete(self, key: K) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        entry = self._live_entry(key, self._now())
        if entry is None:
            return False
        del self._entries[key]
        return True

    def clear(self) -> None:
        self._entries.clear()

    def purge_expired(self) -> int:
        """Drop every expired entry (O(n)); return how many were removed."""
        now = self._now()
        expired = [k for k, (_, exp) in self._entries.items() if exp is not None and now >= exp]
        for key in expired:
            del self._entries[key]
        return len(expired)

    def keys(self) -> list[K]:
        """Return live keys ordered from least to most recently used."""
        self.purge_expired()
        return list(self._entries)

    def __contains__(self, key: object) -> bool:
        """Report whether ``key`` is live, without changing recency."""
        return self._live_entry(key, self._now()) is not None  # type: ignore[arg-type]

    def __len__(self) -> int:
        """Number of stored entries, including expired ones not yet purged."""
        return len(self._entries)
