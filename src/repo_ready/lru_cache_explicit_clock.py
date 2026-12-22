"""Bounded LRU cache with optional per-entry TTL driven by an injected clock.

:class:`LRUCache` holds at most ``capacity`` entries.  Inserting a new key into
a full cache evicts the least recently used entry.  Every entry may carry a
time-to-live; time is never read from the system but only from the ``clock``
callable passed to the constructor, which must return monotonically
non-decreasing finite numbers.  This makes the cache fully deterministic under
test.

An entry stored at time ``t`` with ``ttl`` expires once the clock reaches
``t + ttl``.  Expired entries are dropped lazily when they are looked up, so
:meth:`LRUCache.get`, :meth:`LRUCache.set`, :meth:`LRUCache.delete` and
membership tests are all O(1).  :meth:`LRUCache.purge_expired` drops every
expired entry eagerly in O(n).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

Clock = Callable[[], float]


class ClockError(RuntimeError):
    """Raised when the injected clock returns an invalid or decreasing value."""


class _UseDefault:
    """Sentinel type meaning "use the cache's ``default_ttl``"."""

    def __repr__(self) -> str:
        return "USE_DEFAULT"


USE_DEFAULT = _UseDefault()


def _validate_ttl(ttl: float | None, name: str) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {ttl!r}")
    return float(ttl)


class LRUCache(Generic[K, V]):
    """O(1) bounded least-recently-used cache with optional per-entry TTL."""

    def __init__(
        self,
        capacity: int,
        clock: Clock,
        default_ttl: float | None = None,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(f"capacity must be an int, got {type(capacity).__name__}")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._capacity = capacity
        self._clock = clock
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._last_now: float | None = None
        # Maps key -> (value, expires_at); ordered from least to most recently used.
        self._entries: OrderedDict[K, tuple[V, float | None]] = OrderedDict()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def __len__(self) -> int:
        """Number of stored entries, including expired ones not yet purged."""
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        """Whether ``key`` holds a live entry; does not change recency."""
        return self._live_entry(key, self._now()) is not None  # type: ignore[arg-type]

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the live value for ``key`` and mark it most recently used."""
        entry = self._live_entry(key, self._now())
        if entry is None:
            return default
        self._entries.move_to_end(key)
        return entry[0]

    def set(self, key: K, value: V, ttl: float | None | _UseDefault = USE_DEFAULT) -> None:
        """Store ``value`` under ``key`` as the most recently used entry.

        ``ttl`` overrides ``default_ttl`` for this entry; ``None`` means the
        entry never expires.  Inserting a new key into a full cache evicts the
        least recently used entry.
        """
        if isinstance(ttl, _UseDefault):
            effective_ttl = self._default_ttl
        else:
            effective_ttl = _validate_ttl(ttl, "ttl")
        now = self._now()
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def delete(self, key: K) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        now = self._now()
        entry = self._entries.pop(key, None)
        return entry is not None and not self._is_expired(entry, now)

    def clear(self) -> None:
        self._entries.clear()

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were dropped."""
        now = self._now()
        expired = [key for key, entry in self._entries.items() if self._is_expired(entry, now)]
        for key in expired:
            del self._entries[key]
        return len(expired)

    def keys(self) -> tuple[K, ...]:
        """Live keys ordered from least to most recently used."""
        now = self._now()
        return tuple(
            key for key, entry in self._entries.items() if not self._is_expired(entry, now)
        )

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise ClockError(f"clock must return a number, got {type(now).__name__}")
        if not math.isfinite(now):
            raise ClockError(f"clock must return a finite number, got {now!r}")
        if self._last_now is not None and now < self._last_now:
            raise ClockError(f"clock went backwards from {self._last_now!r} to {now!r}")
        self._last_now = now
        return now

    @staticmethod
    def _is_expired(entry: tuple[V, float | None], now: float) -> bool:
        expires_at = entry[1]
        return expires_at is not None and now >= expires_at

    def _live_entry(self, key: K, now: float) -> tuple[V, float | None] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._is_expired(entry, now):
            del self._entries[key]
            return None
        return entry
