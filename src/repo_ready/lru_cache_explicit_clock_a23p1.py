"""Bounded LRU cache with optional per-entry TTL and an injected clock.

Time comes only from the clock passed to the constructor, which must return
finite, non-decreasing numbers. TTLs use the same unit as the clock. An entry
stored at time ``t`` with a TTL of ``ttl`` is live while ``now < t + ttl``.

Expired entries are removed lazily, when their key is next accessed, so that
``get``, ``put`` and ``delete`` stay O(1). Until then they still occupy a slot
and are subject to normal LRU eviction. ``purge_expired`` removes them all in
O(n). The cache is not thread-safe.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
D = TypeVar("D")


@dataclass(frozen=True)
class _Entry(Generic[V]):
    value: V
    expires_at: float | None

    def expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


def _finite_number(value: object, name: str) -> float:
    """Return *value* unchanged if it is a finite int or float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite")
    return value


class LRUCache(Generic[K, V]):
    """Least-recently-used cache holding at most ``capacity`` entries."""

    def __init__(self, capacity: int, clock: Callable[[], float]) -> None:
        """Create an empty cache.

        Raises:
            TypeError: if *capacity* is not an int or *clock* is not callable.
            ValueError: if *capacity* is less than 1.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(f"capacity must be an int, got {type(capacity).__name__}")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._capacity = capacity
        self._clock = clock
        self._last_now: float | None = None
        # Ordered from least to most recently used.
        self._entries: OrderedDict[K, _Entry[V]] = OrderedDict()

    @property
    def capacity(self) -> int:
        """Maximum number of stored entries."""
        return self._capacity

    def __len__(self) -> int:
        """Number of stored entries, including expired ones not yet removed."""
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        """Whether *key* is live. Does not change its recency."""
        return self._live_entry(key) is not None

    def get(self, key: K, default: D | None = None) -> V | D | None:
        """Return the live value for *key* and mark it most recently used.

        Return *default* if the key is missing or expired.
        """
        entry = self._live_entry(key)
        if entry is None:
            return default
        self._entries.move_to_end(key)
        return entry.value

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        """Store *value* under *key* as the most recently used entry.

        Replacing a key also replaces its TTL; ``ttl=None`` means no expiry.
        Adding a new key to a full cache evicts the least recently used entry.

        Raises:
            TypeError: if *key* is unhashable, or *ttl* or the clock reading is
                not a number.
            ValueError: if *ttl* is not finite and positive, or the clock
                reading is not finite or has gone backwards.
        """
        hash(key)
        if ttl is not None and _finite_number(ttl, "ttl") <= 0:
            raise ValueError("ttl must be positive")
        now = self._now()
        entry = _Entry(value, None if ttl is None else now + ttl)
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)
        self._entries[key] = entry

    def delete(self, key: K) -> bool:
        """Remove *key*; return True only if it was present and live."""
        if self._live_entry(key) is None:
            return False
        del self._entries[key]
        return True

    def purge_expired(self) -> int:
        """Remove every expired entry in O(n) and return how many were removed."""
        now = self._now()
        expired = [key for key, entry in self._entries.items() if entry.expired(now)]
        for key in expired:
            del self._entries[key]
        return len(expired)

    def _now(self) -> float:
        now = _finite_number(self._clock(), "clock reading")
        if self._last_now is not None and now < self._last_now:
            raise ValueError(f"clock went backwards: {now} < {self._last_now}")
        self._last_now = now
        return now

    def _live_entry(self, key: object) -> _Entry[V] | None:
        """Return the live entry for *key*, dropping it if it has expired."""
        hash(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is not None and entry.expired(now):
            del self._entries[key]
            return None
        return entry
