"""Bounded LRU cache with optional per-entry TTL driven by an injected clock.

- ``put``, ``get``, ``delete`` and membership checks are O(1): entries live in
  an ``OrderedDict`` whose order tracks recency (least recently used first).
- Time comes only from the injected ``clock`` callable, which must be
  monotonic (it may never return a smaller value than a previous call).
  The cache never reads wall-clock time itself, so behaviour is deterministic
  under a fake clock.
- A TTL is given in clock units per entry. An entry with ``ttl`` expires when
  ``clock() >= stored_at + ttl``. Entries without a TTL never expire.
- Expired entries are removed lazily: when they are looked up, deleted, or
  evicted. ``len()`` therefore counts stored entries, including expired ones
  that have not been observed yet.

Invalid input raises ``TypeError`` (wrong type) or ``ValueError`` (out of
range). A clock that goes backwards raises ``RuntimeError``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

Clock = Callable[[], float]


def _check_ttl(ttl: object) -> float:
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError("ttl must be a real number")
    value = float(ttl)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("ttl must be a finite number greater than zero")
    return value


def _is_expired(expires_at: float | None, now: float) -> bool:
    return expires_at is not None and now >= expires_at


class LRUCache(Generic[K, V]):
    """Least-recently-used cache holding at most ``capacity`` entries."""

    def __init__(self, capacity: int, clock: Clock) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an int")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._capacity = capacity
        self._clock = clock
        self._last_now: float | None = None
        self._entries: OrderedDict[K, tuple[V, float | None]] = OrderedDict()

    @property
    def capacity(self) -> int:
        return self._capacity

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise TypeError("clock must return a real number")
        now = float(now)
        if not math.isfinite(now):
            raise ValueError("clock must return a finite number")
        if self._last_now is not None and now < self._last_now:
            raise RuntimeError("clock went backwards; a monotonic clock is required")
        self._last_now = now
        return now

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the value for ``key`` and mark it most recently used.

        Returns ``default`` when the key is missing or has expired. An expired
        entry is removed.
        """
        now = self._now()
        entry = self._entries.get(key)
        if entry is None:
            return default
        value, expires_at = entry
        if _is_expired(expires_at, now):
            del self._entries[key]
            return default
        self._entries.move_to_end(key)
        return value

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        """Store ``value`` under ``key`` as the most recently used entry.

        ``ttl`` of ``None`` means the entry never expires. When the cache is
        full and ``key`` is new, the least recently used entry is evicted.
        """
        now = self._now()
        expires_at = None if ttl is None else now + _check_ttl(ttl)
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def delete(self, key: K) -> bool:
        """Remove ``key``. Return ``True`` if a live entry was removed."""
        now = self._now()
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        _, expires_at = entry
        return not _is_expired(expires_at, now)

    def __contains__(self, key: object) -> bool:
        """Check for a live entry without changing its recency."""
        now = self._now()
        entry = self._entries.get(key)  # type: ignore[call-overload]
        if entry is None:
            return False
        _, expires_at = entry
        if _is_expired(expires_at, now):
            del self._entries[key]  # type: ignore[arg-type]
            return False
        return True

    def __len__(self) -> int:
        return len(self._entries)
