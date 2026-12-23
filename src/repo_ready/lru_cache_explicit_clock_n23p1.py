"""Bounded LRU cache with optional per-entry TTL and an injected clock.

``LRUCache`` keeps at most ``capacity`` entries.  Reads and writes are O(1):
an ``OrderedDict`` keeps entries in recency order, so a hit moves the entry to
the most-recent end and an insert past capacity evicts the least-recent one.

Time is never read from the wall clock.  The caller injects a monotonic
``clock`` callable returning a finite real number; every operation reads it
exactly once.  An entry stored with a TTL of ``t`` seconds at time ``now``
expires at ``now + t`` and is considered expired once ``clock() >= now + t``.
Expired entries are removed lazily when they are touched, or in bulk by
``purge_expired``.

A clock that moves backwards is rejected with ``ValueError`` because it would
make expiry decisions meaningless.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


class LRUCache(Generic[K, V]):
    """Bounded least-recently-used cache with optional TTL per entry.

    Args:
        capacity: Maximum number of entries, an ``int`` of at least 1.
        clock: Zero-argument callable returning the current monotonic time in
            seconds as a finite number.
        default_ttl: TTL in seconds applied by ``put`` when no per-entry ``ttl``
            is given.  ``None`` means entries do not expire by default.

    Raises:
        TypeError: If ``capacity`` is not an int, ``clock`` is not callable, or
            ``default_ttl`` is neither ``None`` nor a real number.
        ValueError: If ``capacity`` is less than 1, or ``default_ttl`` is not
            finite and positive.
    """

    def __init__(
        self,
        capacity: int,
        clock: Callable[[], float],
        default_ttl: float | None = None,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an int")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._capacity = capacity
        self._clock = clock
        self._default_ttl = (
            None if default_ttl is None else self._validate_ttl(default_ttl)
        )
        # key -> (value, expires_at or None)
        self._entries: OrderedDict[K, tuple[V, float | None]] = OrderedDict()
        self._last_now: float | None = None

    @property
    def capacity(self) -> int:
        """Maximum number of entries the cache holds."""
        return self._capacity

    @property
    def default_ttl(self) -> float | None:
        """TTL applied by ``put`` when no per-entry TTL is given."""
        return self._default_ttl

    def __len__(self) -> int:
        """Number of stored entries, including expired ones not yet reaped."""
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        """Return True if ``key`` is stored and not expired.

        Does not change recency order.  Reads the clock once.
        """
        now = self._now()
        entry = self._entries.get(key)  # type: ignore[call-overload]
        if entry is None:
            return False
        return not self._is_expired(entry[1], now)

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the value for ``key`` and mark it most recently used.

        Returns ``default`` if the key is absent or its entry has expired.  An
        expired entry is removed.
        """
        now = self._now()
        entry = self._entries.get(key)
        if entry is None:
            return default
        value, expires_at = entry
        if self._is_expired(expires_at, now):
            del self._entries[key]
            return default
        self._entries.move_to_end(key)
        return value

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        """Store ``value`` under ``key`` as the most recently used entry.

        Args:
            key: Hashable cache key.
            value: Value to store.
            ttl: Per-entry lifetime in seconds, finite and positive.  ``None``
                uses ``default_ttl``.

        Evicts the least recently used entry when a new key would exceed
        ``capacity``.

        Raises:
            TypeError: If ``ttl`` is not ``None`` or a real number, or ``key``
                is not hashable.
            ValueError: If ``ttl`` is not finite and positive.
        """
        if not isinstance(key, Hashable):
            raise TypeError("key must be hashable")
        now = self._now()
        lifetime = self._default_ttl if ttl is None else self._validate_ttl(ttl)
        expires_at = None if lifetime is None else now + lifetime
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def delete(self, key: K) -> bool:
        """Remove ``key``.  Return True if it was stored, else False."""
        return self._entries.pop(key, None) is not None

    def purge_expired(self) -> int:
        """Remove every expired entry and return how many were removed.

        This is O(n) and reads the clock once.
        """
        now = self._now()
        expired = [
            key
            for key, (_, expires_at) in self._entries.items()
            if self._is_expired(expires_at, now)
        ]
        for key in expired:
            del self._entries[key]
        return len(expired)

    def clear(self) -> None:
        """Remove all entries."""
        self._entries.clear()

    def _validate_ttl(self, ttl: object) -> float:
        lifetime = _check_real(ttl, "ttl")
        if lifetime <= 0:
            raise ValueError("ttl must be positive")
        return lifetime

    def _now(self) -> float:
        """Read the injected clock once and enforce that it never goes back."""
        now = _check_real(self._clock(), "clock value")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("clock must not move backwards")
        self._last_now = now
        return now

    @staticmethod
    def _is_expired(expires_at: float | None, now: float) -> bool:
        return expires_at is not None and now >= expires_at
