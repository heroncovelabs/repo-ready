"""Bounded LRU cache with optional per-entry TTL driven by an injected clock.

The cache never reads wall-clock time itself: every time-dependent decision
uses the ``clock`` callable supplied at construction, which must return
non-decreasing real numbers (e.g. ``time.monotonic`` or a fake test clock).

``get``, ``put``, ``delete`` and membership tests run in O(1) time. Expired
entries are dropped lazily when touched; ``purge_expired`` removes all of them
in a single O(n) pass.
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

Clock = Callable[[], float]


class ClockError(ValueError):
    """Raised when the injected clock returns an invalid or decreasing value."""


@dataclass(frozen=True)
class _Entry(Generic[V]):
    value: V
    expires_at: float | None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_ttl(ttl: object, name: str) -> float | None:
    if ttl is None:
        return None
    if not _is_real(ttl):
        raise TypeError(f"{name} must be a real number or None, got {type(ttl).__name__}")
    ttl_value = float(ttl)  # type: ignore[arg-type]
    if not math.isfinite(ttl_value) or ttl_value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {ttl!r}")
    return ttl_value


class LRUCache(Generic[K, V]):
    """Least-recently-used cache holding at most ``capacity`` entries.

    Each entry may expire ``ttl`` clock units after it was last written. An
    entry is considered expired once ``clock() >= written_at + ttl``.
    """

    def __init__(self, capacity: int, clock: Clock, default_ttl: float | None = None) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool):
            raise TypeError(f"capacity must be an int, got {type(capacity).__name__}")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._capacity = capacity
        self._clock = clock
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._entries: OrderedDict[K, _Entry[V]] = OrderedDict()
        self._last_now: float | None = None

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def _now(self) -> float:
        raw = self._clock()
        if not _is_real(raw):
            raise ClockError(f"clock must return a real number, got {type(raw).__name__}")
        now = float(raw)
        if not math.isfinite(now):
            raise ClockError(f"clock must return a finite number, got {raw!r}")
        if self._last_now is not None and now < self._last_now:
            raise ClockError(f"clock went backwards: {now!r} < {self._last_now!r}")
        self._last_now = now
        return now

    def _live_entry(self, key: K, now: float) -> _Entry[V] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.is_expired(now):
            del self._entries[key]
            return None
        return entry

    def get(self, key: K, default: D | None = None) -> V | D | None:
        """Return the live value for ``key`` and mark it most recently used."""
        entry = self._live_entry(key, self._now())
        if entry is None:
            return default
        self._entries.move_to_end(key)
        return entry.value

    def peek(self, key: K, default: D | None = None) -> V | D | None:
        """Return the live value for ``key`` without changing its recency."""
        entry = self._live_entry(key, self._now())
        return default if entry is None else entry.value

    def put(self, key: K, value: V, ttl: float | None = None) -> K | None:
        """Insert or replace ``key`` and mark it most recently used.

        ``ttl`` overrides ``default_ttl`` for this entry. Returns the key that
        was evicted to make room, or ``None`` if nothing was evicted.
        """
        ttl_value = _validate_ttl(ttl, "ttl")
        if ttl_value is None:
            ttl_value = self._default_ttl
        now = self._now()
        expires_at = None if ttl_value is None else now + ttl_value

        evicted: K | None = None
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._capacity:
            evicted, _ = self._entries.popitem(last=False)
        self._entries[key] = _Entry(value, expires_at)
        return evicted

    def delete(self, key: K) -> bool:
        """Remove ``key``; return ``True`` if a live entry was removed."""
        entry = self._live_entry(key, self._now())
        if entry is None:
            return False
        del self._entries[key]
        return True

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were removed."""
        now = self._now()
        expired = [key for key, entry in self._entries.items() if entry.is_expired(now)]
        for key in expired:
            del self._entries[key]
        return len(expired)

    def clear(self) -> None:
        self._entries.clear()

    def keys(self) -> list[K]:
        """Return live keys ordered from least to most recently used."""
        self.purge_expired()
        return list(self._entries)

    def __contains__(self, key: object) -> bool:
        try:
            hash(key)
        except TypeError:
            return False
        return self._live_entry(key, self._now()) is not None  # type: ignore[arg-type]

    def __len__(self) -> int:
        """Return the number of stored entries, including not-yet-purged expired ones."""
        return len(self._entries)
