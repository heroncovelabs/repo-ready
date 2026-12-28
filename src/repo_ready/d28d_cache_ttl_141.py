"""In-memory LRU cache with per-entry TTL, injectable clock and counters.

``TTLLRUCache`` keeps at most ``max_size`` entries.  When a new key does not
fit, the least recently used entry is evicted.  Each entry may also carry a
time-to-live (``ttl``); an entry whose age reaches the TTL is treated as
absent and removed the next time it is looked up or purged.

Time comes from an injected ``clock`` callable (``ManualClock`` is provided
for deterministic tests), so behaviour never depends on wall-clock time.
Hits, misses, evictions and expirations are counted and exposed through
``TTLLRUCache.stats()`` as an immutable ``CacheStats``.

Only the standard library is used.  Invalid arguments raise ``TypeError`` when
the type is wrong and ``ValueError`` when the value is out of range.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "ManualClock",
    "TTLLRUCache",
]

_MISSING = object()


def _check_number(value: object, name: str) -> float | int:
    """Return ``value`` if it is a finite int or float (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _check_key(key: object) -> Hashable:
    """Return ``key`` if it is hashable, otherwise raise ``TypeError``."""
    try:
        hash(key)
    except TypeError:
        raise TypeError(f"cache key must be hashable, not {type(key).__name__}") from None
    return key  # type: ignore[return-value]


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters and occupancy."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int


class ManualClock:
    """Deterministic clock whose time only moves when ``advance`` is called."""

    def __init__(self, start: float | int = 0) -> None:
        self._now: float | int = _check_number(start, "start")

    def __call__(self) -> float | int:
        return self._now

    def advance(self, seconds: float | int) -> None:
        """Move the clock forward by ``seconds`` (must not be negative)."""
        _check_number(seconds, "seconds")
        if seconds < 0:
            raise ValueError("seconds must not be negative")
        self._now = _check_number(self._now + seconds, "clock value")


class TTLLRUCache:
    """Bounded LRU cache whose entries may expire after ``ttl`` time units.

    * ``max_size`` -- positive int, maximum number of live entries.
    * ``ttl`` -- ``None`` for no expiry, otherwise a positive finite number.
      An entry stored at time ``t0`` is expired at ``now >= t0 + ttl``.
    * ``clock`` -- zero-argument callable returning a finite number; defaults
      to a ``ManualClock`` starting at 0.
    """

    def __init__(
        self,
        max_size: int,
        ttl: float | int | None = None,
        clock: Callable[[], float | int] | None = None,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise TypeError(f"max_size must be an int, not {type(max_size).__name__}")
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        if ttl is not None:
            _check_number(ttl, "ttl")
            if ttl <= 0:
                raise ValueError("ttl must be positive")
        if clock is None:
            clock = ManualClock()
        elif not callable(clock):
            raise TypeError("clock must be callable")

        self._max_size = max_size
        self._ttl = ttl
        self._clock = clock
        # key -> (value, expires_at or None); ordered least -> most recently used.
        self._entries: OrderedDict[Hashable, tuple[Any, float | int | None]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def ttl(self) -> float | int | None:
        return self._ttl

    def _now(self) -> float | int:
        return _check_number(self._clock(), "clock value")

    def _is_expired(self, expires_at: float | int | None, now: float | int) -> bool:
        return expires_at is not None and now >= expires_at

    def _purge(self, now: float | int) -> None:
        """Drop every expired entry, counting each as an expiration."""
        for key in [k for k, (_, exp) in self._entries.items() if self._is_expired(exp, now)]:
            del self._entries[key]
            self._expirations += 1

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` (marking it most recently used).

        Returns ``default`` and counts a miss when the key is absent or expired.
        """
        _check_key(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return default
        value, expires_at = entry
        if self._is_expired(expires_at, now):
            del self._entries[key]
            self._expirations += 1
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return value

    def put(self, key: Hashable, value: Any) -> None:
        """Store ``value`` under ``key``, evicting the LRU entry if full.

        Re-putting an existing key replaces its value and restarts its TTL.
        """
        _check_key(key)
        now = self._now()
        expires_at = None if self._ttl is None else now + self._ttl
        if key in self._entries:
            self._entries.move_to_end(key)
            self._entries[key] = (value, expires_at)
            return
        self._purge(now)
        while len(self._entries) >= self._max_size:
            self._entries.popitem(last=False)
            self._evictions += 1
        self._entries[key] = (value, expires_at)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key`` if live or stored; return whether it was present."""
        _check_key(key)
        return self._entries.pop(key, _MISSING) is not _MISSING

    def __contains__(self, key: object) -> bool:
        """Membership test without touching recency or counters."""
        _check_key(key)
        entry = self._entries.get(key)  # type: ignore[arg-type]
        if entry is None:
            return False
        return not self._is_expired(entry[1], self._now())

    def __len__(self) -> int:
        """Number of stored entries, including expired ones not yet purged."""
        return len(self._entries)

    def purge_expired(self) -> int:
        """Remove all expired entries now; return how many were removed."""
        before = self._expirations
        self._purge(self._now())
        return self._expirations - before

    def keys(self) -> list[Hashable]:
        """Live keys ordered from least to most recently used."""
        now = self._now()
        return [k for k, (_, exp) in self._entries.items() if not self._is_expired(exp, now)]

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self.keys())

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def reset_stats(self) -> None:
        """Zero the hit, miss, eviction and expiration counters."""
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def stats(self) -> CacheStats:
        """Return a snapshot of counters and current occupancy."""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self._entries),
            max_size=self._max_size,
        )
