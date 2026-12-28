"""In-memory LRU + TTL cache with injectable clock and hit/miss counters.

Stdlib only. Time is read from an injected zero-argument ``clock`` callable
(default ``time.monotonic``), so tests can drive expiry deterministically.

Keys must be non-empty ``str`` values. Entry expiry is ``now >= expires_at``.
Eviction order is least-recently-used first; ``keys()`` lists entries in that
same order (least recent first), so iteration is deterministic.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "TTLLRUCache",
    "validate_max_size",
    "validate_ttl",
]

Clock = Callable[[], float]


def validate_max_size(value: object) -> int:
    """Return ``value`` if it is an ``int`` >= 1 (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"max_size must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"max_size must be >= 1, got {value}")
    return value


def validate_ttl(value: object) -> float:
    """Return ``value`` as a finite positive float (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"ttl must be a number, got {type(value).__name__}")
    try:
        ttl = float(value)
    except OverflowError as exc:
        raise ValueError(f"ttl is too large: {value!r}") from exc
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"ttl must be a finite number > 0, got {value!r}")
    return ttl


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"cache key must be a str, got {type(key).__name__}")
    if key == "":
        raise ValueError("cache key must be a non-empty str")
    return key


def _read_clock(clock: Clock) -> float:
    now = clock()
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise TypeError(f"clock must return a number, got {type(now).__name__}")
    try:
        result = float(now)
    except OverflowError as exc:
        raise ValueError(f"clock value is too large: {now!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"clock must return a finite number, got {now!r}")
    return result


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters and size."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None


class TTLLRUCache:
    """Bounded LRU cache whose entries may expire after a TTL.

    * ``max_size``: maximum number of live entries (>= 1).
    * ``default_ttl``: TTL in clock units used when ``set`` gets no ``ttl``;
      ``None`` means entries never expire by default.
    * ``clock``: zero-argument callable returning the current time as a number.
    """

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | int | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._max_size = validate_max_size(max_size)
        self._default_ttl = None if default_ttl is None else validate_ttl(default_ttl)
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self._clock: Clock = time.monotonic if clock is None else clock
        self._data: OrderedDict[str, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def __len__(self) -> int:
        return len(self._data)

    def _is_expired(self, entry: _Entry, now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _purge_expired(self, now: float) -> int:
        dead = [k for k, e in self._data.items() if self._is_expired(e, now)]
        for k in dead:
            del self._data[k]
        self._expirations += len(dead)
        return len(dead)

    def purge_expired(self) -> int:
        """Remove expired entries now; return how many were removed."""
        return self._purge_expired(_read_clock(self._clock))

    def get(self, key: str, default: Any = None) -> Any:
        """Return the live value for ``key`` (refreshing its LRU position).

        Counts a hit or a miss. Expired entries are removed and count as a miss.
        """
        key = _validate_key(key)
        now = _read_clock(self._clock)
        entry = self._data.get(key)
        if entry is None:
            self._misses += 1
            return default
        if self._is_expired(entry, now):
            del self._data[key]
            self._expirations += 1
            self._misses += 1
            return default
        self._data.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: str, value: Any, ttl: float | int | None = None) -> None:
        """Store ``value`` under ``key``.

        ``ttl`` overrides ``default_ttl`` for this entry. If the cache is full,
        expired entries are dropped first, then least-recently-used entries.
        """
        key = _validate_key(key)
        ttl_value = self._default_ttl if ttl is None else validate_ttl(ttl)
        now = _read_clock(self._clock)
        expires_at = None if ttl_value is None else now + ttl_value
        if not (expires_at is None or math.isfinite(expires_at)):
            raise ValueError("ttl is too large for the clock value")
        if key in self._data:
            del self._data[key]
        else:
            self._purge_expired(now)
        self._data[key] = _Entry(value=value, expires_at=expires_at)
        while len(self._data) > self._max_size:
            self._data.popitem(last=False)
            self._evictions += 1

    def delete(self, key: str) -> bool:
        """Remove ``key`` if present; return whether it was removed."""
        key = _validate_key(key)
        return self._data.pop(key, None) is not None

    def contains(self, key: str) -> bool:
        """Return whether ``key`` holds a live entry. Does not touch counters or LRU order."""
        key = _validate_key(key)
        entry = self._data.get(key)
        if entry is None:
            return False
        if self._is_expired(entry, _read_clock(self._clock)):
            del self._data[key]
            self._expirations += 1
            return False
        return True

    def keys(self) -> tuple[str, ...]:
        """Live keys, least recently used first, after purging expired entries."""
        self._purge_expired(_read_clock(self._clock))
        return tuple(self._data.keys())

    def clear(self) -> None:
        """Remove all entries. Counters are kept."""
        self._data.clear()

    def stats(self) -> CacheStats:
        """Return current counters and size (expired entries are purged first)."""
        self._purge_expired(_read_clock(self._clock))
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self._data),
            max_size=self._max_size,
        )
