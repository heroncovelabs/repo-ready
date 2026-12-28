"""In-memory LRU+TTL cache with an injectable clock (variant d28d-041).

``TTLCache`` holds at most ``max_size`` entries. Reading or writing a key
marks it most recently used; when the cache is full, the least recently used
entry is evicted. Each entry may carry a time-to-live in clock units; an
entry whose deadline has been reached (``now >= expires_at``) is treated as
absent and removed lazily.

The clock is any zero-argument callable returning a real number, so tests can
drive time deterministically. Time must never move backwards.

Stdlib only.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "TTLCache",
    "build_cache",
]

Clock = Callable[[], float]


@dataclass(frozen=True)
class CacheStats:
    """Point-in-time counters for a :class:`TTLCache`."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_ratio(self) -> float:
        """Fraction of lookups that hit; ``0.0`` when nothing was looked up."""
        return self.hits / self.lookups if self.lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None


def _validate_max_size(max_size: object) -> int:
    if isinstance(max_size, bool) or not isinstance(max_size, int):
        raise TypeError(f"max_size must be an int, got {type(max_size).__name__}")
    if max_size < 1:
        raise ValueError(f"max_size must be >= 1, got {max_size}")
    return max_size


def _validate_ttl(ttl: object, name: str = "ttl") -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> Hashable:
    try:
        hash(key)
    except TypeError as exc:
        raise TypeError(f"key must be hashable: {exc}") from None
    return key


class TTLCache:
    """Bounded mapping with least-recently-used eviction and per-entry TTL."""

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = _validate_max_size(max_size)
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._last_now: float | None = None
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

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise TypeError(f"clock must return a number, got {type(now).__name__}")
        if not math.isfinite(now):
            raise ValueError(f"clock returned a non-finite value: {now!r}")
        if self._last_now is not None and now < self._last_now:
            raise ValueError(f"clock moved backwards: {now!r} < {self._last_now!r}")
        self._last_now = now
        return float(now)

    def _live_entry(self, key: Hashable, now: float) -> _Entry | None:
        """Return the unexpired entry for ``key``, dropping it if expired."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at is not None and now >= entry.expires_at:
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the value for ``key`` (marking it recently used) or ``default``."""
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``; ``ttl`` overrides ``default_ttl``."""
        key = _validate_key(key)
        ttl = _validate_ttl(ttl)
        now = self._now()
        effective_ttl = self._default_ttl if ttl is None else ttl
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        else:
            self.purge_expired()
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = _Entry(value, expires_at)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        key = _validate_key(key)
        if self._live_entry(key, self._now()) is None:
            return False
        del self._entries[key]
        return True

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were removed."""
        now = self._now()
        expired = [
            key
            for key, entry in self._entries.items()
            if entry.expires_at is not None and now >= entry.expires_at
        ]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def keys(self) -> list[Hashable]:
        """Live keys from least to most recently used; does not touch recency."""
        self.purge_expired()
        return list(self._entries)

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        self.purge_expired()
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self._entries),
            max_size=self._max_size,
        )

    def __contains__(self, key: object) -> bool:
        """Membership test that neither counts as a lookup nor touches recency."""
        key = _validate_key(key)
        return self._live_entry(key, self._now()) is not None

    def __len__(self) -> int:
        self.purge_expired()
        return len(self._entries)


def build_cache(
    records: Iterable[tuple[Hashable, Any] | tuple[Hashable, Any, float | None]],
    *,
    max_size: int,
    default_ttl: float | None = None,
    clock: Clock = time.monotonic,
) -> TTLCache:
    """Create a cache and insert ``(key, value)`` or ``(key, value, ttl)`` records in order.

    Later records win on duplicate keys and refresh their recency. Malformed
    records raise ``TypeError``/``ValueError`` naming the offending index.
    """
    cache = TTLCache(max_size, default_ttl=default_ttl, clock=clock)
    for index, record in enumerate(records):
        if not isinstance(record, tuple):
            raise TypeError(f"record {index} must be a tuple, got {type(record).__name__}")
        if len(record) not in (2, 3):
            raise ValueError(f"record {index} must have 2 or 3 items, got {len(record)}")
        key, value, *rest = record
        ttl = rest[0] if rest else None
        try:
            cache.set(key, value, ttl)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return cache
