"""In-memory LRU + TTL cache with injectable clock and hit/miss counters.

Pure standard library.  :class:`TTLLRUCache` holds at most ``max_size``
entries.  Each entry may carry a time-to-live in seconds; an entry expires
when the clock reads ``stored_at + ttl`` or later (the boundary counts as
expired).  Entries are evicted least-recently-used first when the cache is
full, after expired entries have been purged.

Time comes from an injected zero-argument ``clock`` returning seconds as an
``int`` or finite ``float``.  Without one, :func:`time.monotonic` is used, so
tests can pass a fake clock and get fully deterministic behaviour.

Counters kept by the cache (see :class:`CacheStats`):

- ``hits`` / ``misses``: successful and failed :meth:`TTLLRUCache.get` calls;
- ``expirations``: entries removed because their TTL elapsed;
- ``evictions``: live entries removed to make room for a new one.

``__contains__`` and :meth:`TTLLRUCache.keys` do not touch the counters or
the recency order.  Invalid arguments raise :class:`TypeError` for a wrong
type and :class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from typing import Any

__all__ = ["CacheStats", "TTLLRUCache"]

Clock = Callable[[], float]


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_seconds(value: object, name: str) -> int | float:
    """Return ``value`` if it is a finite, positive number of seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _check_clock_reading(value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"clock must return a number, not {type(value).__name__}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"clock must return a finite number, got {value}")
    return value


def _check_key(key: object) -> Hashable:
    if not isinstance(key, Hashable):
        raise TypeError(f"cache key must be hashable, not {type(key).__name__}")
    try:
        hash(key)
    except TypeError as exc:  # e.g. a tuple that holds a list
        raise TypeError(f"cache key must be hashable: {exc}") from exc
    return key


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters and occupancy."""

    hits: int
    misses: int
    expirations: int
    evictions: int
    size: int
    max_size: int

    def __post_init__(self) -> None:
        for name in ("hits", "misses", "expirations", "evictions", "size"):
            _check_int(getattr(self, name), name, 0)
        _check_int(self.max_size, "max_size", 1)

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups that hit; ``0.0`` before any lookup."""
        total = self.lookups
        return self.hits / total if total else 0.0


@dataclass
class _Entry:
    value: Any
    expires_at: int | float | None


class TTLLRUCache:
    """Bounded mapping with least-recently-used eviction and per-entry TTL.

    ``default_ttl`` applies to :meth:`set` calls that pass no ``ttl``; ``None``
    means such entries never expire.
    """

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._max_size = _check_int(max_size, "max_size", 1)
        self._default_ttl = (
            None if default_ttl is None else _check_seconds(default_ttl, "default_ttl")
        )
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")
        self._clock: Clock = time.monotonic if clock is None else clock
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._expirations = 0
        self._evictions = 0

    # -- helpers -----------------------------------------------------------

    def _now(self) -> int | float:
        return _check_clock_reading(self._clock())

    def _is_expired(self, entry: _Entry, now: int | float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _drop_expired(self, now: int | float) -> int:
        expired = [k for k, e in self._entries.items() if self._is_expired(e, now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    # -- public API --------------------------------------------------------

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` and mark it most recently used.

        Returns ``default`` on a miss; an expired entry is removed and counts
        as both an expiration and a miss.
        """
        _check_key(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return default
        if self._is_expired(entry, now):
            del self._entries[key]
            self._expirations += 1
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``, replacing any previous entry.

        ``ttl`` overrides ``default_ttl`` for this entry; ``None`` falls back
        to ``default_ttl``.  Expired entries are purged first, then the least
        recently used entries are evicted until the size limit holds.
        """
        _check_key(key)
        seconds = self._default_ttl if ttl is None else _check_seconds(ttl, "ttl")
        now = self._now()
        if key in self._entries:
            del self._entries[key]
        self._drop_expired(now)
        while len(self._entries) >= self._max_size:
            self._entries.popitem(last=False)
            self._evictions += 1
        expires_at = None if seconds is None else now + seconds
        self._entries[key] = _Entry(value=value, expires_at=expires_at)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return ``True`` if a live entry was removed."""
        _check_key(key)
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        if self._is_expired(entry, self._now()):
            self._expirations += 1
            return False
        return True

    def purge_expired(self) -> int:
        """Remove every expired entry and return how many were removed."""
        return self._drop_expired(self._now())

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def keys(self) -> list[Hashable]:
        """Live keys from least to most recently used.  Pure read."""
        now = self._now()
        return [k for k, e in self._entries.items() if not self._is_expired(e, now)]

    def __contains__(self, key: object) -> bool:
        _check_key(key)
        entry = self._entries.get(key)
        if entry is None:
            return False
        return not self._is_expired(entry, self._now())

    def __len__(self) -> int:
        """Number of stored entries, including expired ones not yet purged."""
        return len(self._entries)

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self.keys())

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            expirations=self._expirations,
            evictions=self._evictions,
            size=len(self._entries),
            max_size=self._max_size,
        )
