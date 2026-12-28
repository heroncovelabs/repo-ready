"""In-memory LRU cache with per-entry time-to-live (variant d28d-121).

Pure standard library.  :class:`TTLCache` holds at most ``max_size`` entries.
Each entry expires ``ttl`` seconds after it was last written; ``ttl=None``
means the entry never expires.  When a new key is inserted into a full cache,
expired entries are dropped first and, if the cache is still full, the least
recently used entry is evicted.  Reading or writing a key makes it the most
recently used.

Time comes from an injected ``clock`` -- a zero-argument callable returning
seconds as a number -- so tests can drive expiry deterministically.  It
defaults to :func:`time.monotonic`.  A clock that runs backwards is rejected.

:func:`cache_from_records` builds a cache from ``(key, value)`` or
``(key, value, ttl)`` records, inserted in the order given.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["CacheStats", "TTLCache", "cache_from_records"]

Clock = Callable[[], float]


@dataclass(frozen=True)
class CacheStats:
    """A snapshot of a cache's counters."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int

    @property
    def hit_ratio(self) -> float:
        """Hits divided by lookups, or ``0.0`` before any lookup."""
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None

    def expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


def _validate_max_size(max_size: object) -> int:
    if isinstance(max_size, bool) or not isinstance(max_size, int):
        raise TypeError(f"max_size must be an int, got {type(max_size).__name__}")
    if max_size < 1:
        raise ValueError(f"max_size must be at least 1, got {max_size}")
    return max_size


def _validate_ttl(ttl: object, name: str = "ttl") -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> Hashable:
    try:
        hash(key)
    except TypeError as exc:
        raise TypeError(f"key must be hashable, got {type(key).__name__}") from exc
    return key


class TTLCache:
    """A bounded LRU cache whose entries expire after a time-to-live."""

    def __init__(
        self,
        max_size: int,
        default_ttl: float | None = None,
        *,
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
            raise ValueError(f"clock must return a finite number, got {now!r}")
        if self._last_now is not None and now < self._last_now:
            raise ValueError(f"clock went backwards: {now!r} < {self._last_now!r}")
        self._last_now = now
        return float(now)

    def _expire(self, now: float) -> int:
        expired = [key for key, entry in self._entries.items() if entry.expired(now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key``, or ``default`` on a miss."""
        _validate_key(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is not None and entry.expired(now):
            del self._entries[key]
            self._expirations += 1
            entry = None
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``; ``ttl`` overrides ``default_ttl``."""
        _validate_key(key)
        ttl = self._default_ttl if ttl is None else _validate_ttl(ttl)
        now = self._now()
        if key in self._entries:
            del self._entries[key]
        elif len(self._entries) >= self._max_size:
            self._expire(now)
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        expires_at = None if ttl is None else now + ttl
        self._entries[key] = _Entry(value, expires_at)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        _validate_key(key)
        now = self._now()
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        if entry.expired(now):
            self._expirations += 1
            return False
        return True

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were dropped."""
        return self._expire(self._now())

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def keys(self) -> list[Hashable]:
        """Live keys from least to most recently used."""
        now = self._now()
        return [key for key, entry in self._entries.items() if not entry.expired(now)]

    def stats(self) -> CacheStats:
        """Counters plus the number of live entries."""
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
        """Whether ``key`` is live; does not touch recency or counters."""
        _validate_key(key)
        entry = self._entries.get(key)
        return entry is not None and not entry.expired(self._now())

    def __len__(self) -> int:
        return len(self.keys())


def cache_from_records(
    records: Iterable[tuple[Any, ...]],
    *,
    max_size: int,
    default_ttl: float | None = None,
    clock: Clock = time.monotonic,
) -> TTLCache:
    """Build a :class:`TTLCache` from ``(key, value[, ttl])`` records.

    Records are inserted in order, so later records win for duplicate keys
    and the last record is the most recently used.  A malformed record
    raises :class:`ValueError` (wrong length) or :class:`TypeError` (not a
    tuple or list, unhashable key, bad ttl) naming its index.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of tuples")
    cache = TTLCache(max_size, default_ttl, clock=clock)
    for index, record in enumerate(records):
        if not isinstance(record, (tuple, list)):
            raise TypeError(f"record {index} must be a tuple, got {type(record).__name__}")
        if len(record) not in (2, 3):
            raise ValueError(f"record {index} must have 2 or 3 items, got {len(record)}")
        key, value, *rest = record
        ttl = rest[0] if rest else None
        try:
            cache.set(key, value, ttl)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return cache
