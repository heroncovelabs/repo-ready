"""In-memory LRU cache with per-entry time-to-live (variant d28d-161).

Pure standard library.  :class:`TTLCache` holds at most ``max_size`` entries.
Each entry may expire after a TTL (seconds, measured by the injected
``clock``); an expired entry is never returned and is dropped lazily when it
is next touched or by :meth:`TTLCache.purge_expired`.  When a new key would
exceed ``max_size``, expired entries are purged first and then the least
recently used entry is evicted.

Only :meth:`TTLCache.get` counts hits and misses and refreshes recency;
``in``, :meth:`TTLCache.keys` and :meth:`TTLCache.items` never change the
statistics or the LRU order.  Iteration order is always least to most
recently used, so results are deterministic for a deterministic clock.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["CacheStats", "TTLCache"]

Clock = Callable[[], float]


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of a cache's counters."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    size: int = 0
    max_size: int = 0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups that hit; ``0.0`` before any lookup."""
        return self.hits / self.lookups if self.lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None

    def expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


def _validate_ttl(ttl: object, name: str) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> Hashable:
    if not isinstance(key, Hashable):
        raise TypeError(f"cache key must be hashable, got {type(key).__name__}")
    return key


class TTLCache:
    """Least-recently-used cache whose entries can expire.

    ``max_size`` is a positive int.  ``default_ttl`` applies to entries set
    without an explicit ``ttl``; ``None`` means they never expire.  ``clock``
    returns the current time in seconds and defaults to :func:`time.monotonic`;
    inject a fake clock for deterministic behaviour.
    """

    def __init__(
        self,
        max_size: int,
        default_ttl: float | None = None,
        *,
        clock: Clock = time.monotonic,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise TypeError(f"max_size must be an int, got {type(max_size).__name__}")
        if max_size < 1:
            raise ValueError(f"max_size must be at least 1, got {max_size}")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = max_size
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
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
        if isinstance(now, bool) or not isinstance(now, (int, float)) or math.isnan(now):
            raise TypeError(f"clock must return a number, got {now!r}")
        return float(now)

    def _live_entry(self, key: Hashable, now: float) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is not None and entry.expired(now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` (marking it most recent) or ``default``."""
        _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key`` as the most recent entry.

        ``ttl`` overrides ``default_ttl`` for this entry.  Inserting a new key
        into a full cache purges expired entries, then evicts the least
        recently used one.
        """
        _validate_key(key)
        ttl = _validate_ttl(ttl, "ttl")
        self._store(key, value, ttl, self._now())

    def _store(self, key: Hashable, value: Any, ttl: float | None, now: float) -> None:
        if ttl is None:
            ttl = self._default_ttl
        expires_at = None if ttl is None else now + ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._max_size:
            self._purge(now)
            if len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = _Entry(value, expires_at)

    def set_many(self, records: Iterable[tuple[Any, ...]]) -> None:
        """Store ``(key, value)`` or ``(key, value, ttl)`` records in order.

        Every record is validated before any is stored, so a malformed record
        leaves the cache unchanged.
        """
        if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
            raise TypeError("records must be an iterable of tuples")
        validated: list[tuple[Hashable, Any, float | None]] = []
        for index, record in enumerate(records):
            if not isinstance(record, tuple) or len(record) not in (2, 3):
                raise ValueError(
                    f"record {index} must be a (key, value) or (key, value, ttl) tuple, "
                    f"got {record!r}"
                )
            key = _validate_key(record[0])
            ttl = _validate_ttl(record[2], f"record {index} ttl") if len(record) == 3 else None
            validated.append((key, record[1], ttl))
        now = self._now()
        for key, value, ttl in validated:
            self._store(key, value, ttl, now)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        _validate_key(key)
        if self._live_entry(key, self._now()) is None:
            return False
        del self._entries[key]
        return True

    def _purge(self, now: float) -> int:
        expired = [key for key, entry in self._entries.items() if entry.expired(now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were dropped."""
        return self._purge(self._now())

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def reset_stats(self) -> None:
        self._hits = self._misses = self._evictions = self._expirations = 0

    def keys(self) -> list[Hashable]:
        """Live keys from least to most recently used."""
        now = self._now()
        return [key for key, entry in self._entries.items() if not entry.expired(now)]

    def items(self) -> list[tuple[Hashable, Any]]:
        """Live ``(key, value)`` pairs from least to most recently used."""
        now = self._now()
        return [
            (key, entry.value) for key, entry in self._entries.items() if not entry.expired(now)
        ]

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self),
            max_size=self._max_size,
        )

    def __contains__(self, key: object) -> bool:
        _validate_key(key)
        entry = self._entries.get(key)
        return entry is not None and not entry.expired(self._now())

    def __len__(self) -> int:
        """Number of live entries."""
        now = self._now()
        return sum(1 for entry in self._entries.values() if not entry.expired(now))
