"""In-memory LRU+TTL cache with an injectable clock (variant d28d-021).

The cache keeps at most ``max_size`` entries. Reading or writing a key marks it
as most recently used; when the cache is full, the least recently used entry is
evicted. Entries may carry a time-to-live; an entry expires once the clock
reaches its expiry time (``now >= expires_at``). The clock is injectable so
behaviour is fully deterministic under test.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

Clock = Callable[[], float]

_MISSING = object()


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int

    @property
    def hit_ratio(self) -> float:
        """Fraction of lookups that were hits; ``0.0`` when nothing was looked up."""
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0


@dataclass(frozen=True)
class CacheRecord:
    """A key/value pair with an optional TTL, used for bulk loading."""

    key: Hashable
    value: Any
    ttl: float | None = None


@dataclass
class _Entry:
    value: Any
    expires_at: float | None


def _validate_max_size(max_size: object) -> int:
    if isinstance(max_size, bool) or not isinstance(max_size, int):
        raise TypeError(f"max_size must be an int, got {type(max_size).__name__}")
    if max_size < 1:
        raise ValueError(f"max_size must be >= 1, got {max_size}")
    return max_size


def _validate_ttl(ttl: object) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"ttl must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"ttl must be a positive finite number, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> Hashable:
    try:
        hash(key)
    except TypeError as exc:
        raise TypeError(f"key must be hashable: {exc}") from None
    return key


class TTLCache:
    """Bounded LRU cache whose entries may expire after a time-to-live."""

    def __init__(
        self,
        max_size: int,
        default_ttl: float | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = _validate_max_size(max_size)
        self._default_ttl = _validate_ttl(default_ttl)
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
            raise ValueError(f"clock went backwards: {now!r} < {self._last_now!r}")
        self._last_now = float(now)
        return self._last_now

    @staticmethod
    def _is_expired(entry: _Entry, now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _live_entry(self, key: Hashable, now: float) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._is_expired(entry, now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the value for ``key`` (marking it recently used) or ``default``."""
        _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: Hashable, value: Any, ttl: float | None = _MISSING) -> None:  # type: ignore[assignment]
        """Store ``value`` under ``key``.

        ``ttl`` defaults to the cache's ``default_ttl``; pass ``None`` explicitly
        for an entry that never expires.
        """
        _validate_key(key)
        effective_ttl = self._default_ttl if ttl is _MISSING else _validate_ttl(ttl)
        now = self._now()
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries[key] = _Entry(value, expires_at)
            self._entries.move_to_end(key)
            return
        self.purge_expired()
        while len(self._entries) >= self._max_size:
            self._entries.popitem(last=False)
            self._evictions += 1
        self._entries[key] = _Entry(value, expires_at)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            return False
        del self._entries[key]
        return True

    def __contains__(self, key: object) -> bool:
        """Membership test that neither touches counters nor LRU order."""
        _validate_key(key)
        entry = self._entries.get(key)
        return entry is not None and not self._is_expired(entry, self._now())

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were removed."""
        now = self._now()
        expired = [k for k, e in self._entries.items() if self._is_expired(e, now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def keys(self) -> list[Hashable]:
        """Live keys ordered from least to most recently used."""
        self.purge_expired()
        return list(self._entries)

    def clear(self) -> None:
        """Remove all entries; counters are preserved."""
        self._entries.clear()

    def __len__(self) -> int:
        self.purge_expired()
        return len(self._entries)

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self),
            max_size=self._max_size,
        )


def load_records(cache: TTLCache, records: Iterable[CacheRecord]) -> int:
    """Insert ``records`` in order and return how many were stored.

    A record's ``ttl`` is used as-is, so ``None`` means the entry never
    expires regardless of the cache's ``default_ttl``. Every record is
    validated before any is inserted, so a malformed record leaves the cache
    untouched.
    """
    if isinstance(records, (str, bytes)):
        raise TypeError("records must be an iterable of CacheRecord, not a string")
    items = list(records)
    for index, record in enumerate(items):
        if not isinstance(record, CacheRecord):
            raise TypeError(
                f"record {index} must be a CacheRecord, got {type(record).__name__}"
            )
        _validate_key(record.key)
        _validate_ttl(record.ttl)
    for record in items:
        cache.set(record.key, record.value, record.ttl)
    return len(items)
