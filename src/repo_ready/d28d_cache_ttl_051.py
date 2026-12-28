"""In-memory LRU cache with per-entry time-to-live (variant d28d-051).

Pure standard library.  :class:`TTLCache` holds at most ``max_size`` entries.
Each entry may carry a time-to-live in seconds; an entry stored at time ``t``
with ``ttl`` seconds is live while ``clock() < t + ttl`` and expired from
``t + ttl`` onward.  ``ttl=None`` means the entry never expires.

Time comes from an injected ``clock`` -- any zero-argument callable returning
a finite number of seconds -- so behaviour is fully deterministic under test.
:class:`ManualClock` is a ready-made clock that only moves when told to.

Ordering is least recently used first.  :meth:`TTLCache.get` and
:meth:`TTLCache.set` mark a key as most recently used; ``in`` and
:meth:`TTLCache.peek` do not.  When a new key is stored in a full cache,
expired entries are dropped first and then the least recently used entries
are evicted until there is room.

:meth:`TTLCache.stats` reports hit, miss, eviction and expiration counters as
an immutable :class:`CacheStats`.  Only :meth:`TTLCache.get` counts hits and
misses; reading an expired entry is a miss.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "ManualClock",
    "TTLCache",
]

Clock = Callable[[], float]

_MISSING = object()


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_ttl(ttl: object, name: str = "ttl") -> float | None:
    if ttl is None:
        return None
    if not _is_number(ttl):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> Hashable:
    try:
        hash(key)
    except TypeError:
        raise TypeError(f"cache key must be hashable, got {type(key).__name__}") from None
    return key


class ManualClock:
    """A deterministic clock that advances only through :meth:`advance`."""

    def __init__(self, start: float = 0.0) -> None:
        if not _is_number(start):
            raise TypeError(f"start must be a number, got {type(start).__name__}")
        if not math.isfinite(start):
            raise ValueError(f"start must be finite, got {start!r}")
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        """Move the clock forward by ``seconds`` and return the new time."""
        if not _is_number(seconds):
            raise TypeError(f"seconds must be a number, got {type(seconds).__name__}")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"seconds must be a non-negative finite number, got {seconds!r}")
        self._now += seconds
        return self._now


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


class TTLCache:
    """A size-bounded LRU cache whose entries may expire after a TTL."""

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Clock | None = None,
    ) -> None:
        if not isinstance(max_size, int) or isinstance(max_size, bool):
            raise TypeError(f"max_size must be an int, got {type(max_size).__name__}")
        if max_size < 1:
            raise ValueError(f"max_size must be at least 1, got {max_size}")
        if clock is None:
            clock = ManualClock()
        elif not callable(clock):
            raise TypeError("clock must be a zero-argument callable")
        self._max_size = max_size
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Clock | None = None,
    ) -> TTLCache:
        """Build a cache from ``{"key": ..., "value": ..., "ttl": ...}`` records.

        ``ttl`` is optional and falls back to ``default_ttl``.  Records are
        stored in order, so later records are more recently used and a
        repeated key keeps its last value.  A malformed record raises
        ``ValueError`` or ``TypeError`` naming its index.
        """
        cache = cls(max_size, default_ttl=default_ttl, clock=clock)
        if isinstance(records, (str, bytes, Mapping)):
            raise TypeError("records must be an iterable of mappings")
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
            missing = [field for field in ("key", "value") if field not in record]
            if missing:
                raise ValueError(f"record {index} is missing {', '.join(missing)}")
            unknown = sorted(set(record) - {"key", "value", "ttl"}, key=str)
            if unknown:
                raise ValueError(f"record {index} has unknown fields: {', '.join(map(str, unknown))}")
            try:
                cache.set(record["key"], record["value"], ttl=record.get("ttl", _MISSING))
            except (TypeError, ValueError) as error:
                raise type(error)(f"record {index}: {error}") from None
        return cache

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def _now(self) -> float:
        now = self._clock()
        if not _is_number(now) or not math.isfinite(now):
            raise ValueError(f"clock must return a finite number, got {now!r}")
        return float(now)

    def _live_entry(self, key: Hashable, now: float) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expired(now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def set(self, key: Hashable, value: Any, ttl: float | None | object = _MISSING) -> None:
        """Store ``value`` under ``key`` as the most recently used entry.

        ``ttl`` defaults to the cache's ``default_ttl``; pass ``None`` for an
        entry that never expires.
        """
        _validate_key(key)
        seconds = self._default_ttl if ttl is _MISSING else _validate_ttl(ttl)
        now = self._now()
        if key in self._entries:
            del self._entries[key]
        elif len(self._entries) >= self._max_size:
            self.purge_expired()
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        expires_at = None if seconds is None else now + seconds
        self._entries[key] = _Entry(value, expires_at)

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` (marking it used) or ``default``."""
        _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def peek(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` without touching order or counters."""
        _validate_key(key)
        entry = self._entries.get(key)
        if entry is None or entry.expired(self._now()):
            return default
        return entry.value

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        _validate_key(key)
        if self._live_entry(key, self._now()) is None:
            return False
        del self._entries[key]
        return True

    def ttl_remaining(self, key: Hashable) -> float | None:
        """Seconds until ``key`` expires; ``None`` if it never expires.

        Raises ``KeyError`` when ``key`` is absent or already expired.
        """
        _validate_key(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is None or entry.expired(now):
            raise KeyError(key)
        return None if entry.expires_at is None else entry.expires_at - now

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were dropped."""
        now = self._now()
        expired = [key for key, entry in self._entries.items() if entry.expired(now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def keys(self) -> list[Hashable]:
        """Live keys, least recently used first."""
        now = self._now()
        return [key for key, entry in self._entries.items() if not entry.expired(now)]

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def reset_stats(self) -> None:
        """Zero the hit, miss, eviction and expiration counters."""
        self._hits = self._misses = self._evictions = self._expirations = 0

    def stats(self) -> CacheStats:
        """Snapshot the counters; ``size`` counts live entries only."""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self),
            max_size=self._max_size,
        )

    def __contains__(self, key: object) -> bool:
        return self.peek(key, _MISSING) is not _MISSING

    def __len__(self) -> int:
        return len(self.keys())
