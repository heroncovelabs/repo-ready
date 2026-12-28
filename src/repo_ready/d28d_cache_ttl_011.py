"""In-memory LRU+TTL cache with deterministic clock injection (variant d28d-011).

The cache keeps entries in least-recently-used order, expires entries after a
time-to-live measured by an injectable clock, and tracks hit/miss/eviction
counters. It uses only the standard library.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

Clock = Callable[[], float]

_RECORD_FIELDS = frozenset({"key", "value", "ttl"})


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
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups that were hits; 0.0 when there were no lookups."""
        return self.hits / self.lookups if self.lookups else 0.0


@dataclass(frozen=True)
class CacheEntry:
    """A stored value and its absolute expiry time (``None`` never expires)."""

    value: Any
    expires_at: float | None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


@dataclass
class ManualClock:
    """Deterministic clock for tests and simulations."""

    now: float = 0.0

    def __post_init__(self) -> None:
        self.now = _validate_number(self.now, "now")

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        """Move the clock forward by ``seconds`` (>= 0) and return the new time."""
        seconds = _validate_number(seconds, "seconds")
        if seconds < 0:
            raise ValueError("seconds must be >= 0")
        self.now += seconds
        return self.now


def _validate_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _validate_ttl(ttl: object, name: str = "ttl") -> float | None:
    if ttl is None:
        return None
    ttl = _validate_number(ttl, name)
    if ttl <= 0:
        raise ValueError(f"{name} must be > 0")
    return ttl


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


class TTLCache:
    """LRU cache whose entries expire ``ttl`` seconds after being set.

    ``max_size`` bounds the number of live entries; inserting beyond it evicts
    the least recently used entry. ``default_ttl`` of ``None`` means entries
    never expire unless a per-entry ``ttl`` is given. Expired entries are
    removed lazily on access and eagerly before evictions.
    """

    def __init__(
        self,
        max_size: int,
        default_ttl: float | None = None,
        clock: Clock | None = None,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise TypeError("max_size must be an int")
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = max_size
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock: Clock = clock if clock is not None else time.monotonic
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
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
        return _validate_number(self._clock(), "clock()")

    def _live_entry(self, key: str, now: float) -> CacheEntry | None:
        entry = self._entries.get(key)
        if entry is not None and entry.is_expired(now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for ``key`` and mark it most recently used.

        Counts a hit when a live entry exists, otherwise a miss.
        """
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._hits += 1
        self._entries.move_to_end(key)
        return entry.value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``; ``ttl`` overrides ``default_ttl``."""
        key = _validate_key(key)
        ttl = _validate_ttl(ttl) if ttl is not None else self._default_ttl
        now = self._now()
        expires_at = None if ttl is None else now + ttl
        if key in self._entries:
            del self._entries[key]
        elif len(self._entries) >= self._max_size:
            self._purge(now)
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = CacheEntry(value=value, expires_at=expires_at)

    def delete(self, key: str) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            return False
        del self._entries[key]
        return True

    def __contains__(self, key: object) -> bool:
        """Membership test that neither counts a lookup nor changes LRU order."""
        if not isinstance(key, str) or not key:
            return False
        return self._live_entry(key, self._now()) is not None

    def _purge(self, now: float) -> int:
        expired = [k for k, e in self._entries.items() if e.is_expired(now)]
        for k in expired:
            del self._entries[k]
        self._expirations += len(expired)
        return len(expired)

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were removed."""
        return self._purge(self._now())

    def keys(self) -> list[str]:
        """Live keys ordered from least to most recently used."""
        self.purge_expired()
        return list(self._entries)

    def __len__(self) -> int:
        """Number of live entries."""
        return len(self.keys())

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self),
            max_size=self._max_size,
        )


def build_cache(
    records: Iterable[Mapping[str, Any]],
    max_size: int,
    default_ttl: float | None = None,
    clock: Clock | None = None,
) -> TTLCache:
    """Create a cache and load ``records`` in order.

    Each record is a mapping with a required ``key`` and ``value`` and an
    optional ``ttl``. Malformed records raise ``ValueError``/``TypeError``
    naming the offending index; nothing is returned in that case.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    cache = TTLCache(max_size=max_size, default_ttl=default_ttl, clock=clock)
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        missing = {"key", "value"} - set(record)
        if missing:
            raise ValueError(f"record {index} is missing fields: {sorted(missing)}")
        try:
            cache.set(record["key"], record["value"], ttl=record.get("ttl"))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return cache
