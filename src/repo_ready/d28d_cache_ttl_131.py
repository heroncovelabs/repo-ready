"""In-memory LRU cache with per-entry time-to-live (variant d28d-131).

Pure standard library.  :class:`TTLCache` stores at most ``max_entries``
string-keyed values.  Time comes from an injected ``clock`` callable that
returns seconds as a number, so tests can drive expiry deterministically.

- An entry expires once ``clock() >= stored_at + ttl``; a ``ttl`` of ``None``
  means the entry never expires.
- Reading or writing a key makes it the most recently used one.  When the
  cache is full, expired entries are purged first and then the least recently
  used entry is evicted.
- :meth:`TTLCache.get` counts a hit for a live entry and a miss otherwise,
  including when an expired entry is found and dropped.

:func:`load_records` fills a cache from mappings with a required ``key``, a
required ``value`` and an optional ``ttl``, rejecting malformed records.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CacheStats",
    "TTLCache",
    "load_records",
]

Clock = Callable[[], float]

_MISSING = object()
_RECORD_FIELDS = frozenset({"key", "value", "ttl"})


@dataclass(frozen=True)
class CacheStats:
    """Counters and occupancy of a :class:`TTLCache` at one point in time."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_entries: int

    @property
    def hit_ratio(self) -> float:
        """Fraction of lookups that hit; ``0.0`` before any lookup."""
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: object
    expires_at: float | None


def _validate_ttl(ttl: object, name: str) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


class TTLCache:
    """Bounded LRU cache whose entries expire after a time-to-live."""

    def __init__(
        self,
        max_entries: int,
        default_ttl: float | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise TypeError(
                f"max_entries must be an int, got {type(max_entries).__name__}"
            )
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_entries = max_entries
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise TypeError(f"clock must return a number, got {type(now).__name__}")
        if not math.isfinite(now):
            raise ValueError(f"clock must return a finite number, got {now!r}")
        return float(now)

    @staticmethod
    def _is_expired(entry: _Entry, now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _live_entry(self, key: str, now: float) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._is_expired(entry, now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def get(self, key: str, default: object = None) -> object:
        """Return the live value for ``key`` or ``default``, counting a hit or miss."""
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: str, value: object, ttl: float | None | object = _MISSING) -> None:
        """Store ``value`` under ``key``; ``ttl`` defaults to ``default_ttl``."""
        key = _validate_key(key)
        resolved = self._default_ttl if ttl is _MISSING else _validate_ttl(ttl, "ttl")
        now = self._now()
        expires_at = None if resolved is None else now + resolved
        if key in self._entries:
            del self._entries[key]
        elif len(self._entries) >= self._max_entries:
            self._purge(now)
            if len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = _Entry(value, expires_at)

    def delete(self, key: str) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            return False
        del self._entries[key]
        return True

    def __contains__(self, key: object) -> bool:
        """Report whether ``key`` is live, without touching counters or LRU order."""
        if not isinstance(key, str):
            return False
        entry = self._entries.get(key)
        return entry is not None and not self._is_expired(entry, self._now())

    def __len__(self) -> int:
        return len(self._entries)

    def _purge(self, now: float) -> int:
        expired = [k for k, e in self._entries.items() if self._is_expired(e, now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were removed."""
        return self._purge(self._now())

    def keys(self) -> list[str]:
        """Return live keys from least to most recently used."""
        now = self._now()
        return [k for k, e in self._entries.items() if not self._is_expired(e, now)]

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        """Return a snapshot of the counters and current size."""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self._entries),
            max_entries=self._max_entries,
        )


def load_records(cache: TTLCache, records: Iterable[Mapping[str, object]]) -> int:
    """Store each ``{"key", "value", "ttl"?}`` record in order; return the count.

    All records are validated before any is stored, so a malformed record
    leaves the cache unchanged.
    """
    if not isinstance(cache, TTLCache):
        raise TypeError(f"cache must be a TTLCache, got {type(cache).__name__}")
    validated: list[tuple[str, object, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        unknown = sorted(str(field) for field in record if field not in _RECORD_FIELDS)
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {', '.join(unknown)}")
        for field in ("key", "value"):
            if field not in record:
                raise ValueError(f"record {index} is missing {field!r}")
        key = _validate_key(record["key"])
        ttl = record["ttl"] if "ttl" in record else _MISSING
        if ttl is not _MISSING:
            _validate_ttl(ttl, f"record {index} ttl")
        validated.append((key, record["value"], ttl))
    for key, value, ttl in validated:
        cache.set(key, value, ttl)
    return len(validated)
