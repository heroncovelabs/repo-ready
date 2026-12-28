"""In-memory LRU cache with per-entry time-to-live (variant d28d-031).

Pure standard library.  :class:`TTLCache` stores up to ``max_size`` entries
keyed by non-empty strings.  Every entry may carry a time-to-live in seconds;
the cache reads time only from the injected ``clock`` callable, so tests and
callers can drive expiry deterministically.

Semantics:

- an entry expires once ``clock() >= stored_at + ttl``; expired entries are
  never returned and are dropped lazily on access or eagerly by
  :meth:`TTLCache.purge_expired`;
- :meth:`TTLCache.get` and :meth:`TTLCache.set` mark an entry as most
  recently used; when a new key would exceed ``max_size``, expired entries
  are purged first and then the least recently used entry is evicted;
- :meth:`TTLCache.get` counts a hit or a miss; membership tests,
  :meth:`TTLCache.peek` and :meth:`TTLCache.keys` do not touch counters or
  recency;
- :meth:`TTLCache.keys` lists live keys from least to most recently used, so
  ordering is deterministic.

:func:`load_records` bulk-loads mappings with ``key``, ``value`` and an
optional ``ttl`` and rejects malformed records with :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "TTLCache",
    "load_records",
]

Clock = Callable[[], float]


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of the cache counters."""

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
        """Share of lookups that were hits, ``0.0`` before any lookup."""
        return self.hits / self.lookups if self.lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_ttl(ttl: object, name: str) -> float | None:
    if ttl is None:
        return None
    if not _is_number(ttl):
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
    """LRU cache bounded by ``max_size`` whose entries expire after a TTL."""

    def __init__(
        self,
        max_size: int,
        *,
        clock: Clock,
        default_ttl: float | None = None,
    ) -> None:
        if not isinstance(max_size, int) or isinstance(max_size, bool):
            raise TypeError(
                f"max_size must be an int, got {type(max_size).__name__}"
            )
        if max_size < 1:
            raise ValueError(f"max_size must be at least 1, got {max_size}")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = max_size
        self._clock = clock
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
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
        if not _is_number(now) or not math.isfinite(now):
            raise ValueError(f"clock must return a finite number, got {now!r}")
        return float(now)

    def _live_entry(self, key: str, now: float) -> _Entry | None:
        """Return the live entry for ``key``, dropping it if it has expired."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.is_expired(now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``; ``ttl`` overrides ``default_ttl``."""
        key = _validate_key(key)
        ttl_s = _validate_ttl(ttl, "ttl")
        if ttl_s is None:
            ttl_s = self._default_ttl
        now = self._now()
        if self._live_entry(key, now) is None and len(self._entries) >= self._max_size:
            self._purge_expired(now)
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        expires_at = None if ttl_s is None else now + ttl_s
        self._entries[key] = _Entry(value, expires_at)
        self._entries.move_to_end(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Return the live value for ``key`` or ``default``, counting hit/miss."""
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._hits += 1
        self._entries.move_to_end(key)
        return entry.value

    def peek(self, key: str, default: Any = None) -> Any:
        """Return the live value without touching counters or recency."""
        key = _validate_key(key)
        entry = self._entries.get(key)
        if entry is None or entry.is_expired(self._now()):
            return default
        return entry.value

    def delete(self, key: str) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        key = _validate_key(key)
        if self._live_entry(key, self._now()) is None:
            return False
        del self._entries[key]
        return True

    def _purge_expired(self, now: float) -> int:
        expired = [k for k, e in self._entries.items() if e.is_expired(now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were dropped."""
        return self._purge_expired(self._now())

    def keys(self) -> list[str]:
        """Live keys ordered from least to most recently used."""
        now = self._now()
        return [k for k, e in self._entries.items() if not e.is_expired(now)]

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self.keys()),
            max_size=self._max_size,
        )

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or not key:
            return False
        entry = self._entries.get(key)
        return entry is not None and not entry.is_expired(self._now())

    def __len__(self) -> int:
        return len(self.keys())


def load_records(cache: TTLCache, records: Iterable[Mapping[str, Any]]) -> int:
    """Store each ``{"key", "value", "ttl"?}`` record in order.

    All records are validated before any is stored, so a malformed record
    leaves the cache unchanged.  Returns the number of records stored.
    """
    if not isinstance(cache, TTLCache):
        raise TypeError("cache must be a TTLCache")
    validated: list[tuple[str, Any, float | None]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        unknown = set(record) - {"key", "value", "ttl"}
        if unknown:
            names = sorted(map(str, unknown))
            raise ValueError(f"record {index} has unknown fields: {names}")
        if "key" not in record or "value" not in record:
            raise ValueError(f"record {index} requires 'key' and 'value'")
        try:
            key = _validate_key(record["key"])
            ttl = _validate_ttl(record.get("ttl"), "ttl")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        validated.append((key, record["value"], ttl))
    for key, value, ttl in validated:
        cache.set(key, value, ttl)
    return len(validated)
