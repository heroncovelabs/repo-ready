"""In-memory LRU cache with per-entry TTL and an injectable clock (variant d28d-151).

The cache holds at most ``max_size`` entries. Reading or writing a key marks it
as most recently used; inserting into a full cache evicts the least recently
used entry. An entry with a TTL expires once the clock reaches
``stored_at + ttl`` (the boundary instant itself counts as expired).

Time comes from a zero-argument ``clock`` callable, so tests can drive expiry
deterministically instead of sleeping. Stdlib only.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "TTLCache",
    "build_cache",
]

Clock = Callable[[], float]

_RECORD_FIELDS = frozenset({"key", "value", "ttl"})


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
    def hit_rate(self) -> float:
        """Fraction of lookups that hit; ``0.0`` when nothing was looked up."""
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None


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
    """Bounded LRU cache whose entries may expire after a time-to-live."""

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if not isinstance(max_size, int) or isinstance(max_size, bool):
            raise TypeError(f"max_size must be an int, got {type(max_size).__name__}")
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = max_size
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        self._last_now = -math.inf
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
        if now < self._last_now:
            raise ValueError(f"clock went backwards: {now!r} < {self._last_now!r}")
        self._last_now = now
        return float(now)

    def _expired(self, entry: _Entry, now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _live_entry(self, key: str, now: float) -> _Entry | None:
        """Return the entry for ``key``, dropping it first if it has expired."""
        entry = self._entries.get(key)
        if entry is not None and self._expired(entry, now):
            del self._entries[key]
            self._expirations += 1
            return None
        return entry

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``; ``ttl`` overrides ``default_ttl``."""
        key = _validate_key(key)
        ttl = _validate_ttl(ttl, "ttl")
        if ttl is None:
            ttl = self._default_ttl
        now = self._now()
        self._live_entry(key, now)
        if key not in self._entries:
            self.purge_expired()
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        expires_at = None if ttl is None else now + ttl
        self._entries[key] = _Entry(value, expires_at)
        self._entries.move_to_end(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Return the live value for ``key`` (marking it recently used) or ``default``."""
        key = _validate_key(key)
        entry = self._live_entry(key, self._now())
        if entry is None:
            self._misses += 1
            return default
        self._hits += 1
        self._entries.move_to_end(key)
        return entry.value

    def delete(self, key: str) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        key = _validate_key(key)
        if self._live_entry(key, self._now()) is None:
            return False
        del self._entries[key]
        return True

    def purge_expired(self) -> int:
        """Drop every expired entry and return how many were removed."""
        now = self._now()
        expired = [key for key, entry in self._entries.items() if self._expired(entry, now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def keys(self) -> list[str]:
        """Live keys ordered from least to most recently used."""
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
        """Membership test that neither counts as a lookup nor refreshes recency."""
        if not isinstance(key, str) or not key:
            return False
        return self._live_entry(key, self._now()) is not None

    def __len__(self) -> int:
        self.purge_expired()
        return len(self._entries)


def build_cache(
    records: Iterable[Mapping[str, Any]],
    *,
    max_size: int,
    default_ttl: float | None = None,
    clock: Clock = time.monotonic,
) -> TTLCache:
    """Build a cache from ``{"key", "value", "ttl"?}`` records, inserted in order.

    Every record is validated before anything is inserted, so a malformed
    record raises without producing a partially filled cache.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    cache = TTLCache(max_size, default_ttl=default_ttl, clock=clock)
    validated: list[tuple[str, Any, float | None]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        if "key" not in record or "value" not in record:
            raise ValueError(f"record {index} must have 'key' and 'value' fields")
        validated.append(
            (
                _validate_key(record["key"]),
                record["value"],
                _validate_ttl(record.get("ttl"), f"record {index} ttl"),
            )
        )
    for key, value, ttl in validated:
        cache.set(key, value, ttl)
    return cache
