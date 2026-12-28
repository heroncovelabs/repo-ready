"""In-memory LRU cache with per-entry time-to-live (variant d28d-101).

``TTLCache`` holds at most ``max_size`` entries.  Inserting into a full cache
evicts the least recently used entry; entries whose TTL has elapsed are treated
as absent and dropped lazily.  An entry written at time ``t`` with TTL ``d``
expires at ``t + d`` and is already expired when the clock reads exactly that
value.  A TTL of ``None`` means the entry never expires.

Time comes from an injectable zero-argument clock (``time.monotonic`` by
default); ``ManualClock`` provides a deterministic clock for tests.  Hit, miss,
eviction and expiration counts are reported through ``CacheStats``.

``load_records`` bulk-loads mappings of the form
``{"key": ..., "value": ..., "ttl": ...}`` (``ttl`` optional) and rejects
malformed records before touching the cache.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CacheStats",
    "ManualClock",
    "TTLCache",
    "load_records",
]

Clock = Callable[[], float]

_RECORD_FIELDS = frozenset({"key", "value", "ttl"})
_MISSING = object()


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_ttl(ttl: object, name: str = "ttl") -> float | None:
    if ttl is None:
        return None
    if not _is_number(ttl):
        raise TypeError(f"{name} must be a number or None, got {type(ttl).__name__}")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {ttl!r}")
    return float(ttl)


def _validate_key(key: object) -> Hashable:
    try:
        hash(key)
    except TypeError:
        raise TypeError(f"cache key must be hashable, got {type(key).__name__}") from None
    return key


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
    def hit_ratio(self) -> float:
        """Fraction of lookups that were hits; ``0.0`` when nothing was looked up."""
        return self.hits / self.lookups if self.lookups else 0.0


class ManualClock:
    """Deterministic clock that only moves when ``advance`` is called."""

    def __init__(self, start: float = 0.0) -> None:
        if not _is_number(start):
            raise TypeError(f"start must be a number, got {type(start).__name__}")
        if not math.isfinite(start):
            raise ValueError(f"start must be finite, got {start!r}")
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        """Move the clock forward by ``seconds`` (>= 0) and return the new time."""
        if not _is_number(seconds):
            raise TypeError(f"seconds must be a number, got {type(seconds).__name__}")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"seconds must be a finite number >= 0, got {seconds!r}")
        self._now += seconds
        return self._now


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


class TTLCache:
    """Bounded LRU cache whose entries expire after a time-to-live."""

    def __init__(
        self,
        max_size: int,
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
        if not _is_number(now) or not math.isfinite(now):
            raise ValueError(f"clock must return a finite number, got {now!r}")
        return float(now)

    def set(self, key: Hashable, value: Any, ttl: float | None | object = _MISSING) -> None:
        """Store ``value`` under ``key``, marking it most recently used.

        ``ttl`` defaults to the cache's ``default_ttl``; pass ``None`` explicitly
        for an entry that never expires.
        """
        _validate_key(key)
        effective_ttl = self._default_ttl if ttl is _MISSING else _validate_ttl(ttl)
        now = self._now()
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        else:
            self._purge_expired(now)
            if len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = _Entry(value, expires_at)

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` (counting a hit) or ``default`` (a miss)."""
        _validate_key(key)
        entry = self._entries.get(key)
        if entry is not None and entry.is_expired(self._now()):
            del self._entries[key]
            self._expirations += 1
            entry = None
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def delete(self, key: Hashable) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        _validate_key(key)
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        if entry.is_expired(self._now()):
            self._expirations += 1
            return False
        return True

    def __contains__(self, key: object) -> bool:
        """Report whether ``key`` is live without touching recency or counters."""
        _validate_key(key)
        entry = self._entries.get(key)
        return entry is not None and not entry.is_expired(self._now())

    def __len__(self) -> int:
        return len(self.keys())

    def keys(self) -> list[Hashable]:
        """Live keys ordered from least to most recently used."""
        now = self._now()
        return [key for key, entry in self._entries.items() if not entry.is_expired(now)]

    def purge_expired(self) -> int:
        """Drop all expired entries and return how many were removed."""
        return self._purge_expired(self._now())

    def _purge_expired(self, now: float) -> int:
        expired = [key for key, entry in self._entries.items() if entry.is_expired(now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)

    def clear(self) -> None:
        """Remove every entry; counters are kept."""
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


def load_records(cache: TTLCache, records: Iterable[Mapping[str, Any]]) -> int:
    """Insert ``records`` into ``cache`` in order and return how many were loaded.

    Every record is validated first, so a malformed record leaves the cache
    untouched.  Records without a ``ttl`` field use the cache's default TTL.
    """
    if not isinstance(cache, TTLCache):
        raise TypeError(f"cache must be a TTLCache, got {type(cache).__name__}")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    validated: list[tuple[Hashable, Any, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            names = ", ".join(sorted(map(str, unknown)))
            raise ValueError(f"record {index} has unknown fields: {names}")
        for field in ("key", "value"):
            if field not in record:
                raise ValueError(f"record {index} is missing required field {field!r}")
        try:
            key = _validate_key(record["key"])
            ttl = _validate_ttl(record["ttl"]) if "ttl" in record else _MISSING
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        validated.append((key, record["value"], ttl))
    for key, value, ttl in validated:
        cache.set(key, value, ttl)
    return len(validated)
