"""In-memory LRU cache with per-entry time-to-live (variant d28d-081).

:class:`TTLCache` holds at most ``max_size`` entries.  Each entry may carry a
time-to-live; an entry whose expiry time has been reached (``now >=
expires_at``) is treated as absent and removed lazily.  When a new key is
inserted into a full cache, expired entries are purged first and then the
least recently used entry is evicted.

Time comes from an injectable ``clock`` callable returning seconds as a real
number, so tests can drive expiry deterministically.  Hit, miss, eviction and
expiration counters are exposed through :meth:`TTLCache.stats`.

Keys are non-empty strings.  Iteration order (:meth:`TTLCache.keys`) is always
least recently used first.  Error messages name the offending argument but
never echo cached values.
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
    def hit_ratio(self) -> float:
        """Return hits / (hits + misses), or ``0.0`` before any lookup."""
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0


@dataclass(frozen=True)
class _Entry:
    value: Any
    expires_at: float | None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


class TTLCache:
    """Bounded LRU cache whose entries expire after an optional TTL."""

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise TypeError("max_size must be an int")
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._max_size = max_size
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for ``key`` and mark it most recently used.

        Missing or expired keys count as a miss and return ``default``.
        """
        _validate_key(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is not None and entry.is_expired(now):
            del self._entries[key]
            self._expirations += 1
            entry = None
        if entry is None:
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key`` as the most recently used entry.

        ``ttl`` overrides ``default_ttl``; when both are ``None`` the entry
        never expires.
        """
        _validate_key(key)
        ttl = _validate_ttl(ttl, "ttl")
        if ttl is None:
            ttl = self._default_ttl
        now = self._now()
        expires_at = None if ttl is None else now + ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._max_size:
            self._purge(now)
            if len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = _Entry(value, expires_at)

    def delete(self, key: str) -> bool:
        """Remove ``key``; return whether a live entry was removed."""
        _validate_key(key)
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        if entry.is_expired(self._now()):
            self._expirations += 1
            return False
        return True

    def purge_expired(self) -> int:
        """Remove all expired entries and return how many were removed."""
        return self._purge(self._now())

    def keys(self) -> list[str]:
        """Return live keys, least recently used first."""
        self.purge_expired()
        return list(self._entries)

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        """Return a snapshot of the counters after purging expired entries."""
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
        """Report whether ``key`` is live without touching LRU order or stats."""
        if not isinstance(key, str):
            return False
        entry = self._entries.get(key)
        return entry is not None and not entry.is_expired(self._now())

    def __len__(self) -> int:
        self.purge_expired()
        return len(self._entries)

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise TypeError("clock must return a real number")
        if not math.isfinite(now):
            raise ValueError("clock must return a finite number")
        return float(now)

    def _purge(self, now: float) -> int:
        expired = [key for key, entry in self._entries.items() if entry.is_expired(now)]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
        return len(expired)


def cache_from_records(
    records: Iterable[Mapping[str, Any]],
    max_size: int,
    *,
    default_ttl: float | None = None,
    clock: Clock = time.monotonic,
) -> TTLCache:
    """Build a cache from mappings with ``key``, ``value`` and optional ``ttl``.

    Records are inserted in order, so later records win on duplicate keys and
    the LRU order follows the input.  Raises ``TypeError`` or ``ValueError``
    naming the index of the first malformed record.
    """
    cache = TTLCache(max_size, default_ttl=default_ttl, clock=clock)
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        if "key" not in record or "value" not in record:
            raise ValueError(f"record {index} must have 'key' and 'value'")
        try:
            cache.set(record["key"], record["value"], record.get("ttl"))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return cache


def _validate_key(key: object) -> None:
    if not isinstance(key, str):
        raise TypeError("key must be a str")
    if not key:
        raise ValueError("key must be non-empty")


def _validate_ttl(ttl: object, name: str) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise TypeError(f"{name} must be a real number or None")
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError(f"{name} must be a finite number > 0")
    return float(ttl)
