"""In-memory LRU + TTL cache with injected clock, counters and size limits.

Pure standard library.  :class:`LRUTTLCache` stores key/value pairs and
evicts entries in two ways:

- **TTL**: an entry stored with a time-to-live expires once the injected
  ``clock`` reaches ``stored_at + ttl``.  Expired entries are never returned
  and are removed lazily on access or eagerly when space is needed.
- **LRU**: when storing a new key would exceed ``max_size``, the least
  recently used live entry is evicted.  Expired entries are purged before
  any live entry is evicted.

The clock is any zero-argument callable returning a number of seconds, so
tests can inject a deterministic clock.  Counters (:attr:`hits`,
:attr:`misses`, :attr:`expirations`, :attr:`evictions`) are exposed through
:meth:`LRUTTLCache.stats`.

Boundary rules:

- ``ttl`` must be a positive finite number, or ``None`` for no expiry;
- an entry is expired when ``now >= expires_at`` (exact expiry is a miss);
- ``max_size`` must be a positive integer.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

__all__ = ["CacheStats", "LRUTTLCache"]

_MISSING = object()


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters and occupancy."""

    size: int
    max_size: int
    hits: int
    misses: int
    expirations: int
    evictions: int


def _validate_max_size(max_size: object) -> int:
    if isinstance(max_size, bool) or not isinstance(max_size, int):
        raise ValueError(f"max_size must be a positive integer, got {max_size!r}")
    if max_size < 1:
        raise ValueError(f"max_size must be a positive integer, got {max_size!r}")
    return max_size


def _validate_ttl(ttl: object, field: str) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise ValueError(f"{field} must be a positive number or None, got {ttl!r}")
    value = float(ttl)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number, got {ttl!r}")
    return value


class LRUTTLCache:
    """A bounded least-recently-used cache whose entries expire after a TTL."""

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Callable[[], float],
    ) -> None:
        self._max_size = _validate_max_size(max_size)
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        if not callable(clock):
            raise ValueError("clock must be a callable returning seconds")
        self._clock = clock
        # key -> (value, expires_at or None); ordered from LRU to MRU.
        self._entries: OrderedDict[Hashable, tuple[Any, float | None]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.expirations = 0
        self.evictions = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def default_ttl(self) -> float | None:
        return self._default_ttl

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _check_key(key: object) -> Hashable:
        try:
            hash(key)
        except TypeError:
            raise ValueError(f"cache key must be hashable, got {key!r}") from None
        return key  # type: ignore[return-value]

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError(f"clock must return a finite number, got {now!r}")
        return float(now)

    def _is_expired(self, expires_at: float | None, now: float) -> bool:
        return expires_at is not None and now >= expires_at

    def _purge_expired(self, now: float) -> None:
        for key in [k for k, (_, exp) in self._entries.items() if self._is_expired(exp, now)]:
            del self._entries[key]
            self.expirations += 1

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the live value for ``key`` and mark it most recently used.

        Counts a hit or a miss.  Expired entries are removed and count as a
        miss plus an expiration.
        """
        key = self._check_key(key)
        now = self._now()
        entry = self._entries.get(key, _MISSING)
        if entry is _MISSING:
            self.misses += 1
            return default
        value, expires_at = entry
        if self._is_expired(expires_at, now):
            del self._entries[key]
            self.expirations += 1
            self.misses += 1
            return default
        self._entries.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``.

        ``ttl`` overrides ``default_ttl`` for this entry; ``None`` uses the
        default.  Storing an existing key replaces it and refreshes its
        recency and expiry.  Evicts the least recently used live entry when
        the cache is full.
        """
        key = self._check_key(key)
        effective_ttl = self._default_ttl if ttl is None else _validate_ttl(ttl, "ttl")
        now = self._now()
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            del self._entries[key]
        elif len(self._entries) >= self._max_size:
            self._purge_expired(now)
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self.evictions += 1
        self._entries[key] = (value, expires_at)

    def delete(self, key: Hashable) -> bool:
        """Remove ``key`` if present (live or not); return whether it existed."""
        key = self._check_key(key)
        return self._entries.pop(key, _MISSING) is not _MISSING

    def __contains__(self, key: object) -> bool:
        key = self._check_key(key)
        entry = self._entries.get(key, _MISSING)
        if entry is _MISSING:
            return False
        return not self._is_expired(entry[1], self._now())

    def purge(self) -> int:
        """Remove all expired entries now; return how many were removed."""
        before = self.expirations
        self._purge_expired(self._now())
        return self.expirations - before

    def clear(self) -> None:
        """Remove all entries; counters are kept."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        """Return a snapshot of counters and occupancy."""
        return CacheStats(
            size=len(self._entries),
            max_size=self._max_size,
            hits=self.hits,
            misses=self.misses,
            expirations=self.expirations,
            evictions=self.evictions,
        )
