"""In-memory LRU + TTL cache with injectable clock and hit/miss counters.

``TtlLruCache`` keeps at most ``max_size`` entries.  Each entry may carry a
time-to-live in seconds; an entry is expired once ``clock()`` reaches its
deadline.  When the cache is full, the least recently used live entry is
evicted.  Expired entries are purged lazily on access and before eviction
decisions, so ``len()`` never counts entries that have already expired.

The clock is injected as a zero-argument callable returning seconds as a
number, which keeps behaviour fully deterministic in tests.  Only the
standard library is used.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

__all__ = [
    "CacheStats",
    "TtlLruCache",
    "validate_max_size",
    "validate_ttl",
]

K = TypeVar("K")
V = TypeVar("V")

def validate_max_size(max_size: object) -> int:
    """Return ``max_size`` if it is a positive integer (bools are rejected)."""
    if isinstance(max_size, bool) or not isinstance(max_size, int):
        raise ValueError("max_size must be an integer")
    if max_size < 1:
        raise ValueError("max_size must be at least 1")
    return max_size


def validate_ttl(ttl: object) -> float:
    """Return ``ttl`` as a float if it is a finite, positive number of seconds."""
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise ValueError("ttl must be a real number of seconds")
    value = float(ttl)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("ttl must be a finite number greater than 0")
    return value


@dataclass(frozen=True)
class CacheStats:
    """Immutable snapshot of cache counters."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int


@dataclass
class _Entry(Generic[V]):
    value: V
    # Absolute deadline on the injected clock; ``None`` means never expires.
    deadline: float | None


class TtlLruCache(Generic[K, V]):
    """Bounded LRU cache whose entries can expire after a TTL.

    ``clock`` is a required zero-argument callable returning a real number of
    seconds, so callers always choose their time source explicitly.
    ``default_ttl`` applies to ``set`` calls that omit ``ttl``.
    """

    def __init__(
        self,
        max_size: int,
        clock: Callable[[], float],
        default_ttl: float | None = None,
    ) -> None:
        self._max_size = validate_max_size(max_size)
        if not callable(clock):
            raise ValueError("clock must be callable")
        self._clock = clock
        self._default_ttl = None if default_ttl is None else validate_ttl(default_ttl)
        self._entries: OrderedDict[K, _Entry[V]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or math.isnan(now):
            raise ValueError("clock must return a real number")
        return float(now)

    @staticmethod
    def _check_key(key: object) -> None:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("key must be hashable") from exc

    def _is_expired(self, entry: _Entry[V], now: float) -> bool:
        return entry.deadline is not None and now >= entry.deadline

    def _purge_expired(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if self._is_expired(entry, now)]
        for key in expired:
            del self._entries[key]
            self._expirations += 1

    def get(self, key: K, default: object = None) -> object:
        """Return the live value for ``key`` and mark it most recently used.

        Counts a hit or a miss.  Returns ``default`` on a miss.
        """
        self._check_key(key)
        now = self._now()
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return default
        if self._is_expired(entry, now):
            del self._entries[key]
            self._expirations += 1
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return entry.value

    def set(self, key: K, value: V, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``, evicting the LRU entry if full.

        ``ttl`` overrides ``default_ttl``; ``None`` for both means no expiry.
        """
        self._check_key(key)
        effective_ttl = self._default_ttl if ttl is None else validate_ttl(ttl)
        now = self._now()
        deadline = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries.move_to_end(key)
            self._entries[key] = _Entry(value, deadline)
            return
        self._purge_expired(now)
        while len(self._entries) >= self._max_size:
            self._entries.popitem(last=False)
            self._evictions += 1
        self._entries[key] = _Entry(value, deadline)

    def delete(self, key: K) -> bool:
        """Remove ``key`` if present; return whether it was removed."""
        self._check_key(key)
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        """Remove all entries. Counters are preserved."""
        self._entries.clear()

    def __contains__(self, key: object) -> bool:
        self._check_key(key)
        entry = self._entries.get(key)  # type: ignore[arg-type]
        return entry is not None and not self._is_expired(entry, self._now())

    def __len__(self) -> int:
        self._purge_expired(self._now())
        return len(self._entries)

    def keys(self) -> list[K]:
        """Return live keys from least to most recently used."""
        now = self._now()
        return [key for key, entry in self._entries.items() if not self._is_expired(entry, now)]

    def stats(self) -> CacheStats:
        """Return a snapshot of counters, purging expired entries first."""
        size = len(self)
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=size,
            max_size=self._max_size,
        )
