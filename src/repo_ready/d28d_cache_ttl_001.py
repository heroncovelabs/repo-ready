"""In-memory LRU cache with per-entry TTL, injected clock and hit/miss counters.

Pure standard library.  :class:`LRUTTLCache` stores hashable keys with
arbitrary values.

- ``max_size``: maximum number of live entries (positive int).  When a new
  key is inserted into a full cache the least recently used entry is evicted.
- ``default_ttl``: default lifetime in seconds for entries (non-negative
  number, or ``None`` meaning entries never expire unless a per-entry ttl is
  given).  A ttl of ``0`` expires the entry immediately.
- ``clock``: zero-argument callable returning the current time as a number of
  seconds.  Injecting it makes expiry fully deterministic in tests.

An entry put at time ``t`` with ttl ``ttl`` expires at ``t + ttl``; it is
considered expired once ``clock() >= expires_at``.  Expired entries are
removed lazily on access and counted as misses.

Statistics are exposed through :meth:`LRUTTLCache.stats` as a frozen
:class:`CacheStats` with ``hits``, ``misses``, ``evictions`` and ``expirations``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

__all__ = [
    "CacheStats",
    "LRUTTLCache",
]

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache counters and occupancy."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_size: int


def _validate_ttl(ttl: object, field: str) -> float | None:
    if ttl is None:
        return None
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
        raise ValueError(f"{field} must be a number or None, got {ttl!r}")
    if ttl != ttl or ttl < 0:
        raise ValueError(f"{field} must be >= 0, got {ttl!r}")
    return float(ttl)


class LRUTTLCache(Generic[K, V]):
    """Least-recently-used cache with optional per-entry time-to-live."""

    def __init__(
        self,
        max_size: int,
        *,
        default_ttl: float | None = None,
        clock: Callable[[], float],
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise ValueError(f"max_size must be an int, got {max_size!r}")
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size!r}")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self._max_size = max_size
        self._default_ttl = _validate_ttl(default_ttl, "default_ttl")
        self._clock = clock
        # key -> (value, expires_at or None); order = recency (last = most recent)
        self._entries: OrderedDict[K, tuple[V, float | None]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    def _now(self) -> float:
        now = self._clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or now != now:
            raise ValueError(f"clock must return a number, got {now!r}")
        return float(now)

    def _check_key(self, key: Any) -> None:
        if not isinstance(key, Hashable):
            raise ValueError(f"key must be hashable, got {key!r}")

    def _purge_if_expired(self, key: K, now: float) -> bool:
        _, expires_at = self._entries[key]
        if expires_at is not None and now >= expires_at:
            del self._entries[key]
            self._expirations += 1
            return True
        return False

    def get(self, key: K, default: Any = None) -> Any:
        """Return the live value for ``key`` (a hit) or ``default`` (a miss)."""
        self._check_key(key)
        now = self._now()
        if key not in self._entries or self._purge_if_expired(key, now):
            self._misses += 1
            return default
        self._entries.move_to_end(key)
        self._hits += 1
        return self._entries[key][0]

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``.

        ``ttl`` overrides ``default_ttl`` for this entry; ``None`` uses the
        default.  Inserting a new key into a full cache evicts the least
        recently used entry.
        """
        self._check_key(key)
        effective_ttl = self._default_ttl if ttl is None else _validate_ttl(ttl, "ttl")
        now = self._now()
        expires_at = None if effective_ttl is None else now + effective_ttl
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self._max_size:
            self._purge_expired(now)
            if len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
        self._entries[key] = (value, expires_at)

    def _purge_expired(self, now: float) -> None:
        for key in list(self._entries):
            self._purge_if_expired(key, now)

    def delete(self, key: K) -> bool:
        """Remove ``key``; return ``True`` if a live or expired entry was removed."""
        self._check_key(key)
        return self._entries.pop(key, None) is not None

    def __contains__(self, key: object) -> bool:
        """Membership test without touching recency or counters."""
        if key not in self._entries:
            return False
        _, expires_at = self._entries[key]  # type: ignore[index]
        return expires_at is None or self._now() < expires_at

    def __len__(self) -> int:
        """Number of stored entries, including any not yet purged as expired."""
        return len(self._entries)

    def clear(self) -> None:
        """Remove all entries; counters are preserved."""
        self._entries.clear()

    def stats(self) -> CacheStats:
        """Return a snapshot of the counters and current size."""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self._entries),
            max_size=self._max_size,
        )
