"""Fixed-window request quota ledger keyed by tenant.

Time is divided into consecutive windows of ``window_seconds`` starting at
``origin``: window ``n`` covers ``[origin + n * window_seconds,
origin + (n + 1) * window_seconds)``.  Each tenant key has at most ``limit``
request units per window.

:meth:`QuotaWindowLedger.consume` admits a request only if it fits in the
tenant's remaining quota; denied requests are not counted.  When a timestamp
falls in a later window than the tenant's last recorded one, the count rolls
over to zero before the request is evaluated.  Timestamps earlier than a
tenant's current window are rejected, so the ledger never rewrites history.

The ledger keeps no wall-clock state: every result depends only on the
arguments passed in, which makes it fully deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Timestamp = int | float


class QuotaLedgerError(ValueError):
    """Raised for invalid configuration, keys, timestamps or costs."""


@dataclass(frozen=True)
class QuotaStatus:
    """Usage of one tenant key within one window."""

    key: str
    window_start: Timestamp
    window_end: Timestamp
    used: int
    limit: int

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit


@dataclass(frozen=True)
class QuotaDecision:
    """Outcome of a :meth:`QuotaWindowLedger.consume` call."""

    allowed: bool
    cost: int
    status: QuotaStatus


@dataclass
class _WindowCount:
    index: int
    used: int


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QuotaLedgerError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise QuotaLedgerError(f"{name} must be positive, got {value}")
    return value


def _validate_timestamp(name: str, value: object) -> Timestamp:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuotaLedgerError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise QuotaLedgerError(f"{name} must be finite, got {value}")
    return value


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise QuotaLedgerError(f"key must be a str, got {type(key).__name__}")
    if not key.strip():
        raise QuotaLedgerError("key must be a non-empty string")
    return key


class QuotaWindowLedger:
    """Tracks per-tenant request counts in fixed time windows."""

    def __init__(self, limit: int, window_seconds: int, origin: Timestamp = 0) -> None:
        self._limit = _validate_positive_int("limit", limit)
        self._window_seconds = _validate_positive_int("window_seconds", window_seconds)
        self._origin = _validate_timestamp("origin", origin)
        self._counts: dict[str, _WindowCount] = {}

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_seconds(self) -> int:
        return self._window_seconds

    @property
    def origin(self) -> Timestamp:
        return self._origin

    def window_index(self, timestamp: Timestamp) -> int:
        """Return the index of the window containing ``timestamp``."""
        timestamp = _validate_timestamp("timestamp", timestamp)
        if timestamp < self._origin:
            raise QuotaLedgerError(
                f"timestamp {timestamp} is before ledger origin {self._origin}"
            )
        return int((timestamp - self._origin) // self._window_seconds)

    def window_bounds(self, timestamp: Timestamp) -> tuple[Timestamp, Timestamp]:
        """Return the ``[start, end)`` bounds of the window containing ``timestamp``."""
        return self._bounds(self.window_index(timestamp))

    def consume(self, key: str, timestamp: Timestamp, cost: int = 1) -> QuotaDecision:
        """Charge ``cost`` units to ``key`` if they fit in the current window."""
        key = _validate_key(key)
        cost = _validate_positive_int("cost", cost)
        index = self._checked_index(key, timestamp)
        entry = self._counts.get(key)
        if entry is None or entry.index != index:
            entry = _WindowCount(index=index, used=0)
            self._counts[key] = entry
        allowed = entry.used + cost <= self._limit
        if allowed:
            entry.used += cost
        return QuotaDecision(
            allowed=allowed, cost=cost, status=self._status(key, index, entry.used)
        )

    def status(self, key: str, timestamp: Timestamp) -> QuotaStatus:
        """Report usage for ``key`` at ``timestamp`` without changing the ledger."""
        key = _validate_key(key)
        index = self._checked_index(key, timestamp)
        entry = self._counts.get(key)
        used = entry.used if entry is not None and entry.index == index else 0
        return self._status(key, index, used)

    def remaining(self, key: str, timestamp: Timestamp) -> int:
        """Return how many units ``key`` may still consume at ``timestamp``."""
        return self.status(key, timestamp).remaining

    def snapshot(self, timestamp: Timestamp) -> tuple[QuotaStatus, ...]:
        """Return statuses of keys with usage in the window of ``timestamp``.

        Results are sorted by key.  Keys whose last recorded window is not
        the window of ``timestamp`` are omitted.
        """
        index = self.window_index(timestamp)
        return tuple(
            self._status(key, index, entry.used)
            for key, entry in sorted(self._counts.items())
            if entry.index == index
        )

    def _checked_index(self, key: str, timestamp: Timestamp) -> int:
        index = self.window_index(timestamp)
        entry = self._counts.get(key)
        if entry is not None and index < entry.index:
            start, _ = self._bounds(entry.index)
            raise QuotaLedgerError(
                f"timestamp {timestamp} for key {key!r} is before its current "
                f"window starting at {start}"
            )
        return index

    def _bounds(self, index: int) -> tuple[Timestamp, Timestamp]:
        start = self._origin + index * self._window_seconds
        return start, start + self._window_seconds

    def _status(self, key: str, index: int, used: int) -> QuotaStatus:
        start, end = self._bounds(index)
        return QuotaStatus(
            key=key, window_start=start, window_end=end, used=used, limit=self._limit
        )
