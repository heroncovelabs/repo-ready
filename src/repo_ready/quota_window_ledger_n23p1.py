"""Fixed-window request quota ledger keyed by tenant.

A :class:`QuotaWindowLedger` divides time into fixed windows of
``window_seconds`` aligned to ``origin``: the window containing timestamp
``t`` starts at ``origin + floor((t - origin) / window_seconds) *
window_seconds``.  Each tenant key has its own counter for its current
window; any timestamp in a later window sees a fresh, zero count, so
rollover depends only on the supplied timestamps, never on the wall clock.

:meth:`QuotaWindowLedger.record` admits a request when its cost fits in the
remaining quota and returns a :class:`QuotaDecision`; rejected requests are
not counted.  :meth:`QuotaWindowLedger.status` and
:meth:`QuotaWindowLedger.snapshot` report usage and remaining quota without
mutating the ledger.  Timestamps that fall in a window earlier than a
tenant's current window are rejected, as are malformed keys, costs and
timestamps; every invalid input raises :class:`QuotaLedgerError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Timestamp = int | float


class QuotaLedgerError(ValueError):
    """Raised for invalid ledger configuration, keys, costs or timestamps."""


@dataclass(frozen=True)
class QuotaStatus:
    """Usage of one tenant in the window ``[window_start, window_end)``."""

    tenant: str
    window_start: Timestamp
    window_end: Timestamp
    used: int
    limit: int

    @property
    def remaining(self) -> int:
        return self.limit - self.used


@dataclass(frozen=True)
class QuotaDecision:
    """Outcome of :meth:`QuotaWindowLedger.record`."""

    allowed: bool
    cost: int
    status: QuotaStatus


@dataclass
class _WindowCount:
    window_start: Timestamp
    used: int


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QuotaLedgerError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise QuotaLedgerError(f"{name} must be positive, got {value}")
    return value


def _check_timestamp(name: str, value: object) -> Timestamp:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuotaLedgerError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise QuotaLedgerError(f"{name} must be finite, got {value}")
    return value


def _check_tenant(tenant: object) -> str:
    if not isinstance(tenant, str) or not tenant.strip():
        raise QuotaLedgerError("tenant must be a non-empty string")
    return tenant


class QuotaWindowLedger:
    """Per-tenant fixed-window request counter with a shared limit."""

    def __init__(self, limit: int, window_seconds: int, origin: Timestamp = 0) -> None:
        self._limit = _check_positive_int("limit", limit)
        self._window_seconds = _check_positive_int("window_seconds", window_seconds)
        self._origin = _check_timestamp("origin", origin)
        self._counts: dict[str, _WindowCount] = {}

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_seconds(self) -> int:
        return self._window_seconds

    def window_start(self, timestamp: Timestamp) -> Timestamp:
        """Return the start of the fixed window containing ``timestamp``."""
        timestamp = _check_timestamp("timestamp", timestamp)
        index = math.floor((timestamp - self._origin) / self._window_seconds)
        return self._origin + index * self._window_seconds

    def status(self, tenant: str, timestamp: Timestamp) -> QuotaStatus:
        """Report ``tenant``'s usage in the window containing ``timestamp``."""
        tenant = _check_tenant(tenant)
        start = self.window_start(timestamp)
        return self._status(tenant, start, self._used_in(tenant, start))

    def record(self, tenant: str, timestamp: Timestamp, cost: int = 1) -> QuotaDecision:
        """Count a request of ``cost`` units if it fits in the remaining quota."""
        tenant = _check_tenant(tenant)
        cost = _check_positive_int("cost", cost)
        start = self.window_start(timestamp)
        used = self._used_in(tenant, start)
        allowed = used + cost <= self._limit
        if allowed:
            used += cost
            self._counts[tenant] = _WindowCount(start, used)
        return QuotaDecision(allowed, cost, self._status(tenant, start, used))

    def snapshot(self, timestamp: Timestamp) -> tuple[QuotaStatus, ...]:
        """Report every known tenant at ``timestamp``, sorted by tenant key."""
        start = self.window_start(timestamp)
        return tuple(
            self._status(tenant, start, self._used_in(tenant, start))
            for tenant in sorted(self._counts)
        )

    def _used_in(self, tenant: str, start: Timestamp) -> int:
        count = self._counts.get(tenant)
        if count is None or start > count.window_start:
            return 0
        if start < count.window_start:
            raise QuotaLedgerError(
                f"timestamp for tenant {tenant!r} falls in window {start}, "
                f"before its current window {count.window_start}"
            )
        return count.used

    def _status(self, tenant: str, start: Timestamp, used: int) -> QuotaStatus:
        return QuotaStatus(tenant, start, start + self._window_seconds, used, self._limit)
