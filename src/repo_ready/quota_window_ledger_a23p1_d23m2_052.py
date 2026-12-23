"""Fixed-window request quota ledger keyed by tenant.

Time is supplied by the caller as an integer tick (seconds, milliseconds, or
any other unit), so results never depend on the wall clock. Windows are the
half-open intervals ``[origin + k * window_size, origin + (k + 1) * window_size)``
and are shared by all tenants. A tenant's count rolls over to zero when it is
first seen in a later window; unused quota does not carry over.

A request is admitted only if its whole cost fits in the remaining quota.
Rejected requests consume nothing. A timestamp belonging to a window earlier
than the latest one a tenant has consumed in raises ``ValueError``, because the
counts for that window are no longer retained; out-of-order timestamps within
the current window are accepted.

The ledger is in-memory and not thread-safe; callers sharing an instance across
threads must serialise access.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaStatus:
    """Snapshot of one tenant's quota in the window containing a timestamp.

    ``allowed`` answers whether the requested cost was admitted (``consume``)
    or would be admitted (``peek``). ``used`` and ``remaining`` describe the
    window after the call. ``reset_at`` is the first tick of the next window.
    """

    tenant: str
    allowed: bool
    limit: int
    used: int
    remaining: int
    window_start: int
    reset_at: int


class QuotaWindowLedger:
    """Count requests per tenant in fixed windows of ``window_size`` ticks."""

    def __init__(self, limit: int, window_size: int, origin: int = 0) -> None:
        _require_int("limit", limit, minimum=0)
        _require_int("window_size", window_size, minimum=1)
        _require_int("origin", origin)
        self._limit = limit
        self._window_size = window_size
        self._origin = origin
        # tenant -> (window_start, used); only the latest window is retained.
        self._windows: dict[str, tuple[int, int]] = {}

    def consume(self, tenant: str, now: int, cost: int = 1) -> QuotaStatus:
        """Record ``cost`` requests for ``tenant`` at ``now`` if they fit."""
        window_start, used = self._locate(tenant, now, cost)
        allowed = cost <= self._limit - used
        if allowed:
            used += cost
        self._windows[tenant] = (window_start, used)
        return self._status(tenant, allowed, window_start, used)

    def peek(self, tenant: str, now: int, cost: int = 1) -> QuotaStatus:
        """Report the quota for ``tenant`` at ``now`` without changing state."""
        window_start, used = self._locate(tenant, now, cost)
        return self._status(tenant, cost <= self._limit - used, window_start, used)

    def _locate(self, tenant: str, now: int, cost: int) -> tuple[int, int]:
        """Validate a request and return its window start and current count."""
        if not isinstance(tenant, str):
            raise TypeError(f"tenant must be str, not {type(tenant).__name__}")
        if not tenant:
            raise ValueError("tenant must not be empty")
        _require_int("now", now)
        _require_int("cost", cost, minimum=1)

        window_start = now - (now - self._origin) % self._window_size
        stored = self._windows.get(tenant)
        if stored is None or window_start > stored[0]:
            return window_start, 0
        if window_start < stored[0]:
            raise ValueError(
                f"now={now} is before the current window for tenant {tenant!r}, "
                f"which starts at {stored[0]}"
            )
        return stored

    def _status(
        self, tenant: str, allowed: bool, window_start: int, used: int
    ) -> QuotaStatus:
        return QuotaStatus(
            tenant=tenant,
            allowed=allowed,
            limit=self._limit,
            used=used,
            remaining=self._limit - used,
            window_start=window_start,
            reset_at=window_start + self._window_size,
        )


def _require_int(name: str, value: int, minimum: int | None = None) -> None:
    """Reject non-integers (including ``bool``) and values below ``minimum``."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
