"""Fixed-window request quota ledger keyed by tenant.

A :class:`QuotaWindowLedger` counts requests per tenant key inside fixed,
epoch-aligned windows of ``window_seconds``: the window containing ``now`` is
``[now - now % window_seconds, that + window_seconds)``.  When a request
arrives in a later window than the one stored for its tenant, the count rolls
over to zero before the request is applied.

Time is always passed in explicitly as integer seconds, so results depend
only on the inputs and never on a wall clock.  Time may not move backwards:
a timestamp earlier than the latest one passed to :meth:`QuotaWindowLedger.record`
raises :class:`QuotaWindowError`, as does any other invalid argument.
"""

from __future__ import annotations

from dataclasses import dataclass


class QuotaWindowError(ValueError):
    """Raised for invalid ledger configuration, arguments or timestamps."""


@dataclass(frozen=True)
class QuotaStatus:
    """Quota usage of one tenant in the window containing a timestamp."""

    tenant: str
    window_start: int
    window_end: int
    limit: int
    used: int

    @property
    def remaining(self) -> int:
        return self.limit - self.used


@dataclass(frozen=True)
class QuotaDecision:
    """Outcome of :meth:`QuotaWindowLedger.record`.

    ``status`` reflects usage after the decision; a rejected request is not
    counted.
    """

    allowed: bool
    requested: int
    status: QuotaStatus


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QuotaWindowError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QuotaWindowError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_tenant(tenant: object) -> str:
    if not isinstance(tenant, str) or not tenant.strip():
        raise QuotaWindowError("tenant must be a non-empty string")
    return tenant


class QuotaWindowLedger:
    """Per-tenant request counter over fixed time windows."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        self.limit = _require_int("limit", limit, 1)
        self.window_seconds = _require_int("window_seconds", window_seconds, 1)
        self._windows: dict[str, tuple[int, int]] = {}
        self._latest_now = 0

    def window_start(self, now: int) -> int:
        """Return the start of the window containing ``now``."""
        now = _require_int("now", now, 0)
        return now - now % self.window_seconds

    def record(self, tenant: str, now: int, count: int = 1) -> QuotaDecision:
        """Try to consume ``count`` requests for ``tenant`` at ``now``.

        The request is all-or-nothing: it is counted only if the whole
        ``count`` fits in the remaining quota of the current window.
        """
        tenant = _require_tenant(tenant)
        count = _require_int("count", count, 1)
        current = self.status(tenant, now)
        self._latest_now = now
        allowed = current.used + count <= self.limit
        if not allowed:
            return QuotaDecision(allowed=False, requested=count, status=current)
        used = current.used + count
        self._windows[tenant] = (current.window_start, used)
        status = QuotaStatus(
            tenant=tenant,
            window_start=current.window_start,
            window_end=current.window_end,
            limit=self.limit,
            used=used,
        )
        return QuotaDecision(allowed=True, requested=count, status=status)

    def status(self, tenant: str, now: int) -> QuotaStatus:
        """Return ``tenant`` usage in the window containing ``now`` without recording."""
        tenant = _require_tenant(tenant)
        start = self._checked_window_start(now)
        stored_start, stored_used = self._windows.get(tenant, (start, 0))
        used = stored_used if stored_start == start else 0
        return QuotaStatus(
            tenant=tenant,
            window_start=start,
            window_end=start + self.window_seconds,
            limit=self.limit,
            used=used,
        )

    def remaining(self, tenant: str, now: int) -> int:
        """Return the requests ``tenant`` may still make in the current window."""
        return self.status(tenant, now).remaining

    def snapshot(self, now: int) -> tuple[QuotaStatus, ...]:
        """Return statuses of tenants with usage in the current window, sorted by tenant."""
        start = self._checked_window_start(now)
        return tuple(
            self.status(tenant, now)
            for tenant in sorted(self._windows)
            if self._windows[tenant][0] == start
        )

    def _checked_window_start(self, now: int) -> int:
        start = self.window_start(now)
        if now < self._latest_now:
            raise QuotaWindowError(
                f"now must not move backwards: {now} < {self._latest_now}"
            )
        return start
