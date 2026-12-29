"""Sliding-window retry budgets with deterministic circuit-open transitions.

A service's retry ratio is ``retries / attempts`` over the attempts whose
timestamps fall in the window ``(now - window_seconds, now]``. An
:class:`ErrorBudget` declares the maximum tolerated ratio, the minimum number
of attempts needed before the ratio is trusted, and a cooldown after which an
open circuit is probed again.

Circuit states and transitions (evaluated only by
:meth:`RetryBudgetTracker.status`, never by wall-clock time):

- ``closed`` -> ``open``: enough attempts in the window and the ratio exceeds
  ``max_retry_ratio``.
- ``open`` -> ``half_open``: ``cooldown_seconds`` have elapsed since opening.
- ``half_open`` -> ``closed``: enough attempts and the ratio is within budget.
- ``half_open`` -> ``open``: enough attempts and the ratio exceeds budget.
- ``half_open`` stays unchanged while fewer than ``min_samples`` attempts
  have been observed since the circuit opened.

Timestamps are seconds as finite non-negative ``int``/``float`` values. Status
queries must use non-decreasing ``now`` values per tracker; this keeps the
state machine replayable and lets old attempts be pruned safely.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"
STATES: Tuple[str, ...] = (CLOSED, OPEN, HALF_OPEN)


def _check_service(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _check_seconds(value: object, field: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} is too large") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if number < 0 or (number == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be {bound}")
    return number


def _check_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class RetryAttempt:
    """One observed request attempt for a service."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        object.__setattr__(
            self, "timestamp", _check_seconds(self.timestamp, "timestamp", allow_zero=True)
        )
        _check_bool(self.is_retry, "is_retry")


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service."""

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_samples: int
    cooldown_seconds: float

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError(
                f"max_retry_ratio must be a real number, got {type(ratio).__name__}"
            )
        ratio = float(ratio)
        if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
            raise ValueError("max_retry_ratio must be in the interval (0, 1]")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(
            self,
            "window_seconds",
            _check_seconds(self.window_seconds, "window_seconds", allow_zero=False),
        )
        samples = self.min_samples
        if isinstance(samples, bool) or not isinstance(samples, int):
            raise TypeError(
                f"min_samples must be an int, got {type(samples).__name__}"
            )
        if samples < 1:
            raise ValueError("min_samples must be at least 1")
        object.__setattr__(
            self,
            "cooldown_seconds",
            _check_seconds(self.cooldown_seconds, "cooldown_seconds", allow_zero=True),
        )


@dataclass(frozen=True)
class ServiceStatus:
    """Circuit state and window statistics for one service at a point in time."""

    service: str
    state: str
    window_attempts: int
    window_retries: int
    retry_ratio: float
    opened_at: float | None


def _count(entries: List[Tuple[float, bool]]) -> Tuple[int, int]:
    return len(entries), sum(1 for _, is_retry in entries if is_retry)


def _over_budget(total: int, retries: int, budget: ErrorBudget) -> bool:
    return total >= budget.min_samples and retries / total > budget.max_retry_ratio


@dataclass
class _ServiceState:
    budget: ErrorBudget
    attempts: Deque[Tuple[float, bool]]
    state: str = CLOSED
    opened_at: float | None = None


class RetryBudgetTracker:
    """Tracks retry ratios per service against their error budgets."""

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._services: Dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"budgets must contain ErrorBudget, got {type(budget).__name__}"
                )
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget, deque())
        self._last_now: float | None = None

    @property
    def services(self) -> Tuple[str, ...]:
        """Configured service names in sorted order."""
        return tuple(sorted(self._services))

    def record(self, attempt: RetryAttempt) -> None:
        """Record one attempt. Its service must have a configured budget."""
        if not isinstance(attempt, RetryAttempt):
            raise TypeError(
                f"attempt must be a RetryAttempt, got {type(attempt).__name__}"
            )
        entry = self._services.get(attempt.service)
        if entry is None:
            raise ValueError(f"no error budget configured for {attempt.service!r}")
        entry.attempts.append((attempt.timestamp, attempt.is_retry))

    def status(self, service: str, now: object) -> ServiceStatus:
        """Return the circuit state of ``service`` at time ``now``.

        Applies any due state transition and updates the stored state.
        """
        _check_service(service, "service")
        now_value = _check_seconds(now, "now", allow_zero=True)
        if self._last_now is not None and now_value < self._last_now:
            raise ValueError("now must not decrease between status queries")
        entry = self._services.get(service)
        if entry is None:
            raise ValueError(f"no error budget configured for {service!r}")
        self._last_now = now_value
        budget = entry.budget

        # Prune attempts that have left the window for good.
        cutoff = now_value - budget.window_seconds
        while entry.attempts and entry.attempts[0][0] <= cutoff:
            entry.attempts.popleft()
        in_window = [
            (ts, is_retry)
            for ts, is_retry in entry.attempts
            if cutoff < ts <= now_value
        ]

        # Sequential checks so one call can apply several transitions.
        if entry.state == CLOSED:
            total, retries = _count(in_window)
            if _over_budget(total, retries, budget):
                entry.state = OPEN
                entry.opened_at = now_value
        if entry.state == OPEN:
            assert entry.opened_at is not None
            if now_value - entry.opened_at >= budget.cooldown_seconds:
                entry.state = HALF_OPEN
        if entry.state == HALF_OPEN:
            # The probe judges only traffic observed since the circuit opened.
            assert entry.opened_at is not None
            probe = [(ts, r) for ts, r in in_window if ts > entry.opened_at]
            p_total, p_retries = _count(probe)
            if p_total >= budget.min_samples:
                if _over_budget(p_total, p_retries, budget):
                    entry.state = OPEN
                    entry.opened_at = now_value
                else:
                    entry.state = CLOSED
                    entry.opened_at = None

        total, retries = _count(in_window)
        ratio = retries / total if total else 0.0

        return ServiceStatus(
            service=service,
            state=entry.state,
            window_attempts=total,
            window_retries=retries,
            retry_ratio=ratio,
            opened_at=entry.opened_at,
        )

    def snapshot(self, now: object) -> Tuple[ServiceStatus, ...]:
        """Return the status of every configured service, sorted by name."""
        return tuple(self.status(name, now) for name in self.services)
