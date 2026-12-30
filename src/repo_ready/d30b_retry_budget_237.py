"""Sliding-window retry budget tracking with deterministic circuit transitions.

Each service has an :class:`ErrorBudget` that caps the share of retried
requests inside a sliding time window.  :class:`RetryBudgetTracker` consumes
observations in timestamp order and opens the circuit for a service when its
retry ratio exceeds the budget, closing it again once the ratio drops back to
or below the budget.  Every state change is recorded as a
:class:`CircuitTransition`.

The window for an observation at time ``t`` covers the half-open interval
``(t - window_seconds, t]``.  Ratios are ``retries / total``; a window with
fewer than ``min_requests`` requests never opens the circuit.

Only the standard library is used.  Invalid input raises ``TypeError`` for
wrong types and ``ValueError`` for out-of-range or inconsistent values.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "CircuitState",
    "CircuitTransition",
    "ErrorBudget",
    "RetryBudgetStatus",
    "RetryBudgetTracker",
]


class CircuitState(str, Enum):
    """Circuit state for a service."""

    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is the allowed share of retries in ``[0, 1]``,
    ``window_seconds`` the sliding window length (> 0) and ``min_requests``
    the minimum number of requests needed before the budget is enforced.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.service, str) or not self.service.strip():
            raise ValueError("service must be a non-empty string")
        if not _is_real(self.max_retry_ratio):
            raise TypeError("max_retry_ratio must be a real number")
        if not math.isfinite(self.max_retry_ratio) or not 0.0 <= self.max_retry_ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        if not _is_real(self.window_seconds):
            raise TypeError("window_seconds must be a real number")
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be a finite number > 0")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be >= 1")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change for ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    from_state: CircuitState
    to_state: CircuitState


@dataclass(frozen=True)
class RetryBudgetStatus:
    """Retry statistics for one service inside its window."""

    service: str
    total: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    state: CircuitState


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class _ServiceWindow:
    """Mutable per-service state: budget, recent observations and circuit."""

    __slots__ = ("budget", "events", "state", "last_timestamp")

    def __init__(self, budget: ErrorBudget) -> None:
        self.budget = budget
        self.events: deque[tuple[float, bool]] = deque()
        self.state = CircuitState.CLOSED
        self.last_timestamp: float | None = None

    def counts(self, now: float) -> tuple[int, int]:
        """Return ``(total, retries)`` for events inside ``(now - window, now]``."""
        cutoff = now - self.budget.window_seconds
        total = 0
        retries = 0
        for timestamp, is_retry in self.events:
            if timestamp > cutoff and timestamp <= now:
                total += 1
                if is_retry:
                    retries += 1
        return total, retries

    def ratio(self, total: int, retries: int) -> float:
        if total < self.budget.min_requests:
            return 0.0
        return retries / total


class RetryBudgetTracker:
    """Track retry ratios per service and maintain deterministic circuit states.

    Observations must be recorded per service in non-decreasing timestamp
    order; out-of-order timestamps raise ``ValueError``.
    """

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        self._services: dict[str, _ServiceWindow] = {}
        self._transitions: list[CircuitTransition] = []
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError("budgets must contain ErrorBudget instances")
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceWindow(budget)

    @property
    def transitions(self) -> tuple[CircuitTransition, ...]:
        """All circuit transitions in the order they happened."""
        return tuple(self._transitions)

    def services(self) -> tuple[str, ...]:
        """Tracked service names in sorted order."""
        return tuple(sorted(self._services))

    def state(self, service: str) -> CircuitState:
        """Current circuit state for ``service``."""
        return self._get(service).state

    def observe(self, service: str, timestamp: float, is_retry: bool) -> CircuitState:
        """Record one request for ``service`` and return the resulting state.

        ``timestamp`` must be a finite real number no earlier than the previous
        observation for the same service.  ``is_retry`` must be a ``bool``.
        """
        window = self._get(service)
        if not _is_real(timestamp):
            raise TypeError("timestamp must be a real number")
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if not isinstance(is_retry, bool):
            raise TypeError("is_retry must be a bool")
        if window.last_timestamp is not None and timestamp < window.last_timestamp:
            raise ValueError(f"out-of-order observation for service {service!r}")

        window.last_timestamp = float(timestamp)
        window.events.append((float(timestamp), is_retry))
        cutoff = timestamp - window.budget.window_seconds
        while window.events and window.events[0][0] <= cutoff:
            window.events.popleft()

        total, retries = window.counts(float(timestamp))
        ratio = window.ratio(total, retries)
        new_state = (
            CircuitState.OPEN if ratio > window.budget.max_retry_ratio else CircuitState.CLOSED
        )
        if new_state is not window.state:
            self._transitions.append(
                CircuitTransition(
                    service=service,
                    timestamp=float(timestamp),
                    from_state=window.state,
                    to_state=new_state,
                )
            )
            window.state = new_state
        return window.state

    def snapshot(self, now: float) -> tuple[RetryBudgetStatus, ...]:
        """Return per-service window statistics as of ``now``, sorted by service.

        Does not change circuit state.  ``now`` must be a finite real number.
        """
        if not _is_real(now):
            raise TypeError("now must be a real number")
        if not math.isfinite(now):
            raise ValueError("now must be finite")
        statuses = []
        for name in sorted(self._services):
            window = self._services[name]
            total, retries = window.counts(float(now))
            statuses.append(
                RetryBudgetStatus(
                    service=name,
                    total=total,
                    retries=retries,
                    retry_ratio=window.ratio(total, retries),
                    max_retry_ratio=window.budget.max_retry_ratio,
                    state=window.state,
                )
            )
        return tuple(statuses)

    def _get(self, service: str) -> _ServiceWindow:
        if not isinstance(service, str):
            raise TypeError("service must be a string")
        try:
            return self._services[service]
        except KeyError:
            raise ValueError(f"unknown service {service!r}") from None
