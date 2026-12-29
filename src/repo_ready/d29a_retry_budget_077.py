"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service gets an :class:`ErrorBudget` that caps the share of retries among
the attempts seen in a sliding time window.  :class:`RetryBudgetTracker`
consumes :class:`AttemptRecord` objects in time order and drives a per-service
circuit through three states:

* ``CLOSED`` - normal operation.  Once the window holds at least
  ``min_requests`` attempts and its retry ratio is strictly greater than
  ``max_retry_ratio``, the circuit opens.
* ``OPEN`` - the circuit stays open for ``cooldown_seconds`` after it opened,
  then moves to ``HALF_OPEN`` on the next observation at or after that point.
* ``HALF_OPEN`` - the next recorded attempt is a probe.  A non-retry probe
  closes the circuit and clears the window; a retry probe re-opens it.

All transitions depend only on the records and timestamps supplied, so
identical input always yields identical state.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "AttemptRecord",
    "CircuitState",
    "ErrorBudget",
    "RetryBudgetTracker",
    "WindowSnapshot",
]


class CircuitState(str, Enum):
    """Circuit state of one service."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is a fraction in ``(0, 1]``.  ``window_seconds`` is the
    width of the sliding window and must be positive.  ``min_requests`` is the
    minimum number of attempts in the window before the budget can trip.
    ``cooldown_seconds`` (``>= 0``) is how long an open circuit waits before it
    half-opens.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = _check_real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 < ratio <= 1.0:
            raise ValueError("max_retry_ratio must be in the range (0, 1]")
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise ValueError("window_seconds must be positive")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")
        cooldown = _check_real(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0.0:
            raise ValueError("cooldown_seconds must not be negative")
        # Normalise numeric fields to float so equal budgets compare equal.
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class AttemptRecord:
    """One request attempt against ``service``.

    ``timestamp`` is a finite, non-negative number of seconds.  ``is_retry``
    is ``True`` when the attempt was a retry of an earlier one.
    """

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ts = _check_timestamp(self.timestamp, "timestamp")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")
        object.__setattr__(self, "timestamp", ts)


@dataclass(frozen=True)
class WindowSnapshot:
    """State of one service's budget at a point in time."""

    service: str
    state: CircuitState
    attempts: int
    retries: int
    retry_ratio: float | None
    opened_at: float | None


@dataclass
class _ServiceState:
    budget: ErrorBudget
    window: deque[tuple[float, bool]]
    state: CircuitState = CircuitState.CLOSED
    opened_at: float | None = None
    last_seen: float | None = None
    retries: int = 0


class RetryBudgetTracker:
    """Track retry ratios and circuit states for a fixed set of services."""

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._services: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError("budgets must contain only ErrorBudget instances")
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget=budget, window=deque())

    def record(self, attempt: AttemptRecord) -> WindowSnapshot:
        """Record ``attempt`` and return the service's snapshot afterwards."""
        if not isinstance(attempt, AttemptRecord):
            raise TypeError("attempt must be an AttemptRecord")
        svc = self._lookup(attempt.service)
        self._check_order(svc, attempt.timestamp)
        now = attempt.timestamp
        self._advance(svc, now)
        svc.window.append((now, attempt.is_retry))
        if attempt.is_retry:
            svc.retries += 1
        svc.last_seen = now

        if svc.state is CircuitState.CLOSED:
            if self._tripped(svc):
                self._open(svc, now)
        elif svc.state is CircuitState.HALF_OPEN:
            if attempt.is_retry:
                self._open(svc, now)
            else:
                svc.state = CircuitState.CLOSED
                svc.opened_at = None
                svc.window.clear()
                svc.retries = 0
        return self._snapshot(attempt.service, svc)

    def snapshot(self, service: str, now: float) -> WindowSnapshot:
        """Return the state of ``service`` as observed at time ``now``."""
        svc = self._lookup(service)
        now_ts = _check_timestamp(now, "now")
        self._check_order(svc, now_ts)
        self._advance(svc, now_ts)
        svc.last_seen = now_ts
        return self._snapshot(service, svc)

    def snapshots(self, now: float) -> tuple[WindowSnapshot, ...]:
        """Return snapshots for every service at ``now``, sorted by service name."""
        return tuple(self.snapshot(name, now) for name in sorted(self._services))

    # -- internals -----------------------------------------------------------

    def _lookup(self, service: str) -> _ServiceState:
        _check_service(service, "service")
        svc = self._services.get(service)
        if svc is None:
            raise ValueError(f"unknown service {service!r}")
        return svc

    @staticmethod
    def _check_order(svc: _ServiceState, timestamp: float) -> None:
        if svc.last_seen is not None and timestamp < svc.last_seen:
            raise ValueError("timestamps for a service must not go backwards")

    @staticmethod
    def _advance(svc: _ServiceState, now: float) -> None:
        """Drop expired window entries and apply time-based transitions."""
        cutoff = now - svc.budget.window_seconds
        while svc.window and svc.window[0][0] <= cutoff:
            _, was_retry = svc.window.popleft()
            if was_retry:
                svc.retries -= 1
        if (
            svc.state is CircuitState.OPEN
            and svc.opened_at is not None
            and now - svc.opened_at >= svc.budget.cooldown_seconds
        ):
            svc.state = CircuitState.HALF_OPEN

    @staticmethod
    def _tripped(svc: _ServiceState) -> bool:
        attempts = len(svc.window)
        if attempts < svc.budget.min_requests:
            return False
        return svc.retries / attempts > svc.budget.max_retry_ratio

    @staticmethod
    def _open(svc: _ServiceState, now: float) -> None:
        svc.state = CircuitState.OPEN
        svc.opened_at = now

    @staticmethod
    def _snapshot(service: str, svc: _ServiceState) -> WindowSnapshot:
        attempts = len(svc.window)
        ratio = svc.retries / attempts if attempts else None
        return WindowSnapshot(
            service=service,
            state=svc.state,
            attempts=attempts,
            retries=svc.retries,
            retry_ratio=ratio,
            opened_at=svc.opened_at,
        )


def _check_service(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and huge ints."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_timestamp(value: object, name: str) -> float:
    number = _check_real(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must not be negative")
    return number
