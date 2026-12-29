"""Sliding-window retry ratios against per-service error budgets (variant d29a-137).

:class:`RetryBudgetTracker` consumes :class:`RetryRecord` observations per
service and keeps a sliding time window of them.  Within that window it
computes two ratios:

* ``retry_ratio = retries / requests`` (``0.0`` when the window has no
  requests);
* ``error_ratio = errors / attempts`` where ``attempts = requests + retries``
  (``0.0`` when the window has no attempts).

A service's circuit opens when, with at least ``min_attempts`` attempts in the
window, either ratio exceeds the policy limit (``max_retry_ratio`` or
``error_budget``).  The circuit stays open for ``open_duration_seconds`` and
then closes again; closing clears that service's history so that the old
failures cannot immediately re-open it.

Everything is driven by the timestamps supplied by the caller: there is no
wall clock, randomness or I/O, so identical inputs always produce identical
states.  Each service has its own clock, and observations or queries for a
service must not go backwards in time.  Only the standard library is used.

Validation: wrong types raise :class:`TypeError` (``bool`` is never accepted as
a number); values that are out of range, non-finite, or not representable as
a float raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "BudgetSnapshot",
    "CircuitState",
    "RetryBudgetPolicy",
    "RetryBudgetTracker",
    "RetryRecord",
]


class CircuitState(Enum):
    """Circuit state of one service."""

    CLOSED = "closed"
    OPEN = "open"


def _check_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Thresholds shared by every service tracked with one tracker.

    * ``window_seconds`` (> 0): width of the sliding window.
    * ``max_retry_ratio`` (>= 0): largest tolerated ``retries / requests``.
    * ``error_budget`` (0 < x <= 1): largest tolerated ``errors / attempts``.
    * ``min_attempts`` (>= 1): attempts needed in the window before any
      breach can open the circuit.
    * ``open_duration_seconds`` (>= 0): how long an open circuit stays open.
    """

    window_seconds: float
    max_retry_ratio: float
    error_budget: float
    min_attempts: int = 1
    open_duration_seconds: float = 0.0

    def __post_init__(self) -> None:
        window = _check_real("window_seconds", self.window_seconds)
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        max_retry = _check_real("max_retry_ratio", self.max_retry_ratio)
        if max_retry < 0:
            raise ValueError("max_retry_ratio must be >= 0")
        budget = _check_real("error_budget", self.error_budget)
        if not 0 < budget <= 1:
            raise ValueError("error_budget must be in (0, 1]")
        min_attempts = _check_count("min_attempts", self.min_attempts)
        if min_attempts < 1:
            raise ValueError("min_attempts must be >= 1")
        open_for = _check_real("open_duration_seconds", self.open_duration_seconds)
        if open_for < 0:
            raise ValueError("open_duration_seconds must be >= 0")
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "max_retry_ratio", max_retry)
        object.__setattr__(self, "error_budget", budget)
        object.__setattr__(self, "open_duration_seconds", open_for)


@dataclass(frozen=True)
class RetryRecord:
    """One observation for a service at ``timestamp``.

    ``requests`` are original calls, ``retries`` are extra attempts made for
    them and ``errors`` are failed attempts (first tries or retries).  Retries
    require at least one request, and errors cannot exceed attempts.
    """

    service: str
    timestamp: float
    requests: int
    retries: int = 0
    errors: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _check_service(self.service))
        object.__setattr__(self, "timestamp", _check_real("timestamp", self.timestamp))
        requests = _check_count("requests", self.requests)
        retries = _check_count("retries", self.retries)
        errors = _check_count("errors", self.errors)
        if retries and not requests:
            raise ValueError("retries require at least one request")
        if errors > requests + retries:
            raise ValueError("errors cannot exceed attempts (requests + retries)")
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "retries", retries)
        object.__setattr__(self, "errors", errors)


@dataclass(frozen=True)
class BudgetSnapshot:
    """State of one service evaluated at a point in time."""

    service: str
    state: CircuitState
    now: float
    window_requests: int
    window_retries: int
    window_errors: int
    retry_ratio: float
    error_ratio: float
    opened_at: float | None = None

    @property
    def window_attempts(self) -> int:
        return self.window_requests + self.window_retries


@dataclass
class _ServiceState:
    records: list[RetryRecord] = field(default_factory=list)
    clock: float | None = None
    state: CircuitState = CircuitState.CLOSED
    opened_at: float | None = None


class RetryBudgetTracker:
    """Track retry and error budgets per service and open circuits deterministically."""

    def __init__(self, policy: RetryBudgetPolicy) -> None:
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policy must be a RetryBudgetPolicy")
        self._policy = policy
        self._services: dict[str, _ServiceState] = {}

    @property
    def policy(self) -> RetryBudgetPolicy:
        return self._policy

    def services(self) -> tuple[str, ...]:
        """Names of services with recorded observations, sorted."""
        return tuple(sorted(self._services))

    def record(self, observation: RetryRecord) -> BudgetSnapshot:
        """Add an observation and return the service state at its timestamp."""
        if not isinstance(observation, RetryRecord):
            raise TypeError("observation must be a RetryRecord")
        state = self._services.get(observation.service)
        if state is None:
            state = _ServiceState()
            self._services[observation.service] = state
        elif state.clock is not None and observation.timestamp < state.clock:
            raise ValueError(
                f"observation for {observation.service!r} at {observation.timestamp} "
                f"is earlier than the service clock {state.clock}"
            )
        self._advance(observation.service, state, observation.timestamp)
        state.records.append(observation)
        self._advance(observation.service, state, observation.timestamp)
        return self._snapshot(observation.service, state, observation.timestamp)

    def snapshot(self, service: str, now: float) -> BudgetSnapshot:
        """Evaluate ``service`` at ``now`` without recording anything.

        An unknown service yields an empty closed snapshot.  ``now`` may not be
        earlier than the latest timestamp already seen for the service.
        """
        name = _check_service(service)
        instant = _check_real("now", now)
        state = self._services.get(name)
        if state is None:
            return BudgetSnapshot(
                service=name,
                state=CircuitState.CLOSED,
                now=instant,
                window_requests=0,
                window_retries=0,
                window_errors=0,
                retry_ratio=0.0,
                error_ratio=0.0,
            )
        if state.clock is not None and instant < state.clock:
            raise ValueError(
                f"now={instant} is earlier than the service clock {state.clock}"
            )
        self._advance(name, state, instant)
        return self._snapshot(name, state, instant)

    def snapshots(self, now: float) -> tuple[BudgetSnapshot, ...]:
        """Snapshots of every tracked service at ``now``, sorted by service name."""
        return tuple(self.snapshot(name, now) for name in self.services())

    # Internal helpers -------------------------------------------------

    def _window(self, state: _ServiceState, now: float) -> list[RetryRecord]:
        start = now - self._policy.window_seconds
        return [r for r in state.records if start < r.timestamp <= now]

    def _advance(self, name: str, state: _ServiceState, now: float) -> None:
        """Apply expiry and breach checks at ``now`` and move the service clock."""
        if state.clock is None or now > state.clock:
            state.clock = now
        if state.state is CircuitState.OPEN:
            assert state.opened_at is not None
            if now >= state.opened_at + self._policy.open_duration_seconds:
                # Half-open reset: forget the failures that opened the circuit.
                state.state = CircuitState.CLOSED
                state.opened_at = None
                state.records.clear()
            else:
                return
        # Drop records that can never fall inside a future window.
        cutoff = now - self._policy.window_seconds
        state.records = [r for r in state.records if r.timestamp > cutoff]
        if self._breached(self._window(state, now)):
            state.state = CircuitState.OPEN
            state.opened_at = now

    def _breached(self, window: list[RetryRecord]) -> bool:
        requests = sum(r.requests for r in window)
        retries = sum(r.retries for r in window)
        errors = sum(r.errors for r in window)
        attempts = requests + retries
        if attempts < self._policy.min_attempts or attempts == 0:
            return False
        retry_ratio = retries / requests if requests else 0.0
        error_ratio = errors / attempts
        return (
            retry_ratio > self._policy.max_retry_ratio
            or error_ratio > self._policy.error_budget
        )

    def _snapshot(self, name: str, state: _ServiceState, now: float) -> BudgetSnapshot:
        window = self._window(state, now)
        requests = sum(r.requests for r in window)
        retries = sum(r.retries for r in window)
        errors = sum(r.errors for r in window)
        attempts = requests + retries
        return BudgetSnapshot(
            service=name,
            state=state.state,
            now=now,
            window_requests=requests,
            window_retries=retries,
            window_errors=errors,
            retry_ratio=retries / requests if requests else 0.0,
            error_ratio=errors / attempts if attempts else 0.0,
            opened_at=state.opened_at,
        )
