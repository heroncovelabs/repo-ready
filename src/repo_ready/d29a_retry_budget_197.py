"""Sliding-window retry budgets with deterministic circuit-open transitions.

``RetryBudgetTracker`` records request outcomes per service and reports the
retry ratio observed inside a sliding time window. When the ratio exceeds the
service's error budget (``RetryBudgetPolicy.max_retry_ratio``) and at least
``min_requests`` requests were seen in the window, the circuit opens for
``cooldown_seconds``. Once the cooldown has elapsed the circuit closes again on
the next evaluation.

Time is supplied by the caller (no wall clock is read), so results are fully
deterministic. Each service has its own clock: timestamps and evaluation times
must never move backwards for that service.

The sliding window is half-open: an event at time ``t`` is inside the window
evaluated at ``now`` when ``now - window_seconds < t <= now``.

Errors: a value of the wrong type raises ``TypeError``; a value of the right
type that is out of range (empty name, NaN, negative time, ratio outside
``(0, 1]`` and so on) raises ``ValueError``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from collections.abc import Iterable
from typing import Final

RETRY_BUDGET_VARIANT: Final[str] = "d29a-197"

CIRCUIT_CLOSED: Final[str] = "closed"
CIRCUIT_OPEN: Final[str] = "open"
CIRCUIT_STATES: Final[tuple[str, ...]] = (CIRCUIT_CLOSED, CIRCUIT_OPEN)

def _check_service(value: object, name: str = "service") -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bool, non-numbers and NaN/inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, int):
        try:
            result = float(value)
        except OverflowError:
            raise ValueError(f"{name} is too large to be represented") from None
    else:
        result = value
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_timestamp(value: object, name: str = "timestamp") -> float:
    result = _check_real(value, name)
    if result < 0:
        raise ValueError(f"{name} must be >= 0")
    return result


def _check_retry_flag(value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"is_retry must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Limits shared by every service tracked with the same policy.

    - ``window_seconds``: length of the sliding window (> 0).
    - ``max_retry_ratio``: error budget; retries / requests above it trips the
      circuit. Must satisfy ``0 < max_retry_ratio <= 1``.
    - ``min_requests``: minimum requests in the window before the budget is
      enforced (>= 1), so a single early retry cannot open the circuit.
    - ``cooldown_seconds``: how long an open circuit stays open (>= 0).
    """

    window_seconds: float
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        ratio = _check_real(self.max_retry_ratio, "max_retry_ratio")
        if not 0 < ratio <= 1:
            raise ValueError("max_retry_ratio must satisfy 0 < ratio <= 1")
        if type(self.min_requests) is not int:
            raise TypeError(
                f"min_requests must be an int, got {type(self.min_requests).__name__}"
            )
        if self.min_requests < 1:
            raise ValueError("min_requests must be >= 1")
        cooldown = _check_real(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RequestRecord:
    """One request outcome: which service, when, and whether it was a retry."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        object.__setattr__(self, "timestamp", _check_timestamp(self.timestamp))
        _check_retry_flag(self.is_retry)


@dataclass(frozen=True)
class BudgetSnapshot:
    """Result of evaluating one service at time ``now``.

    ``transitioned`` is True when the circuit state changed during this
    evaluation. ``open_until`` is set only while the circuit is open.
    """

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    state: str
    transitioned: bool
    open_until: float | None


@dataclass
class _ServiceState:
    events: deque[tuple[float, bool]]
    clock: float
    state: str = CIRCUIT_CLOSED
    open_until: float | None = None


class RetryBudgetTracker:
    """Tracks retry ratios and circuit state for many services under one policy."""

    def __init__(self, policy: RetryBudgetPolicy) -> None:
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError(
                f"policy must be a RetryBudgetPolicy, got {type(policy).__name__}"
            )
        self._policy = policy
        self._services: dict[str, _ServiceState] = {}

    @property
    def policy(self) -> RetryBudgetPolicy:
        return self._policy

    def services(self) -> tuple[str, ...]:
        """Tracked service names in sorted order."""
        return tuple(sorted(self._services))

    def record(self, record: RequestRecord) -> None:
        """Add one request outcome. Records must be fed in non-decreasing time per service."""
        if not isinstance(record, RequestRecord):
            raise TypeError(
                f"record must be a RequestRecord, got {type(record).__name__}"
            )
        state = self._services.get(record.service)
        if state is None:
            state = _ServiceState(events=deque(), clock=record.timestamp)
            self._services[record.service] = state
        elif record.timestamp < state.clock:
            raise ValueError(
                f"timestamp {record.timestamp} for {record.service!r} is before "
                f"the last seen time {state.clock}"
            )
        state.clock = record.timestamp
        state.events.append((record.timestamp, record.is_retry))

    def record_many(self, records: Iterable[RequestRecord]) -> None:
        """Record several outcomes in order; validates each before it is applied."""
        if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
            raise TypeError("records must be an iterable of RequestRecord")
        for record in records:
            self.record(record)

    def evaluate(self, service: str, now: float) -> BudgetSnapshot:
        """Prune the window, update the circuit state and report it for ``service``.

        A service that was never recorded yields an empty, closed snapshot.
        """
        _check_service(service)
        now_value = _check_timestamp(now, "now")
        state = self._services.get(service)
        if state is None:
            state = _ServiceState(events=deque(), clock=now_value)
            self._services[service] = state
        elif now_value < state.clock:
            raise ValueError(
                f"now {now_value} for {service!r} is before the last seen time "
                f"{state.clock}"
            )
        state.clock = now_value

        cutoff = now_value - self._policy.window_seconds
        while state.events and state.events[0][0] <= cutoff:
            state.events.popleft()

        requests = len(state.events)
        retries = sum(1 for _, is_retry in state.events if is_retry)
        ratio = retries / requests if requests else 0.0

        previous = state.state
        if state.open_until is not None and now_value < state.open_until:
            pass  # still cooling down: stay open whatever the window says
        else:
            state.state = CIRCUIT_CLOSED
            state.open_until = None
            if requests >= self._policy.min_requests and ratio > self._policy.max_retry_ratio:
                state.state = CIRCUIT_OPEN
                state.open_until = now_value + self._policy.cooldown_seconds

        return BudgetSnapshot(
            service=service,
            now=now_value,
            requests=requests,
            retries=retries,
            retry_ratio=ratio,
            state=state.state,
            transitioned=previous != state.state,
            open_until=state.open_until,
        )

    def evaluate_all(self, now: float) -> tuple[BudgetSnapshot, ...]:
        """Evaluate every tracked service at ``now``, in sorted service order."""
        now_value = _check_timestamp(now, "now")
        return tuple(self.evaluate(name, now_value) for name in self.services())


def retry_ratio(records: Iterable[RequestRecord], window_seconds: float, now: float) -> float:
    """Pure helper: retry ratio of ``records`` inside the window ending at ``now``.

    Every record is validated, including those outside the window. Returns 0.0
    when no record falls inside the window.
    """
    window = _check_real(window_seconds, "window_seconds")
    if window <= 0:
        raise ValueError("window_seconds must be > 0")
    now_value = _check_timestamp(now, "now")
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of RequestRecord")
    requests = 0
    retries = 0
    cutoff = now_value - window
    for record in records:
        if not isinstance(record, RequestRecord):
            raise TypeError(
                f"record must be a RequestRecord, got {type(record).__name__}"
            )
        if cutoff < record.timestamp <= now_value:
            requests += 1
            if record.is_retry:
                retries += 1
    return retries / requests if requests else 0.0


__all__ = [
    "BudgetSnapshot",
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "CIRCUIT_STATES",
    "RETRY_BUDGET_VARIANT",
    "RequestRecord",
    "RetryBudgetPolicy",
    "RetryBudgetTracker",
    "retry_ratio",
]
