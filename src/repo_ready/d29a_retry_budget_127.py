"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  A :class:`RetryBudgetTracker` watches one service.
Each :class:`RetryObservation` reports the requests and retries seen at a
timestamp.  Observations inside the trailing ``window_seconds`` form the
sliding window, and the window's retry ratio ``retries / requests`` is
compared with the service budget ``max_retry_ratio``.

The circuit moves between three states, all driven only by the inputs:

- ``closed``: normal operation.  When the window holds at least
  ``min_requests`` requests and its retries exceed ``max_retry_ratio`` times
  its requests, the circuit opens.
- ``open``: observations are ignored until ``open_seconds`` have passed since
  the circuit opened.
- ``half_open``: the window is restarted and used as a probe.  Once it holds
  at least ``min_requests`` requests, it closes if within budget, otherwise
  it opens again.

Every state change is recorded in ``tracker.transitions`` as a
:class:`CircuitTransition`.  Timestamps must not go backwards.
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
    "RetryBudgetPolicy",
    "RetryBudgetTracker",
    "RetryObservation",
    "WindowStats",
    "window_stats",
]


class CircuitState(str, Enum):
    """States of the retry-budget circuit."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _check_real(name: str, value: object, *, minimum: float = 0.0, strict: bool = False) -> float:
    """Return ``value`` as a finite float that is >= ``minimum`` (> if ``strict``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    if number < minimum or (strict and number == minimum):
        bound = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {bound} {minimum}, got {number!r}")
    return number


def _check_count(name: str, value: object) -> int:
    """Return ``value`` as a non-negative int (bools are rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Budget for one service.

    - ``service``: non-empty service name.
    - ``window_seconds``: length of the sliding window, > 0.
    - ``max_retry_ratio``: allowed retries per request, finite and >= 0.
    - ``min_requests``: requests needed in the window before a decision, >= 1.
    - ``open_seconds``: cool-down before a fully open circuit half-opens, > 0.
    """

    service: str
    window_seconds: float
    max_retry_ratio: float
    min_requests: int
    open_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.service, str):
            raise TypeError(f"service must be a str, got {type(self.service).__name__}")
        if not self.service.strip():
            raise ValueError("service must be a non-empty string")
        object.__setattr__(self, "window_seconds", _check_real("window_seconds", self.window_seconds, strict=True))
        object.__setattr__(self, "max_retry_ratio", _check_real("max_retry_ratio", self.max_retry_ratio))
        object.__setattr__(self, "open_seconds", _check_real("open_seconds", self.open_seconds, strict=True))
        min_requests = _check_count("min_requests", self.min_requests)
        if min_requests < 1:
            raise ValueError(f"min_requests must be >= 1, got {min_requests}")


@dataclass(frozen=True)
class RetryObservation:
    """Requests and retries seen at ``timestamp`` (seconds, finite, >= 0)."""

    timestamp: float
    requests: int
    retries: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _check_real("timestamp", self.timestamp))
        _check_count("requests", self.requests)
        _check_count("retries", self.retries)


@dataclass(frozen=True)
class WindowStats:
    """Totals for a sliding window and whether they exceed the budget."""

    requests: int
    retries: int
    ratio: float
    budget_exceeded: bool


@dataclass(frozen=True)
class CircuitTransition:
    """One state change of the circuit at ``timestamp``."""

    timestamp: float
    previous: CircuitState
    current: CircuitState


def _stats(observations: Iterable[RetryObservation], max_retry_ratio: float) -> WindowStats:
    requests = sum(obs.requests for obs in observations)
    retries = sum(obs.retries for obs in observations)
    ratio = retries / requests if requests else 0.0
    # Exact comparison without float division: retries > budget * requests.
    exceeded = requests > 0 and retries > max_retry_ratio * requests
    return WindowStats(requests=requests, retries=retries, ratio=ratio, budget_exceeded=exceeded)


def window_stats(
    observations: Iterable[RetryObservation],
    *,
    now: float,
    window_seconds: float,
    max_retry_ratio: float,
) -> WindowStats:
    """Totals for observations in ``(now - window_seconds, now]``.

    Observations are checked for type before use.  An observation after
    ``now`` raises ``ValueError``, because it cannot belong to that window.
    """
    now_value = _check_real("now", now)
    window = _check_real("window_seconds", window_seconds, strict=True)
    budget = _check_real("max_retry_ratio", max_retry_ratio)
    selected: list[RetryObservation] = []
    for obs in observations:
        if not isinstance(obs, RetryObservation):
            raise TypeError(f"observations must hold RetryObservation, got {type(obs).__name__}")
        if obs.timestamp > now_value:
            raise ValueError(f"observation at {obs.timestamp} is after now={now_value}")
        if obs.timestamp > now_value - window:
            selected.append(obs)
    return _stats(selected, budget)


class RetryBudgetTracker:
    """Circuit that opens when a service's sliding-window retry ratio exceeds its budget."""

    def __init__(self, policy: RetryBudgetPolicy) -> None:
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError(f"policy must be a RetryBudgetPolicy, got {type(policy).__name__}")
        self._policy = policy
        self._state = CircuitState.CLOSED
        self._window: deque[RetryObservation] = deque()
        self._opened_at: float | None = None
        self._last_timestamp: float | None = None
        self._transitions: list[CircuitTransition] = []

    @property
    def policy(self) -> RetryBudgetPolicy:
        return self._policy

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def transitions(self) -> tuple[CircuitTransition, ...]:
        return tuple(self._transitions)

    def record(self, observation: RetryObservation) -> CircuitState:
        """Apply one observation and return the circuit state afterwards."""
        if not isinstance(observation, RetryObservation):
            raise TypeError(f"observation must be a RetryObservation, got {type(observation).__name__}")
        ts = observation.timestamp
        if self._last_timestamp is not None and ts < self._last_timestamp:
            raise ValueError(f"timestamps must not go backwards: {ts} < {self._last_timestamp}")
        self._last_timestamp = ts

        if self._state is CircuitState.OPEN:
            assert self._opened_at is not None
            if ts - self._opened_at < self._policy.open_seconds:
                return self._state
            self._move(CircuitState.HALF_OPEN, ts)
            self._window.clear()

        self._window.append(observation)
        self._prune(ts)
        stats = _stats(self._window, self._policy.max_retry_ratio)
        enough = stats.requests >= self._policy.min_requests

        if self._state is CircuitState.CLOSED:
            if enough and stats.budget_exceeded:
                self._open(ts)
        elif self._state is CircuitState.HALF_OPEN and enough:
            if stats.budget_exceeded:
                self._open(ts)
            else:
                self._move(CircuitState.CLOSED, ts)
                self._window.clear()
        return self._state

    def _prune(self, now: float) -> None:
        cutoff = now - self._policy.window_seconds
        while self._window and self._window[0].timestamp <= cutoff:
            self._window.popleft()

    def _open(self, ts: float) -> None:
        self._move(CircuitState.OPEN, ts)
        self._opened_at = ts
        self._window.clear()

    def _move(self, new_state: CircuitState, ts: float) -> None:
        if new_state is self._state:
            return
        self._transitions.append(CircuitTransition(timestamp=ts, previous=self._state, current=new_state))
        self._state = new_state
