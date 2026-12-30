"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library (variant d30b-127).  A :class:`RetryBudgetTracker`
records request outcomes per service and, when evaluated at a point in time,
reports the retry ratio and error ratio over a sliding window.  A service
whose window breaches its :class:`RetryBudgetPolicy` opens its circuit.

Rules, all evaluated at the injected ``now``:

- the window holds the events with ``now - window_seconds < timestamp <= now``;
- ``retry_ratio = retries / requests`` and ``error_ratio = failures / requests``
  (both ``0.0`` for an empty window);
- a window *breaches* when it holds at least ``min_requests`` requests and
  ``retry_ratio > max_retry_ratio`` or ``error_ratio > error_budget``;
- a ``closed`` circuit opens at ``now`` when the window breaches;
- an ``open`` circuit closes once ``cooldown_seconds`` have passed since it
  opened and the window no longer breaches.

Evaluation times must not decrease for a tracker, so the state after a
sequence of calls is fully determined by that sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "MAX_TIMESTAMP",
    "BudgetSnapshot",
    "CircuitState",
    "RetryBudgetPolicy",
    "RetryBudgetTracker",
]

#: Upper bound for timestamps and durations, in seconds.  Keeping values
#: bounded means every ``int`` converts to ``float`` without overflow.
MAX_TIMESTAMP = 1e12


class CircuitState(str, Enum):
    """State of a service's circuit."""

    CLOSED = "closed"
    OPEN = "open"


def _number(value: object, field_name: str, *, low: float, high: float, low_inclusive: bool) -> float:
    """Return ``value`` as a float after checking it is a finite real in range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if low_inclusive:
        in_range = low <= value <= high
    else:
        in_range = low < value <= high
    if not in_range:
        bounds = f"{'[' if low_inclusive else '('}{low}, {high}]"
        raise ValueError(f"{field_name} must be in {bounds}, got {value!r}")
    return float(value)


def _count(value: object, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value!r}")
    return value


def _flag(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool, got {value!r}")
    return value


def _service(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"service must be a string, got {value!r}")
    name = value.strip()
    if not name:
        raise ValueError("service must not be empty")
    return name


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Thresholds for one sliding window.

    - ``window_seconds``: window length, in (0, MAX_TIMESTAMP];
    - ``max_retry_ratio``: largest tolerated retries per request, in [0, 1];
    - ``error_budget``: largest tolerated failures per request, in [0, 1];
    - ``min_requests``: requests needed before a window can breach, >= 1;
    - ``cooldown_seconds``: time an open circuit stays open, in [0, MAX_TIMESTAMP].
    """

    window_seconds: float
    max_retry_ratio: float
    error_budget: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "window_seconds",
            _number(self.window_seconds, "window_seconds", low=0, high=MAX_TIMESTAMP, low_inclusive=False),
        )
        object.__setattr__(
            self,
            "max_retry_ratio",
            _number(self.max_retry_ratio, "max_retry_ratio", low=0, high=1, low_inclusive=True),
        )
        object.__setattr__(
            self,
            "error_budget",
            _number(self.error_budget, "error_budget", low=0, high=1, low_inclusive=True),
        )
        object.__setattr__(self, "min_requests", _count(self.min_requests, "min_requests", minimum=1))
        object.__setattr__(
            self,
            "cooldown_seconds",
            _number(self.cooldown_seconds, "cooldown_seconds", low=0, high=MAX_TIMESTAMP, low_inclusive=True),
        )


@dataclass(frozen=True)
class BudgetSnapshot:
    """The window of one service as seen at ``now``, after transitions."""

    service: str
    now: float
    requests: int
    retries: int
    failures: int
    retry_ratio: float
    error_ratio: float
    state: CircuitState
    opened_at: float | None


@dataclass(frozen=True)
class _Event:
    timestamp: float
    retry: bool
    failure: bool


@dataclass
class _ServiceState:
    events: list[_Event] = field(default_factory=list)
    state: CircuitState = CircuitState.CLOSED
    opened_at: float | None = None


class RetryBudgetTracker:
    """Track retry and error budgets per service under one :class:`RetryBudgetPolicy`."""

    def __init__(self, policy: RetryBudgetPolicy) -> None:
        if not isinstance(policy, RetryBudgetPolicy):
            raise ValueError(f"policy must be a RetryBudgetPolicy, got {policy!r}")
        self._policy = policy
        self._services: dict[str, _ServiceState] = {}
        self._last_now: float | None = None

    @property
    def policy(self) -> RetryBudgetPolicy:
        return self._policy

    def services(self) -> list[str]:
        """Return the services with recorded events or evaluations, sorted by name."""
        return sorted(self._services)

    def record(
        self,
        service: str,
        timestamp: object,
        *,
        retry: bool = False,
        failure: bool = False,
    ) -> None:
        """Record one request to ``service`` at ``timestamp``.

        ``retry`` marks a retried attempt and ``failure`` a failed request.
        """
        name = _service(service)
        when = _number(timestamp, "timestamp", low=0, high=MAX_TIMESTAMP, low_inclusive=True)
        event = _Event(
            timestamp=when,
            retry=_flag(retry, "retry"),
            failure=_flag(failure, "failure"),
        )
        self._services.setdefault(name, _ServiceState()).events.append(event)

    def evaluate(self, service: str, now: object) -> BudgetSnapshot:
        """Return the window of ``service`` at ``now`` and apply circuit transitions.

        Raises :class:`ValueError` when ``now`` is invalid or earlier than a
        previous evaluation of this tracker.
        """
        name = _service(service)
        moment = self._check_now(now)
        state = self._services.setdefault(name, _ServiceState())
        start = moment - self._policy.window_seconds
        state.events = [e for e in state.events if e.timestamp > start]
        window = [e for e in state.events if e.timestamp <= moment]

        requests = len(window)
        retries = sum(e.retry for e in window)
        failures = sum(e.failure for e in window)
        retry_ratio = retries / requests if requests else 0.0
        error_ratio = failures / requests if requests else 0.0
        breach = requests >= self._policy.min_requests and (
            retry_ratio > self._policy.max_retry_ratio or error_ratio > self._policy.error_budget
        )

        if state.state is CircuitState.CLOSED:
            if breach:
                state.state = CircuitState.OPEN
                state.opened_at = moment
        elif (
            not breach
            and state.opened_at is not None
            and moment - state.opened_at >= self._policy.cooldown_seconds
        ):
            state.state = CircuitState.CLOSED
            state.opened_at = None

        return BudgetSnapshot(
            service=name,
            now=moment,
            requests=requests,
            retries=retries,
            failures=failures,
            retry_ratio=retry_ratio,
            error_ratio=error_ratio,
            state=state.state,
            opened_at=state.opened_at,
        )

    def snapshots(self, now: object) -> list[BudgetSnapshot]:
        """Evaluate every known service at ``now``, sorted by service name."""
        moment = self._check_now(now)
        return [self.evaluate(name, moment) for name in self.services()]

    def _check_now(self, now: object) -> float:
        moment = _number(now, "now", low=0, high=MAX_TIMESTAMP, low_inclusive=True)
        if self._last_now is not None and moment < self._last_now:
            raise ValueError(f"now must not decrease: {moment} < {self._last_now}")
        self._last_now = moment
        return moment
