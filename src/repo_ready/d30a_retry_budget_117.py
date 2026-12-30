"""Sliding-window retry budgets with deterministic circuit-open transitions.

``RetryBudgetTracker`` keeps, per service, a sliding window of request and
retry counts.  The retry ratio of the window (retries divided by requests) is
compared against the service's ``error_budget``, the largest retry ratio the
service may spend.  When the window holds at least ``min_requests`` requests
and the ratio is above the budget, the circuit opens at the evaluation time
``now`` and stays open for ``open_seconds``.  When that period has elapsed the
circuit closes and the observations recorded so far are discarded, so old
retries cannot reopen it straight away.

Everything is driven by the caller-supplied timestamps; no clock is read.
Observations and evaluations must arrive in non-decreasing time order per
service, which makes every result reproducible.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

__all__ = [
    "BudgetStatus",
    "CircuitState",
    "Observation",
    "RetryBudgetTracker",
    "ServicePolicy",
]


class CircuitState(str, Enum):
    """Circuit position of a service at an evaluation time."""

    CLOSED = "closed"
    OPEN = "open"


def _check_service(value: object, name: str = "service") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


@dataclass(frozen=True)
class ServicePolicy:
    """Budget rules for one service.

    ``error_budget`` is the maximum allowed retry ratio, in ``(0, 1]``.
    ``window_seconds`` is the sliding window length, ``min_requests`` the number
    of requests the window must hold before the ratio can open the circuit, and
    ``open_seconds`` how long an open circuit stays open.
    """

    service: str
    error_budget: float
    window_seconds: float
    min_requests: int = 1
    open_seconds: float = 60.0

    def __post_init__(self) -> None:
        _check_service(self.service)
        budget = _check_real(self.error_budget, "error_budget")
        if not 0.0 < budget <= 1.0:
            raise ValueError("error_budget must be in (0, 1]")
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise ValueError("window_seconds must be > 0")
        min_requests = _check_count(self.min_requests, "min_requests")
        if min_requests < 1:
            raise ValueError("min_requests must be >= 1")
        open_for = _check_real(self.open_seconds, "open_seconds")
        if open_for <= 0.0:
            raise ValueError("open_seconds must be > 0")
        object.__setattr__(self, "error_budget", budget)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "open_seconds", open_for)


@dataclass(frozen=True)
class Observation:
    """Request and retry counts for one service at one timestamp.

    ``retries`` may not exceed ``requests``.
    """

    service: str
    timestamp: float
    requests: int
    retries: int

    def __post_init__(self) -> None:
        _check_service(self.service)
        object.__setattr__(self, "timestamp", _check_real(self.timestamp, "timestamp"))
        requests = _check_count(self.requests, "requests")
        retries = _check_count(self.retries, "retries")
        if retries > requests:
            raise ValueError("retries must not exceed requests")
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "retries", retries)


@dataclass(frozen=True)
class BudgetStatus:
    """Window figures and circuit state of one service at time ``now``.

    ``retry_ratio`` is 0.0 when the window holds no requests.
    ``open_until`` is the time the open circuit closes again, or ``None``.
    """

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    state: CircuitState
    open_until: float | None


@dataclass
class _ServiceState:
    policy: ServicePolicy
    window: deque[tuple[float, int, int]]
    last_timestamp: float | None = None
    last_now: float | None = None
    open_until: float | None = None


class RetryBudgetTracker:
    """Track retry ratios per service and derive circuit-open transitions.

    Register one ``ServicePolicy`` per service, feed ``Observation`` records
    with ``record`` and ask for the state with ``evaluate`` or ``snapshot``.
    """

    def __init__(self, policies: Iterable[ServicePolicy]) -> None:
        if policies is None:
            raise TypeError("policies must be an iterable of ServicePolicy, not None")
        self._services: dict[str, _ServiceState] = {}
        for policy in policies:
            if not isinstance(policy, ServicePolicy):
                raise TypeError(
                    f"policies must hold ServicePolicy items, not {type(policy).__name__}"
                )
            if policy.service in self._services:
                raise ValueError(f"duplicate policy for service {policy.service!r}")
            self._services[policy.service] = _ServiceState(policy=policy, window=deque())

    def _state_for(self, service: object) -> _ServiceState:
        name = _check_service(service)
        state = self._services.get(name)
        if state is None:
            raise ValueError(f"unknown service {name!r}")
        return state

    def record(self, observation: Observation) -> None:
        """Add ``observation`` to its service window.

        Raises ``TypeError`` for a non-``Observation`` value, ``ValueError`` for
        an unknown service or a timestamp earlier than the previous observation.
        """
        if not isinstance(observation, Observation):
            raise TypeError(
                f"observation must be an Observation, not {type(observation).__name__}"
            )
        state = self._state_for(observation.service)
        if state.last_timestamp is not None and observation.timestamp < state.last_timestamp:
            raise ValueError("observations must be recorded in non-decreasing time order")
        state.last_timestamp = observation.timestamp
        state.window.append((observation.timestamp, observation.requests, observation.retries))

    @staticmethod
    def _drop_upto(state: _ServiceState, cutoff: float) -> None:
        """Discard window entries stamped at or before ``cutoff``."""
        window = state.window
        while window and window[0][0] <= cutoff:
            window.popleft()

    def evaluate(self, service: str, now: float) -> BudgetStatus:
        """Return the status of ``service`` at time ``now`` and apply transitions.

        ``now`` must not be earlier than the previous evaluation of the same
        service.  An open circuit closes once ``now`` reaches ``open_until``;
        closing discards the recorded observations.  A closed circuit opens when
        the window ratio exceeds the error budget with enough requests.
        """
        state = self._state_for(service)
        moment = _check_real(now, "now")
        if state.last_now is not None and moment < state.last_now:
            raise ValueError("evaluation times must be non-decreasing per service")
        state.last_now = moment
        policy = state.policy

        if state.open_until is not None and moment >= state.open_until:
            state.open_until = None
            self._drop_upto(state, moment)

        if state.open_until is None:
            self._drop_upto(state, moment - policy.window_seconds)

        # Only entries stamped at or before ``moment`` belong to the window.
        requests = 0
        retries = 0
        for stamp, count, count_retries in state.window:
            if stamp <= moment:
                requests += count
                retries += count_retries

        if state.open_until is None and requests >= policy.min_requests and requests > 0:
            if Fraction(retries, requests) > Fraction(policy.error_budget):
                state.open_until = moment + policy.open_seconds

        is_open = state.open_until is not None
        ratio = retries / requests if requests else 0.0
        return BudgetStatus(
            service=policy.service,
            now=moment,
            requests=requests,
            retries=retries,
            retry_ratio=ratio,
            state=CircuitState.OPEN if is_open else CircuitState.CLOSED,
            open_until=state.open_until,
        )

    def snapshot(self, now: float) -> tuple[BudgetStatus, ...]:
        """Evaluate every registered service at ``now``, sorted by service name."""
        moment = _check_real(now, "now")
        return tuple(self.evaluate(name, moment) for name in sorted(self._services))
