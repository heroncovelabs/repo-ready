"""Track sliding-window retry ratios against per-service retry budgets.

Pure standard library.  Each service has a :class:`ServiceRetryBudget` that
allows at most ``max_retry_ratio`` of the attempts inside a sliding window of
``window_seconds`` to be retries.  :func:`evaluate_retry_budgets` replays a
sequence of :class:`RetryObservation` values in timestamp order and drives a
deterministic circuit per service:

- ``closed``: attempts flow.  When the window holds at least ``min_requests``
  attempts and the retry ratio is above the budget, the circuit opens.
- ``open``: the circuit stays open until ``cooldown_seconds`` have elapsed
  since it opened.  The first attempt after that moment moves it to
  ``half_open`` and acts as the probe: a retried probe re-opens the circuit,
  a first attempt closes it again and clears the window.

Timestamps are injected by the caller (seconds, any fixed epoch); the module
never reads the clock.  Reports are sorted by service name and transitions are
listed in the order they happened, so the output is fully deterministic.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Union

CircuitState = Literal["closed", "open", "half_open"]

Number = Union[int, float]

# Integers beyond this magnitude cannot be represented exactly as floats.
_MAX_EXACT_INT = 2**53


def _check_service(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _check_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number, got {type(value).__name__}")
    if isinstance(value, int):
        if abs(value) > _MAX_EXACT_INT:
            raise ValueError(f"{field_name} is too large to be exact: {value}")
        return float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return float(value)


def _check_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


def _check_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field_name} must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class ServiceRetryBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is a fraction in ``[0, 1]``; ``window_seconds`` must be
    positive; ``cooldown_seconds`` must be non-negative; ``min_requests`` is the
    minimum number of attempts in the window before the ratio is enforced.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio}")
        window = _check_number(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise ValueError(f"window_seconds must be positive, got {window}")
        _check_positive_int(self.min_requests, "min_requests")
        cooldown = _check_number(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0.0:
            raise ValueError(f"cooldown_seconds must be non-negative, got {cooldown}")
        # Normalise numeric fields to float so equal budgets compare equal.
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RetryObservation:
    """One attempt against ``service`` at ``timestamp``; ``retried`` marks a retry."""

    service: str
    timestamp: Number
    retried: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        object.__setattr__(self, "timestamp", _check_number(self.timestamp, "timestamp"))
        _check_bool(self.retried, "retried")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change at ``timestamp``."""

    timestamp: float
    from_state: CircuitState
    to_state: CircuitState


@dataclass(frozen=True)
class ServiceRetryReport:
    """Outcome of replaying the observations for one service.

    ``window_requests`` and ``window_retries`` describe the window as of the
    last observation; ``retry_ratio`` is 0.0 when the window is empty.
    """

    service: str
    state: CircuitState
    window_requests: int
    window_retries: int
    retry_ratio: float
    transitions: tuple[CircuitTransition, ...] = field(default_factory=tuple)


def _is_item_sequence(value: object) -> bool:
    """True for iterables of items; strings and mappings are not accepted."""
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping))


def _validate_budgets(budgets: object) -> dict[str, ServiceRetryBudget]:
    if not _is_item_sequence(budgets):
        raise TypeError("budgets must be an iterable of ServiceRetryBudget")
    by_service: dict[str, ServiceRetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceRetryBudget):
            raise TypeError(
                f"budgets must hold ServiceRetryBudget items, got {type(budget).__name__}"
            )
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget
    return by_service


class _ServiceState:
    """Mutable replay state for one service; internal to the module."""

    def __init__(self, budget: ServiceRetryBudget) -> None:
        self.budget = budget
        self.window: deque[tuple[float, bool]] = deque()
        self.retries = 0
        self.state: CircuitState = "closed"
        self.opened_at = 0.0
        self.transitions: list[CircuitTransition] = []

    def _move(self, timestamp: float, to_state: CircuitState) -> None:
        self.transitions.append(CircuitTransition(timestamp, self.state, to_state))
        self.state = to_state

    def _expire(self, now: float) -> None:
        cutoff = now - self.budget.window_seconds
        while self.window and self.window[0][0] <= cutoff:
            _, retried = self.window.popleft()
            if retried:
                self.retries -= 1

    def _add(self, timestamp: float, retried: bool) -> None:
        self.window.append((timestamp, retried))
        if retried:
            self.retries += 1

    def _clear(self) -> None:
        self.window.clear()
        self.retries = 0

    def observe(self, timestamp: float, retried: bool) -> None:
        budget = self.budget
        if self.state == "open" and timestamp - self.opened_at >= budget.cooldown_seconds:
            self._move(timestamp, "half_open")
        if self.state == "half_open":
            # The probe decides the next state; a closed circuit starts afresh.
            if retried:
                self._add(timestamp, retried)
                self.opened_at = timestamp
                self._move(timestamp, "open")
            else:
                self._clear()
                self._move(timestamp, "closed")
            self._expire(timestamp)
            return

        self._expire(timestamp)
        self._add(timestamp, retried)
        self._expire(timestamp)
        if self.state == "closed" and self._exceeds_budget():
            self.opened_at = timestamp
            self._move(timestamp, "open")

    def _exceeds_budget(self) -> bool:
        total = len(self.window)
        return total >= self.budget.min_requests and self.retries / total > self.budget.max_retry_ratio

    def report(self) -> ServiceRetryReport:
        total = len(self.window)
        ratio = self.retries / total if total else 0.0
        return ServiceRetryReport(
            service=self.budget.service,
            state=self.state,
            window_requests=total,
            window_retries=self.retries,
            retry_ratio=ratio,
            transitions=tuple(self.transitions),
        )


def evaluate_retry_budgets(
    budgets: Iterable[ServiceRetryBudget],
    observations: Iterable[RetryObservation],
) -> tuple[ServiceRetryReport, ...]:
    """Replay ``observations`` against ``budgets`` and report each service.

    Every budget yields one report, even without observations (state
    ``closed``, empty window).  Observations are replayed in ``(timestamp,
    service, retried)`` order, so the result does not depend on input order.
    Raises ``TypeError`` for wrongly typed arguments or items, ``ValueError``
    for duplicate budgets or observations naming an unknown service.
    """
    by_service = _validate_budgets(budgets)
    if not _is_item_sequence(observations):
        raise TypeError("observations must be an iterable of RetryObservation")
    checked: list[RetryObservation] = []
    for observation in observations:
        if not isinstance(observation, RetryObservation):
            raise TypeError(
                f"observations must hold RetryObservation items, got {type(observation).__name__}"
            )
        if observation.service not in by_service:
            raise ValueError(f"no retry budget for service {observation.service!r}")
        checked.append(observation)

    checked.sort(key=lambda o: (o.timestamp, o.service, o.retried))
    states = {name: _ServiceState(budget) for name, budget in by_service.items()}
    for observation in checked:
        states[observation.service].observe(observation.timestamp, observation.retried)
    return tuple(states[name].report() for name in sorted(states))
