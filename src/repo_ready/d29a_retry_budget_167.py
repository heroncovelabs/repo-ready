"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  Each request attempt is reported as a
:class:`RetryObservation` (service, timestamp in seconds, whether the attempt
was a retry).  A :class:`ServiceBudget` states the largest tolerated retry
ratio for a service over a sliding window.

:func:`replay_circuit` replays the observations of one service in a fixed
order (timestamp, then input position) and tracks the retry ratio over the
window ending at each observation:

- the circuit **opens** when the window holds at least ``min_attempts``
  attempts and its retry ratio is strictly greater than ``max_retry_ratio``;
- an open circuit **closes** again once ``cooldown_seconds`` have passed since
  it opened and the window ratio is back within the budget.

:func:`replay_all` does the same for several services at once.  Results are
ordered by service name, so the output is deterministic.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "CircuitReplay",
    "CircuitTransition",
    "RetryObservation",
    "ServiceBudget",
    "WindowSample",
    "replay_all",
    "replay_circuit",
]

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"


def _check_service(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{label} must not be empty")
    return value


def _check_real(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} is too large") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _check_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}")
    return value


def _check_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a bool, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class RetryObservation:
    """One request attempt for ``service`` at ``timestamp`` seconds.

    ``is_retry`` is ``True`` when the attempt was a retry of an earlier one.
    """

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        timestamp = _check_real(self.timestamp, "timestamp")
        if timestamp < 0:
            raise ValueError(f"timestamp must be >= 0, got {self.timestamp}")
        _check_bool(self.is_retry, "is_retry")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for ``service``.

    ``max_retry_ratio`` is a fraction in ``[0, 1]``; the window spans
    ``window_seconds`` seconds (exclusive of its start, inclusive of its end).
    ``min_attempts`` is the number of attempts the window needs before the
    ratio can open the circuit.  ``cooldown_seconds`` is the minimum time an
    open circuit stays open.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_attempts: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = _check_real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio}")
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window}")
        _check_int(self.min_attempts, "min_attempts", 1)
        cooldown = _check_real(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown}")


@dataclass(frozen=True)
class WindowSample:
    """Window state right after one observation was applied."""

    timestamp: float
    attempts: int
    retries: int
    ratio: float
    state: str


@dataclass(frozen=True)
class CircuitTransition:
    """The circuit changed to ``state`` at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    ratio: float
    attempts: int
    retries: int


@dataclass(frozen=True)
class CircuitReplay:
    """Result of replaying one service's observations against its budget."""

    service: str
    final_state: str
    samples: tuple[WindowSample, ...] = field(default_factory=tuple)
    transitions: tuple[CircuitTransition, ...] = field(default_factory=tuple)


def _sorted_observations(observations: Iterable[object]) -> list[RetryObservation]:
    if isinstance(observations, (str, bytes, Mapping)) or not isinstance(
        observations, Iterable
    ):
        raise TypeError("observations must be an iterable of RetryObservation")
    indexed: list[tuple[float, int, RetryObservation]] = []
    for position, item in enumerate(observations):
        if not isinstance(item, RetryObservation):
            raise TypeError(
                f"observations[{position}] must be a RetryObservation, "
                f"not {type(item).__name__}"
            )
        indexed.append((item.timestamp, position, item))
    indexed.sort(key=lambda entry: (entry[0], entry[1]))
    return [entry[2] for entry in indexed]


def _check_budget(budget: object) -> ServiceBudget:
    if not isinstance(budget, ServiceBudget):
        raise TypeError(f"budget must be a ServiceBudget, not {type(budget).__name__}")
    return budget


def replay_circuit(
    observations: Iterable[RetryObservation], budget: ServiceBudget
) -> CircuitReplay:
    """Replay ``observations`` for ``budget.service`` and track the circuit.

    Observations of other services raise ``ValueError``.  Observations with
    equal timestamps are applied in input order.  An empty input yields a
    closed circuit with no samples and no transitions.
    """
    budget = _check_budget(budget)
    ordered = _sorted_observations(observations)
    for item in ordered:
        if item.service != budget.service:
            raise ValueError(
                f"observation for {item.service!r} given to budget for "
                f"{budget.service!r}"
            )

    window: deque[RetryObservation] = deque()
    retries = 0
    state = CIRCUIT_CLOSED
    opened_at = 0.0
    samples: list[WindowSample] = []
    transitions: list[CircuitTransition] = []

    for item in ordered:
        window.append(item)
        if item.is_retry:
            retries += 1
        horizon = item.timestamp - budget.window_seconds
        while window and window[0].timestamp <= horizon:
            evicted = window.popleft()
            if evicted.is_retry:
                retries -= 1

        attempts = len(window)
        ratio = retries / attempts if attempts else 0.0
        enough = attempts >= budget.min_attempts
        breached = enough and ratio > budget.max_retry_ratio

        previous = state
        if state == CIRCUIT_CLOSED and breached:
            state = CIRCUIT_OPEN
            opened_at = item.timestamp
        elif (
            state == CIRCUIT_OPEN
            and not breached
            and item.timestamp - opened_at >= budget.cooldown_seconds
        ):
            state = CIRCUIT_CLOSED

        samples.append(
            WindowSample(
                timestamp=item.timestamp,
                attempts=attempts,
                retries=retries,
                ratio=ratio,
                state=state,
            )
        )
        if state != previous:
            transitions.append(
                CircuitTransition(
                    service=budget.service,
                    timestamp=item.timestamp,
                    state=state,
                    ratio=ratio,
                    attempts=attempts,
                    retries=retries,
                )
            )

    return CircuitReplay(
        service=budget.service,
        final_state=state,
        samples=tuple(samples),
        transitions=tuple(transitions),
    )


def replay_all(
    observations: Iterable[RetryObservation], budgets: Iterable[ServiceBudget]
) -> tuple[CircuitReplay, ...]:
    """Replay observations for several services; one budget per service.

    Every service with observations needs a budget, and every budget must
    name a distinct service.  Services without observations are still
    reported as closed.  Results are sorted by service name.
    """
    if isinstance(budgets, (str, bytes, Mapping)) or not isinstance(budgets, Iterable):
        raise TypeError("budgets must be an iterable of ServiceBudget")
    by_service: dict[str, ServiceBudget] = {}
    for position, budget in enumerate(budgets):
        checked = _check_budget(budget)
        if checked.service in by_service:
            raise ValueError(f"duplicate budget for service {checked.service!r}")
        by_service[checked.service] = checked

    grouped: dict[str, list[RetryObservation]] = {name: [] for name in by_service}
    for item in _sorted_observations(observations):
        if item.service not in by_service:
            raise ValueError(f"no budget for service {item.service!r}")
        grouped[item.service].append(item)

    return tuple(
        replay_circuit(grouped[name], by_service[name]) for name in sorted(by_service)
    )
