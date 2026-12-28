"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d28f-067).  Each service has an
:class:`ErrorBudget` that allows at most ``max_retry_ratio`` of the requests
in a sliding window of ``window_seconds`` to be retries.  Requests are
described by :class:`RetryObservation` records and replayed in a fixed order
by :func:`evaluate_retry_budgets`, which returns one
:class:`ServiceRetryStatus` per budget.

Circuit behaviour per service (deterministic, purely a function of the
inputs):

- ``closed``: requests are admitted into the window.  When the window holds
  at least ``min_requests`` requests and its retry ratio is strictly greater
  than ``max_retry_ratio``, the circuit opens at that request's timestamp.
- ``open``: observations are dropped until ``cooldown_seconds`` have passed
  since the opening.
- ``half_open``: reached once the cooldown has passed.  The next observation
  is the probe: a non-failed probe closes the circuit and clears the window,
  a failed probe opens it again at the probe's timestamp.

A circuit that is open at ``now`` whose cooldown has elapsed is reported as
``half_open``; no transition is recorded for that projection.

Observations are ordered by ``(timestamp, is_retry, failed)``, so the result
does not depend on the order in which the records were supplied.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
    "STATES",
    "CircuitTransition",
    "ErrorBudget",
    "RetryObservation",
    "ServiceRetryStatus",
    "evaluate_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"

#: Circuit states, in the order they are reported.
STATES = (CLOSED, OPEN, HALF_OPEN)


def _check_service(service: object) -> str:
    if not isinstance(service, str):
        raise TypeError(f"service must be a str, got {type(service).__name__}")
    if not service.strip():
        raise ValueError("service must be a non-empty string")
    return service


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large to be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class RetryObservation:
    """One request against ``service`` at ``timestamp`` (seconds).

    ``is_retry`` marks the request as a retry; ``failed`` marks its outcome,
    which only matters when the request is the probe of a half-open circuit.
    """

    service: str
    timestamp: float
    is_retry: bool
    failed: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        object.__setattr__(self, "timestamp", _check_real("timestamp", self.timestamp))
        if self.timestamp < 0:
            raise ValueError(f"timestamp must be >= 0, got {self.timestamp!r}")
        _check_bool("is_retry", self.is_retry)
        _check_bool("failed", self.failed)


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget of one service.

    - ``max_retry_ratio``: largest allowed share of retries in the window,
      in ``[0, 1]``;
    - ``window_seconds``: length of the sliding window, ``> 0``;
    - ``min_requests``: requests required in the window before the ratio is
      enforced, an integer ``>= 1``;
    - ``cooldown_seconds``: time an open circuit waits before a probe, ``>= 0``.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int
    cooldown_seconds: float

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_real("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        object.__setattr__(self, "max_retry_ratio", ratio)
        window = _check_real("window_seconds", self.window_seconds)
        if window <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window!r}")
        object.__setattr__(self, "window_seconds", window)
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError(
                f"min_requests must be an int, got {type(self.min_requests).__name__}"
            )
        if self.min_requests < 1:
            raise ValueError(f"min_requests must be >= 1, got {self.min_requests!r}")
        cooldown = _check_real("cooldown_seconds", self.cooldown_seconds)
        if cooldown < 0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown!r}")
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change recorded while replaying observations."""

    service: str
    from_state: str
    to_state: str
    timestamp: float


@dataclass(frozen=True)
class ServiceRetryStatus:
    """Circuit state and retry ratio of one service at the evaluation time.

    While the circuit is closed, ``window_requests``, ``window_retries`` and
    ``retry_ratio`` describe the sliding window at ``now``.  Otherwise they
    describe the window that tripped the circuit.  ``opened_at`` is the time
    of the latest opening, or ``None`` if the circuit never opened.
    """

    service: str
    state: str
    retry_ratio: float
    window_requests: int
    window_retries: int
    opened_at: float | None
    transitions: tuple[CircuitTransition, ...] = field(default=())


def _validate_budgets(budgets: object) -> tuple[ErrorBudget, ...]:
    if not isinstance(budgets, (list, tuple)):
        raise TypeError("budgets must be a list or tuple of ErrorBudget")
    seen: set[str] = set()
    for budget in budgets:
        if not isinstance(budget, ErrorBudget):
            raise TypeError(f"budgets must hold ErrorBudget, got {type(budget).__name__}")
        if budget.service in seen:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        seen.add(budget.service)
    return tuple(sorted(budgets, key=lambda b: b.service))


def _validate_observations(observations: object) -> tuple[RetryObservation, ...]:
    if not isinstance(observations, (list, tuple)):
        raise TypeError("observations must be a list or tuple of RetryObservation")
    for observation in observations:
        if not isinstance(observation, RetryObservation):
            raise TypeError(
                f"observations must hold RetryObservation, got {type(observation).__name__}"
            )
    return tuple(
        sorted(observations, key=lambda o: (o.timestamp, o.is_retry, o.failed))
    )


def _replay(
    budget: ErrorBudget, events: Sequence[RetryObservation], now: float
) -> ServiceRetryStatus:
    """Replay one service's ordered observations and report its state at ``now``."""
    state = CLOSED
    window: deque[tuple[float, bool]] = deque()
    retries = 0
    snapshot = (0, 0)  # (requests, retries) of the window that tripped the circuit
    opened_at: float | None = None
    transitions: list[CircuitTransition] = []

    def move(to_state: str, timestamp: float) -> None:
        nonlocal state
        transitions.append(CircuitTransition(budget.service, state, to_state, timestamp))
        state = to_state

    def trip(timestamp: float) -> None:
        nonlocal opened_at
        opened_at = timestamp
        move(OPEN, timestamp)

    for event in events:
        ts = event.timestamp
        if state == OPEN and opened_at is not None and ts - opened_at >= budget.cooldown_seconds:
            move(HALF_OPEN, ts)
        if state == OPEN:
            continue  # dropped while the circuit is open
        if state == HALF_OPEN:
            if event.failed:
                trip(ts)
            else:
                window.clear()
                retries = 0
                move(CLOSED, ts)
            continue
        window.append((ts, event.is_retry))
        retries += int(event.is_retry)
        while window and window[0][0] <= ts - budget.window_seconds:
            _, was_retry = window.popleft()
            retries -= int(was_retry)
        requests = len(window)
        if requests >= budget.min_requests and retries / requests > budget.max_retry_ratio:
            snapshot = (requests, retries)
            trip(ts)
            window.clear()
            retries = 0

    if state == CLOSED:
        while window and window[0][0] <= now - budget.window_seconds:
            _, was_retry = window.popleft()
            retries -= int(was_retry)
        requests = len(window)
        window_requests, window_retries = requests, retries
    else:
        window_requests, window_retries = snapshot
    ratio = window_retries / window_requests if window_requests else 0.0

    reported = state
    if state == OPEN and opened_at is not None and now - opened_at >= budget.cooldown_seconds:
        reported = HALF_OPEN
    return ServiceRetryStatus(
        service=budget.service,
        state=reported,
        retry_ratio=ratio,
        window_requests=window_requests,
        window_retries=window_retries,
        opened_at=opened_at,
        transitions=tuple(transitions),
    )


def evaluate_retry_budgets(
    budgets: Sequence[ErrorBudget],
    observations: Sequence[RetryObservation],
    *,
    now: float,
) -> list[ServiceRetryStatus]:
    """Return the retry-budget status of every budgeted service at ``now``.

    The result is sorted by service name and holds one entry per budget, even
    for services without observations (those are ``closed`` with ratio 0.0).

    Raises :class:`TypeError` for arguments of the wrong type and
    :class:`ValueError` for invalid values, duplicate budgets, observations of
    services without a budget, or observations later than ``now``.
    """
    checked_budgets = _validate_budgets(budgets)
    checked_observations = _validate_observations(observations)
    current = _check_real("now", now)
    if current < 0:
        raise ValueError(f"now must be >= 0, got {current!r}")

    by_service: dict[str, list[RetryObservation]] = {b.service: [] for b in checked_budgets}
    for observation in checked_observations:
        if observation.service not in by_service:
            raise ValueError(f"observation for unknown service {observation.service!r}")
        if observation.timestamp > current:
            raise ValueError(
                f"observation at {observation.timestamp!r} is later than now={current!r}"
            )
        by_service[observation.service].append(observation)

    return [
        _replay(budget, by_service[budget.service], current) for budget in checked_budgets
    ]
