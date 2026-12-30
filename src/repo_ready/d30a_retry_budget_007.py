"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  Each service has a :class:`ServiceBudget` that caps
the share of retried requests (its error budget) inside a sliding time window.
:func:`replay_retry_budgets` replays a sequence of :class:`RetryAttempt`
records in time order and drives a per-service circuit:

- ``closed``: traffic flows.  When the window holds at least
  ``min_requests`` attempts and ``retries / requests`` is greater than
  ``max_retry_ratio``, the circuit opens at that attempt's timestamp.
- ``open``: the circuit stays open until ``cooldown_seconds`` have elapsed
  since it opened.  The first attempt at or after that point moves it to
  ``half_open``.
- ``half_open``: the window is empty.  The next attempt is a probe: a retry
  re-opens the circuit (restarting the cooldown); a first attempt closes it.

Transitions are driven only by the timestamps of the records, never by the
wall clock, so the same input always yields the same output.  Window
membership is ``(timestamp - window_seconds, timestamp]``.  Records are
processed in ``(timestamp, service, retry)`` order, so ties are deterministic.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
    "STATES",
    "CircuitSnapshot",
    "CircuitTransition",
    "ReplayResult",
    "RetryAttempt",
    "ServiceBudget",
    "replay_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"

#: Circuit states in lifecycle order.
STATES = (CLOSED, OPEN, HALF_OPEN)


def _check_service(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _check_real(value: object, field_name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} is too large to be a finite float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _check_int(value: object, field_name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


def _check_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service.

    - ``service``: non-empty name.
    - ``max_retry_ratio``: allowed share of retries in ``[0, 1]``.
    - ``window_seconds``: sliding window length, greater than 0.
    - ``min_requests``: attempts required in the window before the budget is
      enforced, at least 1.
    - ``cooldown_seconds``: time an open circuit waits before probing, at least 0.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int
    cooldown_seconds: float

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = _check_real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio}")
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise ValueError(f"window_seconds must be > 0, got {window}")
        _check_int(self.min_requests, "min_requests", 1)
        cooldown = _check_real(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0.0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown}")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RetryAttempt:
    """One request to ``service`` at ``timestamp`` seconds; ``retry`` marks a retried call."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        timestamp = _check_real(self.timestamp, "timestamp")
        if timestamp < 0.0:
            raise ValueError(f"timestamp must be >= 0, got {timestamp}")
        _check_bool(self.retry, "retry")
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change for ``service`` at ``timestamp``.

    ``retry_ratio``, ``requests`` and ``retries`` describe the window at the
    moment of the change.  They are ``None``/0 when the change does not depend
    on the window, as with the open-to-half-open move.
    """

    service: str
    timestamp: float
    from_state: str
    to_state: str
    retry_ratio: float | None
    requests: int
    retries: int


@dataclass(frozen=True)
class CircuitSnapshot:
    """Final state of one service after the replay."""

    service: str
    state: str
    retry_ratio: float | None
    requests: int
    retries: int
    opened_at: float | None


@dataclass(frozen=True)
class ReplayResult:
    """Transitions in replay order and one snapshot per budgeted service, sorted by name."""

    transitions: tuple[CircuitTransition, ...] = field(default=())
    snapshots: tuple[CircuitSnapshot, ...] = field(default=())


class _Circuit:
    """Mutable replay state for one service; internal to :func:`replay_retry_budgets`."""

    def __init__(self, budget: ServiceBudget) -> None:
        self.budget = budget
        self.state = CLOSED
        self.opened_at: float | None = None
        self.window: deque[tuple[float, bool]] = deque()
        self.requests = 0
        self.retries = 0

    def _reset_window(self) -> None:
        self.window.clear()
        self.requests = 0
        self.retries = 0

    def _evict(self, now: float) -> None:
        cutoff = now - self.budget.window_seconds
        while self.window and self.window[0][0] <= cutoff:
            _, was_retry = self.window.popleft()
            self.requests -= 1
            if was_retry:
                self.retries -= 1

    def _add(self, timestamp: float, retry: bool) -> None:
        self.window.append((timestamp, retry))
        self.requests += 1
        if retry:
            self.retries += 1

    def ratio(self) -> float | None:
        if self.requests == 0:
            return None
        return self.retries / self.requests

    def _transition(
        self, out: list[CircuitTransition], timestamp: float, to_state: str
    ) -> None:
        out.append(
            CircuitTransition(
                service=self.budget.service,
                timestamp=timestamp,
                from_state=self.state,
                to_state=to_state,
                retry_ratio=self.ratio(),
                requests=self.requests,
                retries=self.retries,
            )
        )
        self.state = to_state

    def feed(self, attempt: RetryAttempt, out: list[CircuitTransition]) -> None:
        now = attempt.timestamp
        if self.state == OPEN and self.opened_at is not None:
            if now - self.opened_at >= self.budget.cooldown_seconds:
                self._reset_window()
                self._transition(out, now, HALF_OPEN)
        if self.state == HALF_OPEN:
            if attempt.retry:
                self.opened_at = now
                self._transition(out, now, OPEN)
            else:
                self.opened_at = None
                self._transition(out, now, CLOSED)
            return

        self._evict(now)
        self._add(now, attempt.retry)
        self._evict(now)
        if self.state == CLOSED and self.requests >= self.budget.min_requests:
            ratio = self.retries / self.requests
            if ratio > self.budget.max_retry_ratio:
                self.opened_at = now
                self._transition(out, now, OPEN)

    def snapshot(self) -> CircuitSnapshot:
        return CircuitSnapshot(
            service=self.budget.service,
            state=self.state,
            retry_ratio=self.ratio(),
            requests=self.requests,
            retries=self.retries,
            opened_at=self.opened_at,
        )


def replay_retry_budgets(
    budgets: Iterable[ServiceBudget], attempts: Iterable[RetryAttempt]
) -> ReplayResult:
    """Replay ``attempts`` against ``budgets`` and return transitions and final snapshots.

    Every attempt must name a service that has a budget.  Each service may
    have only one budget.  Empty ``attempts`` are allowed, and each budgeted
    service then gets a closed snapshot with no traffic.
    """
    if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
        raise TypeError("budgets must be an iterable of ServiceBudget")
    if isinstance(attempts, (str, bytes)) or not isinstance(attempts, Iterable):
        raise TypeError("attempts must be an iterable of RetryAttempt")

    circuits: dict[str, _Circuit] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError(
                f"budgets must contain ServiceBudget, got {type(budget).__name__}"
            )
        if budget.service in circuits:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        circuits[budget.service] = _Circuit(budget)

    records: list[RetryAttempt] = []
    for attempt in attempts:
        if not isinstance(attempt, RetryAttempt):
            raise TypeError(
                f"attempts must contain RetryAttempt, got {type(attempt).__name__}"
            )
        if attempt.service not in circuits:
            raise ValueError(f"attempt for unbudgeted service {attempt.service!r}")
        records.append(attempt)
    records.sort(key=lambda a: (a.timestamp, a.service, a.retry))

    transitions: list[CircuitTransition] = []
    for attempt in records:
        circuits[attempt.service].feed(attempt, transitions)

    snapshots = tuple(circuits[name].snapshot() for name in sorted(circuits))
    return ReplayResult(transitions=tuple(transitions), snapshots=snapshots)
