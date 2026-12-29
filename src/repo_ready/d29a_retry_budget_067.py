"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  Each service gets a :class:`ServiceBudget` that caps
the retry ratio (retries divided by requests) observed inside a sliding time
window.  :class:`RequestRecord` describes one logical request: ``attempts`` is
the total number of attempts made (1 means no retry) and ``failed`` says
whether the request ultimately failed.

Two entry points are provided:

- :func:`evaluate_budget` computes the window statistics for one service at a
  given instant, without any state.
- :class:`RetryBudgetTracker` replays records in time order and drives a
  circuit breaker:

  ``closed`` -> ``open`` when, with at least ``min_requests`` in the window,
  the retry ratio exceeds ``max_retry_ratio``;
  ``open`` -> ``half_open`` once ``cooldown_seconds`` have passed since the
  circuit opened (checked when the next record arrives);
  ``half_open`` -> ``closed`` when the probe request is a first attempt that
  succeeded, or ``half_open`` -> ``open`` again when it retried or failed.

Timestamps are plain numbers (for example seconds from a monotonic clock) and
are never read from the system clock, so results are reproducible.  Invalid
arguments raise :class:`TypeError` for wrong types and :class:`ValueError` for
wrong values (including non-finite numbers and integers too large for float).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
    "STATES",
    "BudgetStatus",
    "CircuitTransition",
    "RequestRecord",
    "RetryBudgetTracker",
    "ServiceBudget",
    "evaluate_budget",
]

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"

#: Circuit states in the order a healthy service moves through them.
STATES = (CLOSED, OPEN, HALF_OPEN)


def _check_service(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _check_real(value: object, field: str) -> float:
    """Return ``value`` as a finite float; reject bool, non-numbers, inf/nan."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return number


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


def _check_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is a fraction in ``[0, 1]``; ``window_seconds`` must be
    positive; ``min_requests`` (>= 1) is the sample size required before the
    budget can be declared exhausted; ``cooldown_seconds`` (>= 0) is how long an
    open circuit waits before allowing a probe.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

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


@dataclass(frozen=True)
class RequestRecord:
    """One logical request: ``attempts`` >= 1 (1 means no retry)."""

    service: str
    timestamp: float
    attempts: int = 1
    failed: bool = False

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_real(self.timestamp, "timestamp")
        _check_int(self.attempts, "attempts", 1)
        _check_bool(self.failed, "failed")

    @property
    def retries(self) -> int:
        return self.attempts - 1


@dataclass(frozen=True)
class BudgetStatus:
    """Window statistics for one service at one instant."""

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    budget_remaining: float
    exhausted: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change caused by the record at ``at``."""

    service: str
    at: float
    from_state: str
    to_state: str
    retry_ratio: float


def _validate_budget(budget: object) -> ServiceBudget:
    if not isinstance(budget, ServiceBudget):
        raise TypeError(f"budget must be a ServiceBudget, got {type(budget).__name__}")
    return budget


def _validate_records(records: object) -> list[RequestRecord]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of RequestRecord")
    checked: list[RequestRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, RequestRecord):
            raise TypeError(
                f"records[{index}] must be a RequestRecord, got {type(record).__name__}"
            )
        checked.append(record)
    return checked


def _window_stats(
    budget: ServiceBudget, records: Iterable[RequestRecord], now: float
) -> tuple[int, int]:
    """Count requests and retries with ``now - window < timestamp <= now``."""
    start = now - budget.window_seconds
    requests = 0
    retries = 0
    for record in records:
        if start < record.timestamp <= now:
            requests += 1
            retries += record.retries
    return requests, retries


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


def evaluate_budget(
    budget: ServiceBudget, records: Iterable[RequestRecord], now: float
) -> BudgetStatus:
    """Return the retry statistics of ``budget.service`` at instant ``now``.

    Only records of that service inside the window are counted.  A record of a
    different service, or one timestamped after ``now``, is rejected.
    """
    _validate_budget(budget)
    checked = _validate_records(records)
    instant = _check_real(now, "now")
    for index, record in enumerate(checked):
        if record.service != budget.service:
            raise ValueError(
                f"records[{index}] belongs to {record.service!r}, "
                f"expected {budget.service!r}"
            )
        if record.timestamp > instant:
            raise ValueError(
                f"records[{index}] timestamp {record.timestamp} is after now={instant}"
            )
    requests, retries = _window_stats(budget, checked, instant)
    ratio = _ratio(requests, retries)
    remaining = budget.max_retry_ratio * requests - retries
    exhausted = requests >= budget.min_requests and ratio > budget.max_retry_ratio
    return BudgetStatus(
        service=budget.service,
        now=instant,
        requests=requests,
        retries=retries,
        retry_ratio=ratio,
        budget_remaining=remaining,
        exhausted=exhausted,
    )


class RetryBudgetTracker:
    """Replay one service's records in time order through a circuit breaker.

    Records must arrive with non-decreasing timestamps; an earlier timestamp is
    rejected so that the outcome never depends on call timing.
    """

    def __init__(self, budget: ServiceBudget) -> None:
        self._budget = _validate_budget(budget)
        self._history: list[RequestRecord] = []
        self._state = CLOSED
        self._opened_at: float | None = None
        self._last_timestamp: float | None = None
        self._transitions: list[CircuitTransition] = []

    @property
    def budget(self) -> ServiceBudget:
        return self._budget

    @property
    def state(self) -> str:
        return self._state

    @property
    def transitions(self) -> tuple[CircuitTransition, ...]:
        return tuple(self._transitions)

    def state_at(self, now: float) -> str:
        """Return the state at ``now`` without recording anything."""
        instant = _check_real(now, "now")
        if self._last_timestamp is not None and instant < self._last_timestamp:
            raise ValueError(
                f"now={instant} is before the last record at {self._last_timestamp}"
            )
        if self._state == OPEN and self._cooldown_elapsed(instant):
            return HALF_OPEN
        return self._state

    def allow_request(self, now: float) -> bool:
        """True unless the circuit is open at ``now``."""
        return self.state_at(now) != OPEN

    def record(self, record: object) -> tuple[CircuitTransition, ...]:
        """Apply one record and return the transitions it caused, in order."""
        if not isinstance(record, RequestRecord):
            raise TypeError(f"record must be a RequestRecord, got {type(record).__name__}")
        if record.service != self._budget.service:
            raise ValueError(
                f"record belongs to {record.service!r}, expected {self._budget.service!r}"
            )
        ts = _check_real(record.timestamp, "timestamp")
        if self._last_timestamp is not None and ts < self._last_timestamp:
            raise ValueError(
                f"record timestamp {ts} is before the last record at {self._last_timestamp}"
            )
        self._last_timestamp = ts
        emitted: list[CircuitTransition] = []

        if self._state == OPEN and self._cooldown_elapsed(ts):
            emitted.append(self._move(HALF_OPEN, ts, 0.0))

        self._history = [
            past for past in self._history if ts - self._budget.window_seconds < past.timestamp
        ]
        self._history.append(record)
        requests, retries = _window_stats(self._budget, self._history, ts)
        ratio = _ratio(requests, retries)

        if self._state == CLOSED:
            if requests >= self._budget.min_requests and ratio > self._budget.max_retry_ratio:
                emitted.append(self._move(OPEN, ts, ratio))
        elif self._state == HALF_OPEN:
            if record.attempts == 1 and not record.failed:
                self._history = []
                emitted.append(self._move(CLOSED, ts, ratio))
            else:
                emitted.append(self._move(OPEN, ts, ratio))
        return tuple(emitted)

    def _cooldown_elapsed(self, instant: float) -> bool:
        assert self._opened_at is not None
        return instant >= self._opened_at + self._budget.cooldown_seconds

    def _move(self, to_state: str, ts: float, ratio: float) -> CircuitTransition:
        transition = CircuitTransition(
            service=self._budget.service,
            at=ts,
            from_state=self._state,
            to_state=to_state,
            retry_ratio=ratio,
        )
        self._state = to_state
        self._opened_at = ts if to_state == OPEN else self._opened_at
        self._transitions.append(transition)
        return transition
