"""Track sliding-window retry ratios against per-service error budgets.

Variant d29a-107.  Pure standard library, no clock access: every timestamp is
supplied by the caller (for example seconds from a monotonic clock), which
keeps the state machine fully deterministic and testable.

Model
-----
- :class:`ErrorBudget` declares, per service, the largest tolerated retry
  ratio (retries divided by attempts) over a sliding window, the minimum
  number of attempts before the budget is enforced, and the cooldown after
  which an open circuit allows a probe.
- :class:`RetryAttempt` records one call made against a service.
- :class:`RetryBudgetTracker` keeps the attempts of each service inside the
  window and runs a circuit per service:

  ``closed``     retries are allowed.  When the window holds at least
                 ``min_attempts`` attempts and its retry ratio exceeds the
                 budget, the circuit opens at the timestamp of that attempt.
  ``open``       retries are refused until ``cooldown_seconds`` have passed
                 since the circuit opened; then it becomes ``half_open``.
  ``half_open``  retries are allowed as probes.  The first retry recorded
                 decides: a success closes the circuit and clears the window,
                 a failure re-opens it.

Timestamps must be finite, non-negative real numbers and must not decrease
for a given service.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CIRCUIT_STATES",
    "CircuitSnapshot",
    "ErrorBudget",
    "RetryAttempt",
    "RetryBudgetTracker",
]

#: Circuit states, from fully open for traffic to fully refusing it.
CIRCUIT_STATES = ("closed", "half_open", "open")

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


def _real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, int):
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _timestamp(value: object, name: str) -> float:
    number = _real(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {number!r}")
    return number


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is a fraction in ``[0, 1]``; ``window_seconds`` and
    ``cooldown_seconds`` are durations (``window_seconds`` must be positive,
    ``cooldown_seconds`` may be zero); ``min_attempts`` is at least 1.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_attempts: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        _non_empty_str(self.service, "service")
        ratio = _real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        window = _real(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError(f"window_seconds must be positive, got {window!r}")
        if isinstance(self.min_attempts, bool) or not isinstance(self.min_attempts, int):
            raise TypeError(
                f"min_attempts must be an int, got {type(self.min_attempts).__name__}"
            )
        if self.min_attempts < 1:
            raise ValueError(f"min_attempts must be at least 1, got {self.min_attempts!r}")
        cooldown = _real(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0:
            raise ValueError(f"cooldown_seconds must be non-negative, got {cooldown!r}")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RetryAttempt:
    """One call against ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    is_retry: bool
    succeeded: bool

    def __post_init__(self) -> None:
        _non_empty_str(self.service, "service")
        object.__setattr__(self, "timestamp", _timestamp(self.timestamp, "timestamp"))
        _bool(self.is_retry, "is_retry")
        _bool(self.succeeded, "succeeded")


@dataclass(frozen=True)
class CircuitSnapshot:
    """Point-in-time view of one service's window and circuit."""

    service: str
    state: str
    attempts: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    opened_at: float | None


@dataclass
class _ServiceState:
    budget: ErrorBudget
    window: deque[tuple[float, bool]] = field(default_factory=deque)
    state: str = CLOSED
    opened_at: float | None = None
    last_seen: float | None = None


class RetryBudgetTracker:
    """Sliding-window retry budgets and circuit state for a set of services."""

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes)):
            raise TypeError("budgets must be an iterable of ErrorBudget, not a string")
        try:
            items = list(budgets)
        except TypeError as exc:
            raise TypeError("budgets must be an iterable of ErrorBudget") from exc
        self._services: dict[str, _ServiceState] = {}
        for budget in items:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"budgets must contain ErrorBudget, got {type(budget).__name__}"
                )
            if budget.service in self._services:
                raise ValueError(f"duplicate error budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget=budget)

    @property
    def services(self) -> tuple[str, ...]:
        """Tracked service names in sorted order."""
        return tuple(sorted(self._services))

    def _lookup(self, service: object) -> _ServiceState:
        name = _non_empty_str(service, "service")
        try:
            return self._services[name]
        except KeyError:
            raise ValueError(f"no error budget configured for service {name!r}") from None

    def _check_time(self, entry: _ServiceState, timestamp: float) -> None:
        if entry.last_seen is not None and timestamp < entry.last_seen:
            raise ValueError(
                f"timestamp {timestamp!r} is earlier than last seen {entry.last_seen!r}"
            )
        entry.last_seen = timestamp

    def _prune(self, entry: _ServiceState, now: float) -> None:
        cutoff = now - entry.budget.window_seconds
        while entry.window and entry.window[0][0] <= cutoff:
            entry.window.popleft()

    def _advance(self, entry: _ServiceState, now: float) -> None:
        if entry.state == OPEN and entry.opened_at is not None:
            if now - entry.opened_at >= entry.budget.cooldown_seconds:
                entry.state = HALF_OPEN

    @staticmethod
    def _counts(entry: _ServiceState) -> tuple[int, int]:
        attempts = len(entry.window)
        retries = sum(1 for _, is_retry in entry.window if is_retry)
        return attempts, retries

    def record(self, attempt: RetryAttempt) -> CircuitSnapshot:
        """Record an attempt, apply circuit transitions and return the snapshot."""
        if not isinstance(attempt, RetryAttempt):
            raise TypeError(f"attempt must be a RetryAttempt, got {type(attempt).__name__}")
        entry = self._lookup(attempt.service)
        now = attempt.timestamp
        self._check_time(entry, now)
        self._advance(entry, now)

        if entry.state == HALF_OPEN:
            if attempt.is_retry and attempt.succeeded:
                # A successful probe closes the circuit with a fresh window.
                entry.state = CLOSED
                entry.opened_at = None
                entry.window.clear()
                return self._snapshot(entry)
            if attempt.is_retry:
                self._open(entry, now)
            entry.window.append((now, attempt.is_retry))
        else:
            entry.window.append((now, attempt.is_retry))
            self._prune(entry, now)
            if entry.state == CLOSED and self._over_budget(entry):
                self._open(entry, now)
        return self._snapshot(entry)

    def allow_retry(self, service: str, now: float) -> bool:
        """Return whether a retry against ``service`` may proceed at ``now``."""
        entry = self._lookup(service)
        timestamp = _timestamp(now, "now")
        self._check_time(entry, timestamp)
        self._advance(entry, timestamp)
        return entry.state != OPEN

    def snapshot(self, service: str, now: float) -> CircuitSnapshot:
        """Return the window and circuit state of ``service`` as of ``now``."""
        entry = self._lookup(service)
        timestamp = _timestamp(now, "now")
        self._check_time(entry, timestamp)
        self._prune(entry, timestamp)
        self._advance(entry, timestamp)
        return self._snapshot(entry)

    def snapshots(self, now: float) -> tuple[CircuitSnapshot, ...]:
        """Snapshot every tracked service at ``now``, sorted by service name."""
        return tuple(self.snapshot(name, now) for name in self.services)

    def _open(self, entry: _ServiceState, now: float) -> None:
        entry.state = OPEN
        entry.opened_at = now

    def _over_budget(self, entry: _ServiceState) -> bool:
        attempts, retries = self._counts(entry)
        if attempts < entry.budget.min_attempts:
            return False
        return retries / attempts > entry.budget.max_retry_ratio

    def _snapshot(self, entry: _ServiceState) -> CircuitSnapshot:
        attempts, retries = self._counts(entry)
        ratio = retries / attempts if attempts else 0.0
        return CircuitSnapshot(
            service=entry.budget.service,
            state=entry.state,
            attempts=attempts,
            retries=retries,
            retry_ratio=ratio,
            max_retry_ratio=entry.budget.max_retry_ratio,
            opened_at=entry.opened_at,
        )
