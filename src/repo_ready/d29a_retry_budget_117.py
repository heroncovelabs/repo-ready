"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d29a-117. Pure standard-library module.

Each service has an ``ErrorBudget`` that caps the share of retried attempts
(``retries / attempts``) inside a sliding window of ``window_ms`` milliseconds.
``RetryBudgetTracker`` ingests ``AttemptRecord`` values and, on ``evaluate``,
computes per-service window statistics and advances a circuit breaker:

- ``CLOSED`` opens (``OPEN``) when the window holds at least ``min_attempts``
  attempts and the retry ratio is strictly greater than ``max_retry_ratio``.
- ``OPEN`` stays open until ``cooldown_ms`` has elapsed since it opened; then it
  returns to ``CLOSED`` and the budget is checked again at that same instant.

Time is an integer number of milliseconds supplied by the caller. Evaluation
times must never move backwards, which keeps every transition reproducible.
Records that fall out of a service's window are discarded during evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Union

__all__ = [
    "AttemptRecord",
    "CircuitState",
    "ErrorBudget",
    "RetryBudgetTracker",
    "ServiceSnapshot",
    "WindowStats",
    "compute_window_stats",
    "advance_circuit",
]

Number = Union[int, float]


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require_str(name: str, value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_ratio(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return float(value)


def _require_now(name: str, value: object) -> int:
    return _require_int(name, value, minimum=0)


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptRecord:
    """One request attempt observed for ``service`` at ``timestamp_ms``.

    ``is_retry`` marks the attempt as a retry of an earlier attempt; ``failed``
    records whether the attempt failed. Both feed the window statistics.
    """

    service: str
    timestamp_ms: int
    is_retry: bool
    failed: bool

    def __post_init__(self) -> None:
        _require_str("service", self.service)
        _require_now("timestamp_ms", self.timestamp_ms)
        _require_bool("is_retry", self.is_retry)
        _require_bool("failed", self.failed)


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    - ``max_retry_ratio``: allowed retries/attempts in ``[0, 1]``; exceeding it
      (strictly) trips the circuit once ``min_attempts`` is reached.
    - ``window_ms``: sliding window length, ``>= 1``.
    - ``min_attempts``: minimum attempts in the window before the ratio counts.
    - ``cooldown_ms``: how long an open circuit stays open, ``>= 0``.
    """

    service: str
    max_retry_ratio: float
    window_ms: int
    min_attempts: int = 1
    cooldown_ms: int = 0

    def __post_init__(self) -> None:
        _require_str("service", self.service)
        ratio = _require_ratio("max_retry_ratio", self.max_retry_ratio)
        object.__setattr__(self, "max_retry_ratio", ratio)
        _require_int("window_ms", self.window_ms, minimum=1)
        _require_int("min_attempts", self.min_attempts, minimum=1)
        _require_int("cooldown_ms", self.cooldown_ms, minimum=0)


@dataclass(frozen=True)
class WindowStats:
    """Attempt counts inside one service's window and their retry ratio."""

    attempts: int
    retries: int
    failures: int

    @property
    def retry_ratio(self) -> float:
        """Retries divided by attempts; ``0.0`` for an empty window."""
        if self.attempts == 0:
            return 0.0
        return self.retries / self.attempts


@dataclass(frozen=True)
class ServiceSnapshot:
    """Evaluation result for one service at one instant."""

    service: str
    now_ms: int
    stats: WindowStats
    state: CircuitState
    opened_at_ms: int | None


@dataclass
class _Circuit:
    state: CircuitState = CircuitState.CLOSED
    opened_at_ms: int | None = None


@dataclass
class _ServiceEntry:
    budget: ErrorBudget
    records: list[AttemptRecord] = field(default_factory=list)
    circuit: _Circuit = field(default_factory=_Circuit)


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


def compute_window_stats(
    records: Iterable[AttemptRecord],
    *,
    now_ms: int,
    window_ms: int,
    service: str | None = None,
) -> WindowStats:
    """Count attempts with ``now_ms - window_ms < timestamp_ms <= now_ms``.

    When ``service`` is given, only records for that service are counted.
    Records timestamped after ``now_ms`` are rejected as invalid input.
    """
    now = _require_now("now_ms", now_ms)
    window = _require_int("window_ms", window_ms, minimum=1)
    if service is not None:
        _require_str("service", service)
    lower = now - window
    attempts = retries = failures = 0
    for record in records:
        if not isinstance(record, AttemptRecord):
            raise TypeError(
                f"records must contain AttemptRecord, got {type(record).__name__}"
            )
        if service is not None and record.service != service:
            continue
        if record.timestamp_ms > now:
            raise ValueError(
                f"record timestamp {record.timestamp_ms} is after now_ms {now}"
            )
        if record.timestamp_ms <= lower:
            continue
        attempts += 1
        retries += record.is_retry
        failures += record.failed
    return WindowStats(attempts=attempts, retries=retries, failures=failures)


def advance_circuit(
    circuit_state: CircuitState,
    opened_at_ms: int | None,
    *,
    stats: WindowStats,
    budget: ErrorBudget,
    now_ms: int,
) -> tuple[CircuitState, int | None]:
    """Return the next ``(state, opened_at_ms)`` for one service.

    The transition is a pure function of its inputs, so repeated calls with the
    same arguments always agree.
    """
    if not isinstance(circuit_state, CircuitState):
        raise TypeError("circuit_state must be a CircuitState")
    if not isinstance(stats, WindowStats):
        raise TypeError("stats must be a WindowStats")
    if not isinstance(budget, ErrorBudget):
        raise TypeError("budget must be an ErrorBudget")
    now = _require_now("now_ms", now_ms)
    if opened_at_ms is not None:
        _require_now("opened_at_ms", opened_at_ms)
        if opened_at_ms > now:
            raise ValueError("opened_at_ms must not be after now_ms")
    if circuit_state is CircuitState.OPEN:
        if opened_at_ms is None:
            raise ValueError("an open circuit requires opened_at_ms")
        if now - opened_at_ms < budget.cooldown_ms:
            return CircuitState.OPEN, opened_at_ms
        circuit_state, opened_at_ms = CircuitState.CLOSED, None
    if stats.attempts >= budget.min_attempts and stats.retry_ratio > budget.max_retry_ratio:
        return CircuitState.OPEN, now
    return CircuitState.CLOSED, None


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


class RetryBudgetTracker:
    """Track attempts against per-service retry budgets.

    Usage: construct with unique ``ErrorBudget`` values, call ``record`` for each
    observed attempt, then call ``evaluate(now_ms)`` to get snapshots sorted by
    service name.
    """

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        entries: dict[str, _ServiceEntry] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"budgets must contain ErrorBudget, got {type(budget).__name__}"
                )
            if budget.service in entries:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            entries[budget.service] = _ServiceEntry(budget=budget)
        self._entries: Mapping[str, _ServiceEntry] = entries
        self._last_now: int | None = None

    @property
    def services(self) -> tuple[str, ...]:
        """Configured service names in sorted order."""
        return tuple(sorted(self._entries))

    def record(self, attempt: AttemptRecord) -> None:
        """Store one attempt. Unknown services are rejected."""
        if not isinstance(attempt, AttemptRecord):
            raise TypeError(
                f"attempt must be an AttemptRecord, got {type(attempt).__name__}"
            )
        entry = self._entries.get(attempt.service)
        if entry is None:
            raise ValueError(f"no error budget configured for {attempt.service!r}")
        entry.records.append(attempt)

    def evaluate(self, now_ms: int) -> tuple[ServiceSnapshot, ...]:
        """Advance every circuit to ``now_ms`` and return sorted snapshots.

        Evaluation times must be non-decreasing across calls. Recorded attempts
        timestamped after ``now_ms`` make the evaluation fail with ValueError.
        """
        now = _require_now("now_ms", now_ms)
        if self._last_now is not None and now < self._last_now:
            raise ValueError(
                f"now_ms must not move backwards: {now} < {self._last_now}"
            )
        for entry in self._entries.values():
            if any(r.timestamp_ms > now for r in entry.records):
                raise ValueError(f"recorded attempt is after now_ms {now}")
        snapshots: list[ServiceSnapshot] = []
        for name in sorted(self._entries):
            entry = self._entries[name]
            budget = entry.budget
            lower = now - budget.window_ms
            entry.records = [r for r in entry.records if r.timestamp_ms > lower]
            stats = compute_window_stats(
                entry.records, now_ms=now, window_ms=budget.window_ms, service=name
            )
            state, opened_at = advance_circuit(
                entry.circuit.state,
                entry.circuit.opened_at_ms,
                stats=stats,
                budget=budget,
                now_ms=now,
            )
            entry.circuit = _Circuit(state=state, opened_at_ms=opened_at)
            snapshots.append(
                ServiceSnapshot(
                    service=name,
                    now_ms=now,
                    stats=stats,
                    state=state,
                    opened_at_ms=opened_at,
                )
            )
        self._last_now = now
        return tuple(snapshots)
