"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d30a-037.  Each service has a retry budget: the largest fraction of
its attempts inside a sliding time window that may be retries.  A
:class:`RetryBudgetTracker` consumes timestamped :class:`AttemptRecord` values
and moves each service through a three-state circuit:

* ``CLOSED`` -- normal operation.  Trips to ``OPEN`` when the window holds at
  least ``min_samples`` attempts and the retry ratio is strictly greater than
  ``max_retry_ratio``.
* ``OPEN`` -- retries are refused.  After ``cooldown_seconds`` have passed
  since the circuit opened it moves to ``HALF_OPEN``.
* ``HALF_OPEN`` -- probing.  Closes again once the window has ``min_samples``
  attempts and the ratio is within budget; re-opens if the ratio is still over
  budget.

Time is supplied by the caller (no clock is read), so identical inputs always
produce identical outputs.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "AttemptRecord",
    "CircuitState",
    "RetryBudgetPolicy",
    "RetryBudgetTracker",
    "ServiceStatus",
    "window_retry_ratio",
]


class CircuitState(str, Enum):
    """Circuit state of one service."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _check_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float; reject bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("service must be a non-blank string")
    return value


@dataclass(frozen=True)
class AttemptRecord:
    """One request attempt made against ``service`` at ``timestamp`` seconds."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        ts = _check_number("timestamp", self.timestamp)
        if ts < 0:
            raise ValueError(f"timestamp must be >= 0, got {ts}")
        _check_bool("is_retry", self.is_retry)
        object.__setattr__(self, "timestamp", ts)


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Budget parameters shared by every service tracked by one tracker."""

    window_seconds: float
    max_retry_ratio: float
    min_samples: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        window = _check_number("window_seconds", self.window_seconds)
        if window <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window}")
        ratio = _check_number("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be in [0, 1], got {ratio}")
        _check_int("min_samples", self.min_samples, 1)
        cooldown = _check_number("cooldown_seconds", self.cooldown_seconds)
        if cooldown < 0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown}")
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class ServiceStatus:
    """Snapshot of one service at the time of the last observation."""

    service: str
    state: CircuitState
    attempts: int
    retries: int
    retry_ratio: float
    opened_at: float | None


def _sort_key(record: AttemptRecord) -> tuple[float, str, bool]:
    return (record.timestamp, record.service, record.is_retry)


def window_retry_ratio(
    attempts: Iterable[AttemptRecord],
    now: float,
    window_seconds: float,
) -> tuple[int, int, float]:
    """Return ``(attempts, retries, retry_ratio)`` for the window ending at ``now``.

    The window is the half-open interval ``(now - window_seconds, now]``.
    ``retry_ratio`` is ``0.0`` when the window holds no attempts.  Records with
    a timestamp after ``now`` are rejected.
    """
    if isinstance(attempts, (str, bytes, AttemptRecord)) or not isinstance(attempts, Iterable):
        raise TypeError("attempts must be an iterable of AttemptRecord")
    now_f = _check_number("now", now)
    window = _check_number("window_seconds", window_seconds)
    if now_f < 0:
        raise ValueError(f"now must be >= 0, got {now_f}")
    if window <= 0:
        raise ValueError(f"window_seconds must be > 0, got {window}")
    total = 0
    retries = 0
    for record in attempts:
        if not isinstance(record, AttemptRecord):
            raise TypeError("attempts must contain only AttemptRecord values")
        if record.timestamp > now_f:
            raise ValueError(
                f"attempt at {record.timestamp} is after observation time {now_f}"
            )
        if record.timestamp > now_f - window:
            total += 1
            if record.is_retry:
                retries += 1
    ratio = retries / total if total else 0.0
    return total, retries, ratio


class RetryBudgetTracker:
    """Tracks retry ratios and circuit states for many services.

    Call :meth:`observe` with non-decreasing ``now`` values.  Each call adds
    the given attempts, drops attempts that have left the window, and applies
    at most one circuit transition per service.  Results are sorted by service
    name.
    """

    def __init__(self, policy: RetryBudgetPolicy) -> None:
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policy must be a RetryBudgetPolicy")
        self._policy = policy
        self._attempts: list[AttemptRecord] = []
        self._states: dict[str, CircuitState] = {}
        self._opened_at: dict[str, float] = {}
        self._last_now: float | None = None

    @property
    def policy(self) -> RetryBudgetPolicy:
        return self._policy

    def observe(
        self,
        now: float,
        attempts: Iterable[AttemptRecord] = (),
    ) -> tuple[ServiceStatus, ...]:
        """Ingest ``attempts`` observed up to ``now`` and return every service's status."""
        if isinstance(attempts, (str, bytes, AttemptRecord)) or not isinstance(attempts, Iterable):
            raise TypeError("attempts must be an iterable of AttemptRecord")
        now_f = _check_number("now", now)
        if now_f < 0:
            raise ValueError(f"now must be >= 0, got {now_f}")
        if self._last_now is not None and now_f < self._last_now:
            raise ValueError(
                f"now must not decrease: {now_f} < {self._last_now}"
            )
        new_records = list(attempts)
        for record in new_records:
            if not isinstance(record, AttemptRecord):
                raise TypeError("attempts must contain only AttemptRecord values")
            if record.timestamp > now_f:
                raise ValueError(
                    f"attempt at {record.timestamp} is after observation time {now_f}"
                )
        self._last_now = now_f
        self._attempts.extend(new_records)
        for record in new_records:
            self._states.setdefault(record.service, CircuitState.CLOSED)
        cutoff = now_f - self._policy.window_seconds
        self._attempts = sorted(
            (r for r in self._attempts if r.timestamp > cutoff),
            key=_sort_key,
        )

        statuses = []
        for service in sorted(self._states):
            statuses.append(self._advance(service, now_f))
        return tuple(statuses)

    def _advance(self, service: str, now: float) -> ServiceStatus:
        policy = self._policy
        in_service = [r for r in self._attempts if r.service == service]
        total, retries, ratio = window_retry_ratio(
            in_service, now, policy.window_seconds
        )
        over_budget = total >= policy.min_samples and ratio > policy.max_retry_ratio
        within_budget = total >= policy.min_samples and ratio <= policy.max_retry_ratio
        state = self._states[service]

        if state is CircuitState.CLOSED:
            if over_budget:
                state = CircuitState.OPEN
                self._opened_at[service] = now
        elif state is CircuitState.OPEN:
            opened = self._opened_at[service]
            if now - opened >= policy.cooldown_seconds:
                state = CircuitState.HALF_OPEN
        elif state is CircuitState.HALF_OPEN:
            if over_budget:
                state = CircuitState.OPEN
                self._opened_at[service] = now
            elif within_budget:
                state = CircuitState.CLOSED
                self._opened_at.pop(service, None)

        self._states[service] = state
        return ServiceStatus(
            service=service,
            state=state,
            attempts=total,
            retries=retries,
            retry_ratio=ratio,
            opened_at=self._opened_at.get(service),
        )
