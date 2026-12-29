"""Sliding-window retry budget tracking with deterministic circuit transitions.

Variant d29a-037.

Each attempt against a service is described by an :class:`AttemptRecord`
(timestamp, whether it was a retry, whether it failed).  Over a sliding window
of ``window_ms`` ending at ``now_ms`` the module computes:

* ``retry_ratio``  = retries / attempts
* ``error_ratio``  = errors / attempts

A window *breaches* the budget when it holds at least ``min_attempts``
attempts and either ratio exceeds its limit from :class:`RetryBudgetConfig`
(``max_retry_ratio`` or ``error_budget_ratio``).

Circuit transitions (see :func:`evaluate_circuit`) are a pure function of the
records, the clock and the previous decision::

    CLOSED    --breach-->                     OPEN (opened_at = now)
    OPEN      --cooldown not elapsed-->       OPEN (opened_at unchanged)
    OPEN      --now - opened_at >= open_duration_ms-->  HALF_OPEN
    HALF_OPEN --breach-->                     OPEN (opened_at = now)
    HALF_OPEN --healthy-->                    CLOSED

Records are ordered deterministically by ``(timestamp_ms, input position)``.
Invalid input raises :class:`TypeError` for wrong types and :class:`ValueError`
for wrong values.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

__all__ = [
    "AttemptRecord",
    "CircuitDecision",
    "CircuitState",
    "RetryBudgetConfig",
    "WindowStats",
    "evaluate_circuit",
    "order_records",
    "window_stats",
]


class CircuitState(str, Enum):
    """Circuit breaker state for one service."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _check_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_ratio(name: str, value: object) -> object:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and value != value:  # NaN
        raise ValueError(f"{name} must be finite")
    # Comparisons with ints never convert to float, so huge ints are safe.
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be within [0, 1], got {value}")
    return value


@dataclass(frozen=True)
class AttemptRecord:
    """One attempt against a service.

    ``timestamp_ms`` is a non-negative integer millisecond clock value.
    ``is_retry`` marks the attempt as a retry of an earlier one and
    ``is_error`` marks it as failed.
    """

    timestamp_ms: int
    is_retry: bool
    is_error: bool

    def __post_init__(self) -> None:
        _check_int("timestamp_ms", self.timestamp_ms, 0)
        if type(self.is_retry) is not bool:
            raise TypeError("is_retry must be a bool")
        if type(self.is_error) is not bool:
            raise TypeError("is_error must be a bool")


@dataclass(frozen=True)
class RetryBudgetConfig:
    """Budget limits for one service.

    ``max_retry_ratio`` and ``error_budget_ratio`` are fractions in ``[0, 1]``.
    ``min_attempts`` is the minimum window population before a breach can be
    declared.  ``open_duration_ms`` is how long a circuit stays open before it
    may probe again.
    """

    window_ms: int
    max_retry_ratio: float
    error_budget_ratio: float
    min_attempts: int = 1
    open_duration_ms: int = 0

    def __post_init__(self) -> None:
        _check_int("window_ms", self.window_ms, 1)
        _check_ratio("max_retry_ratio", self.max_retry_ratio)
        _check_ratio("error_budget_ratio", self.error_budget_ratio)
        _check_int("min_attempts", self.min_attempts, 1)
        _check_int("open_duration_ms", self.open_duration_ms, 0)


@dataclass(frozen=True)
class WindowStats:
    """Aggregates over the sliding window ``(window_start_ms, window_end_ms]``.

    Ratios are ``None`` when the window holds no attempts.
    """

    window_start_ms: int
    window_end_ms: int
    attempts: int
    retries: int
    errors: int
    retry_ratio: Optional[float]
    error_ratio: Optional[float]
    breached: bool


@dataclass(frozen=True)
class CircuitDecision:
    """Outcome of one :func:`evaluate_circuit` call."""

    state: CircuitState
    now_ms: int
    opened_at_ms: Optional[int]
    stats: WindowStats
    reason: str


def order_records(records: Sequence[AttemptRecord]) -> Tuple[AttemptRecord, ...]:
    """Return records sorted by ``(timestamp_ms, input position)``.

    Ties keep their input order, so the result is deterministic.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError(
            f"records must be a list or tuple, got {type(records).__name__}"
        )
    for index, record in enumerate(records):
        if not isinstance(record, AttemptRecord):
            raise TypeError(
                f"records[{index}] must be an AttemptRecord, "
                f"got {type(record).__name__}"
            )
    indexed = sorted(
        enumerate(records), key=lambda pair: (pair[1].timestamp_ms, pair[0])
    )
    return tuple(record for _, record in indexed)


def _check_config(config: object) -> RetryBudgetConfig:
    if not isinstance(config, RetryBudgetConfig):
        raise TypeError(
            f"config must be a RetryBudgetConfig, got {type(config).__name__}"
        )
    return config


def window_stats(
    records: Sequence[AttemptRecord],
    now_ms: int,
    config: RetryBudgetConfig,
) -> WindowStats:
    """Aggregate the records inside the window ending at ``now_ms``.

    Records with ``timestamp_ms`` in ``(now_ms - window_ms, now_ms]`` count.
    Older records are ignored.  Records after ``now_ms`` are rejected, since
    they cannot be placed in a window that has not happened yet.
    """
    ordered = order_records(records)
    _check_int("now_ms", now_ms, 0)
    cfg = _check_config(config)

    start = now_ms - cfg.window_ms
    attempts = retries = errors = 0
    for record in ordered:
        if record.timestamp_ms > now_ms:
            raise ValueError(
                f"record timestamp {record.timestamp_ms} is after now_ms {now_ms}"
            )
        if record.timestamp_ms <= start:
            continue
        attempts += 1
        if record.is_retry:
            retries += 1
        if record.is_error:
            errors += 1

    retry_ratio = retries / attempts if attempts else None
    error_ratio = errors / attempts if attempts else None
    breached = attempts >= cfg.min_attempts and (
        (retry_ratio is not None and retry_ratio > cfg.max_retry_ratio)
        or (error_ratio is not None and error_ratio > cfg.error_budget_ratio)
    )
    return WindowStats(
        window_start_ms=start,
        window_end_ms=now_ms,
        attempts=attempts,
        retries=retries,
        errors=errors,
        retry_ratio=retry_ratio,
        error_ratio=error_ratio,
        breached=breached,
    )


def evaluate_circuit(
    records: Sequence[AttemptRecord],
    now_ms: int,
    config: RetryBudgetConfig,
    previous: Optional[CircuitDecision] = None,
) -> CircuitDecision:
    """Compute the circuit state at ``now_ms`` from the window and prior state.

    ``previous`` is ``None`` only for the first evaluation of a service, which
    starts as closed.  See the module docstring for the transition table.
    """
    stats = window_stats(records, now_ms, config)
    if previous is None:
        prev_state = CircuitState.CLOSED
        prev_opened = None
    else:
        if not isinstance(previous, CircuitDecision):
            raise TypeError(
                "previous must be a CircuitDecision or None, "
                f"got {type(previous).__name__}"
            )
        if previous.now_ms > now_ms:
            raise ValueError(
                f"previous decision at {previous.now_ms} is after now_ms {now_ms}"
            )
        prev_state = previous.state
        prev_opened = previous.opened_at_ms

    if prev_state is CircuitState.CLOSED:
        if stats.breached:
            return CircuitDecision(
                CircuitState.OPEN, now_ms, now_ms, stats, "budget breached"
            )
        return CircuitDecision(CircuitState.CLOSED, now_ms, None, stats, "healthy")

    if prev_state is CircuitState.OPEN:
        if prev_opened is None:
            raise ValueError("open circuit requires opened_at_ms")
        if now_ms - prev_opened >= config.open_duration_ms:
            return CircuitDecision(
                CircuitState.HALF_OPEN,
                now_ms,
                prev_opened,
                stats,
                "cooldown elapsed",
            )
        return CircuitDecision(
            CircuitState.OPEN, now_ms, prev_opened, stats, "cooling down"
        )

    # HALF_OPEN: the probe decides between re-opening and closing.
    if stats.breached:
        return CircuitDecision(
            CircuitState.OPEN, now_ms, now_ms, stats, "probe breached budget"
        )
    return CircuitDecision(CircuitState.CLOSED, now_ms, None, stats, "probe healthy")
