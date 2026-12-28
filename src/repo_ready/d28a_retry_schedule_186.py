"""Deterministic capped exponential backoff schedules (variant d28a-186).

A schedule is derived purely from a :class:`RetryPolicy`::

    delay(n) = min(max_delay_s, base_delay_s * multiplier ** (n - 1))

for attempts ``n = 1 .. max_attempts - 1`` (the delay before retry ``n + 1``).
Jitter is expressed as a symmetric ratio ``j`` in ``[0, 1]``: the realised delay
for a given unit fraction ``u`` in ``[0, 1]`` lies in
``[delay * (1 - j), delay * (1 + j)]`` and is capped at ``max_delay_s`` again.
Callers supply ``u`` explicitly, so no randomness, clock or I/O is involved.

``check_budget`` reports whether the worst-case (maximum jittered) total of a
schedule fits within a wall-clock budget.

All public functions validate their inputs and raise :class:`RetryScheduleError`
(a ``ValueError``) with a descriptive message.  Output ordering is by attempt
number ascending.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MAX_ATTEMPTS_LIMIT = 10_000
_POLICY_KEYS = frozenset(
    {
        "base_delay_s",
        "max_delay_s",
        "multiplier",
        "max_attempts",
        "jitter_ratio",
        "total_budget_s",
    }
)


class RetryScheduleError(ValueError):
    """Raised when a retry policy or schedule input is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Immutable description of a capped exponential backoff policy.

    ``max_attempts`` is the total number of attempts including the first one,
    so a schedule holds ``max_attempts - 1`` delays.  ``total_budget_s`` is an
    optional wall-clock budget for the sum of all delays (``None`` = unbounded).
    """

    base_delay_s: float
    max_delay_s: float
    multiplier: float
    max_attempts: int
    jitter_ratio: float = 0.0
    total_budget_s: float | None = None

    def __post_init__(self) -> None:
        _require_non_negative_finite("base_delay_s", self.base_delay_s)
        _require_non_negative_finite("max_delay_s", self.max_delay_s)
        if self.base_delay_s > self.max_delay_s:
            raise RetryScheduleError("base_delay_s must not exceed max_delay_s")
        _require_finite("multiplier", self.multiplier)
        if self.multiplier < 1.0:
            raise RetryScheduleError("multiplier must be >= 1.0")
        _require_int("max_attempts", self.max_attempts)
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS_LIMIT:
            raise RetryScheduleError(
                f"max_attempts must be between 1 and {MAX_ATTEMPTS_LIMIT}"
            )
        _require_finite("jitter_ratio", self.jitter_ratio)
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise RetryScheduleError("jitter_ratio must be within [0, 1]")
        if self.total_budget_s is not None:
            _require_non_negative_finite("total_budget_s", self.total_budget_s)


@dataclass(frozen=True)
class RetryDelay:
    """One scheduled delay: nominal value and its jitter bounds, in seconds."""

    attempt: int
    nominal_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """Ordered delays for a policy plus their aggregate totals."""

    delays: tuple[RetryDelay, ...]
    total_nominal_s: float
    total_min_s: float
    total_max_s: float


@dataclass(frozen=True)
class BudgetCheck:
    """Result of comparing a schedule's worst case against a budget."""

    budget_s: float | None
    worst_case_s: float
    within_budget: bool


def _require_finite(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise RetryScheduleError(f"{name} must be finite")


def _require_non_negative_finite(name: str, value: Any) -> None:
    _require_finite(name, value)
    if value < 0:
        raise RetryScheduleError(f"{name} must be non-negative")


def _require_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an integer")


def policy_from_mapping(record: Mapping[str, Any]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a plain mapping, rejecting malformed records."""
    if not isinstance(record, Mapping):
        raise RetryScheduleError("policy record must be a mapping")
    unknown = sorted(str(k) for k in record if k not in _POLICY_KEYS)
    if unknown:
        raise RetryScheduleError(f"unknown policy keys: {', '.join(unknown)}")
    required = ("base_delay_s", "max_delay_s", "multiplier", "max_attempts")
    missing = [k for k in required if k not in record]
    if missing:
        raise RetryScheduleError(f"missing policy keys: {', '.join(missing)}")
    return RetryPolicy(
        base_delay_s=record["base_delay_s"],
        max_delay_s=record["max_delay_s"],
        multiplier=record["multiplier"],
        max_attempts=record["max_attempts"],
        jitter_ratio=record.get("jitter_ratio", 0.0),
        total_budget_s=record.get("total_budget_s"),
    )


def capped_delay(policy: RetryPolicy, attempt: int) -> float:
    """Nominal (un-jittered) delay before retry ``attempt + 1``; ``attempt`` is 1-based."""
    _require_int("attempt", attempt)
    if not 1 <= attempt < policy.max_attempts:
        raise RetryScheduleError(
            f"attempt must be between 1 and {policy.max_attempts - 1}"
        )
    if policy.base_delay_s == 0.0:
        return 0.0
    try:
        raw = policy.base_delay_s * (policy.multiplier ** (attempt - 1))
    except OverflowError:
        return policy.max_delay_s
    return min(policy.max_delay_s, raw)


def jitter_bounds(policy: RetryPolicy, nominal_s: float) -> tuple[float, float]:
    """Return ``(min, max)`` realised delay for a nominal delay, capped at ``max_delay_s``."""
    _require_non_negative_finite("nominal_s", nominal_s)
    low = nominal_s * (1.0 - policy.jitter_ratio)
    high = min(policy.max_delay_s, nominal_s * (1.0 + policy.jitter_ratio))
    return low, high


def apply_jitter(policy: RetryPolicy, nominal_s: float, unit: float) -> float:
    """Deterministically map ``unit`` in ``[0, 1]`` onto the jitter band of ``nominal_s``."""
    _require_non_negative_finite("nominal_s", nominal_s)
    _require_finite("unit", unit)
    if not 0.0 <= unit <= 1.0:
        raise RetryScheduleError("unit must be within [0, 1]")
    low, high = jitter_bounds(policy, nominal_s)
    return low + (high - low) * unit


def build_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Compute every delay of ``policy`` in attempt order with jitter bounds and totals."""
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError("policy must be a RetryPolicy")
    delays: list[RetryDelay] = []
    for attempt in range(1, policy.max_attempts):
        nominal = capped_delay(policy, attempt)
        low, high = jitter_bounds(policy, nominal)
        delays.append(RetryDelay(attempt, nominal, low, high))
    return RetrySchedule(
        delays=tuple(delays),
        total_nominal_s=math.fsum(d.nominal_s for d in delays),
        total_min_s=math.fsum(d.min_s for d in delays),
        total_max_s=math.fsum(d.max_s for d in delays),
    )


def check_budget(schedule: RetrySchedule, budget_s: float | None) -> BudgetCheck:
    """Check whether the worst-case total of ``schedule`` fits within ``budget_s``.

    ``None`` means no budget: the result is always within budget.
    """
    if not isinstance(schedule, RetrySchedule):
        raise RetryScheduleError("schedule must be a RetrySchedule")
    if budget_s is not None:
        _require_non_negative_finite("budget_s", budget_s)
    worst = schedule.total_max_s
    ok = budget_s is None or worst <= budget_s
    return BudgetCheck(budget_s=budget_s, worst_case_s=worst, within_budget=ok)
