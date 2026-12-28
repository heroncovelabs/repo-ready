"""Deterministic capped exponential backoff schedules (variant d28a-086).

The schedule for retry ``n`` (1-based) has a nominal delay of
``min(base_delay * multiplier ** (n - 1), max_delay)``.  Jitter is expressed as
a bounded fraction: each nominal delay ``d`` may vary within
``[d * (1 - jitter), min(d * (1 + jitter), max_delay)]``.  No randomness is
used; callers that want a concrete jittered value pass an explicit ``position``
in ``[0, 1]`` to :func:`jittered_delay`.

:func:`check_budget` compares the total of the schedule's delay bounds against a
wall-clock budget in seconds.

The module is pure: it performs no I/O, reads no environment, and depends only
on the standard library.  Invalid input raises :class:`RetrySpecError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RetrySpecError",
    "RetryPolicy",
    "RetryAttempt",
    "BudgetCheck",
    "policy_from_mapping",
    "raw_delay",
    "jitter_bounds",
    "jittered_delay",
    "build_schedule",
    "check_budget",
]

_POLICY_KEYS = (
    "base_delay",
    "multiplier",
    "max_delay",
    "max_attempts",
    "jitter",
    "total_budget",
)
_REQUIRED_KEYS = ("base_delay", "max_delay", "max_attempts")


class RetrySpecError(ValueError):
    """Raised when a retry policy, record, or budget is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Validated backoff parameters.

    ``base_delay`` and ``max_delay`` are seconds (``0 <= base_delay <= max_delay``).
    ``multiplier`` is at least 1.  ``jitter`` is a fraction in ``[0, 1]``.
    ``max_attempts`` is the number of retries (0 means no retries).
    ``total_budget`` is an optional wall-clock budget in seconds (``>= 0``).
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 2.0
    jitter: float = 0.0
    total_budget: float | None = None

    def __post_init__(self) -> None:
        _check_seconds("base_delay", self.base_delay)
        _check_seconds("max_delay", self.max_delay)
        if self.base_delay > self.max_delay:
            raise RetrySpecError(
                f"base_delay ({self.base_delay!r}) must not exceed max_delay ({self.max_delay!r})"
            )
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise RetrySpecError(
                f"max_attempts must be an int, got {type(self.max_attempts).__name__}"
            )
        if self.max_attempts < 0:
            raise RetrySpecError(f"max_attempts must be >= 0, got {self.max_attempts!r}")
        _check_number("multiplier", self.multiplier)
        if self.multiplier < 1.0:
            raise RetrySpecError(f"multiplier must be >= 1, got {self.multiplier!r}")
        _check_number("jitter", self.jitter)
        if not 0.0 <= self.jitter <= 1.0:
            raise RetrySpecError(f"jitter must be within [0, 1], got {self.jitter!r}")
        if self.total_budget is not None:
            _check_seconds("total_budget", self.total_budget)


@dataclass(frozen=True)
class RetryAttempt:
    """One scheduled retry: 1-based ``index`` and its delay bounds in seconds.

    ``nominal`` is the capped exponential delay; ``low`` and ``high`` are the
    jitter bounds around it.  ``start`` is the cumulative nominal time before
    this retry begins (sum of earlier nominal delays).
    """

    index: int
    nominal: float
    low: float
    high: float
    start: float


@dataclass(frozen=True)
class BudgetCheck:
    """Result of comparing a schedule's total delay against a budget.

    ``total_low`` and ``total_high`` are the summed jitter bounds of all
    scheduled retries.  ``within_budget`` is ``True`` only when even the
    worst-case total (``total_high``) fits in ``budget``.
    """

    budget: float
    total_low: float
    total_high: float
    within_budget: bool


def _check_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetrySpecError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise RetrySpecError(f"{name} must be finite, got {value!r}")


def _check_seconds(name: str, value: Any) -> None:
    _check_number(name, value)
    if value < 0:
        raise RetrySpecError(f"{name} must be >= 0, got {value!r}")


def policy_from_mapping(record: Mapping[str, Any]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a plain mapping record.

    Required keys: ``base_delay``, ``max_delay``, ``max_attempts``.  Optional
    keys: ``multiplier``, ``jitter``, ``total_budget``.  Missing required keys
    and unknown keys are rejected, so typos never silently fall back to
    defaults.
    """
    if not isinstance(record, Mapping):
        raise RetrySpecError(f"record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(k) for k in record if k not in _POLICY_KEYS)
    if unknown:
        raise RetrySpecError(f"unknown record keys: {', '.join(unknown)}")
    missing = [k for k in _REQUIRED_KEYS if k not in record]
    if missing:
        raise RetrySpecError(f"missing record keys: {', '.join(missing)}")
    kwargs = {k: record[k] for k in _POLICY_KEYS if k in record}
    return RetryPolicy(**kwargs)


def raw_delay(policy: RetryPolicy, index: int) -> float:
    """Return the nominal capped delay in seconds for 1-based retry ``index``."""
    if isinstance(index, bool) or not isinstance(index, int):
        raise RetrySpecError(f"index must be an int, got {type(index).__name__}")
    if index < 1:
        raise RetrySpecError(f"index must be >= 1, got {index!r}")
    if policy.base_delay == 0:
        return 0.0
    # Compute in floating point but guard against overflow for large indices.
    try:
        grown = policy.base_delay * policy.multiplier ** (index - 1)
    except OverflowError:
        return policy.max_delay
    return min(grown, policy.max_delay)


def jitter_bounds(policy: RetryPolicy, nominal: float) -> tuple[float, float]:
    """Return ``(low, high)`` jitter bounds for a nominal delay, capped at ``max_delay``."""
    _check_seconds("nominal", nominal)
    low = min(nominal * (1.0 - policy.jitter), policy.max_delay)
    high = min(nominal * (1.0 + policy.jitter), policy.max_delay)
    return low, high


def jittered_delay(policy: RetryPolicy, nominal: float, position: float) -> float:
    """Pick a concrete delay inside the jitter bounds.

    ``position`` in ``[0, 1]`` selects the point: 0 gives the low bound, 1 the
    high bound.  The result is deterministic for a given ``position``.
    """
    _check_number("position", position)
    if not 0.0 <= position <= 1.0:
        raise RetrySpecError(f"position must be within [0, 1], got {position!r}")
    low, high = jitter_bounds(policy, nominal)
    return low + (high - low) * position


def build_schedule(policy: RetryPolicy) -> tuple[RetryAttempt, ...]:
    """Return the ordered retry schedule for ``policy``.

    An empty tuple is returned when ``max_attempts`` is 0.
    """
    attempts: list[RetryAttempt] = []
    start = 0.0
    for index in range(1, policy.max_attempts + 1):
        nominal = raw_delay(policy, index)
        low, high = jitter_bounds(policy, nominal)
        attempts.append(RetryAttempt(index=index, nominal=nominal, low=low, high=high, start=start))
        start += nominal
    return tuple(attempts)


def check_budget(policy: RetryPolicy, budget: float | None = None) -> BudgetCheck:
    """Check whether the whole retry schedule fits in a wall-clock budget.

    ``budget`` defaults to ``policy.total_budget``; if neither is set a
    :class:`RetrySpecError` is raised.  The check uses worst-case (``high``)
    jitter bounds, so ``within_budget`` is a guarantee rather than an estimate.
    """
    if budget is None:
        budget = policy.total_budget
        if budget is None:
            raise RetrySpecError("no budget given and policy.total_budget is not set")
    _check_seconds("budget", budget)
    schedule = build_schedule(policy)
    total_low = math.fsum(a.low for a in schedule)
    total_high = math.fsum(a.high for a in schedule)
    return BudgetCheck(
        budget=float(budget),
        total_low=total_low,
        total_high=total_high,
        within_budget=total_high <= budget,
    )
