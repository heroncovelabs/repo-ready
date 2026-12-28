"""Deterministic capped exponential backoff schedules with jitter bounds.

Variant d28a-096.  Everything here is pure standard-library computation: no
randomness, no clocks, no I/O.  Jitter is expressed as *bounds*; callers that
want a concrete delay pick a fraction in ``[0, 1]`` and ``resolve_delay``
maps it deterministically into the bounds.

Model
-----
For retry ``n`` (1-based, ``n`` in ``1 .. max_attempts - 1``)::

    nominal(n) = min(base_delay_s * multiplier ** (n - 1), max_delay_s)
    min(n)     = nominal(n) * (1 - jitter_ratio)
    max(n)     = min(nominal(n) * (1 + jitter_ratio), max_delay_s)

``max(n)`` is clipped at the cap so no retry ever exceeds ``max_delay_s``.

The optional wall-clock budget is checked against the sum of the schedule:
``total_min_s`` and ``total_max_s`` are the sums of the per-retry bounds, and a
schedule is within budget only when even the worst case fits
(``total_max_s <= total_budget_s``).

Validation
----------
Every public entry point raises :class:`RetryScheduleError` (a
``ValueError``) with a message naming the offending field.  Booleans are
rejected where numbers are expected, non-finite floats are rejected, and
mappings with missing or unknown keys are rejected by
:func:`policy_from_mapping`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "RetryScheduleError",
    "RetryPolicy",
    "RetryAttempt",
    "BudgetCheck",
    "policy_from_mapping",
    "compute_schedule",
    "resolve_delay",
    "check_budget",
    "max_retries_within_budget",
]

_POLICY_FIELDS = (
    "max_attempts",
    "base_delay_s",
    "multiplier",
    "max_delay_s",
    "jitter_ratio",
    "total_budget_s",
)
_REQUIRED_POLICY_FIELDS = ("max_attempts", "base_delay_s", "max_delay_s")


class RetryScheduleError(ValueError):
    """Raised for any invalid input to the retry-schedule utilities."""


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RetryScheduleError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_float(name: str, value: Any, minimum: float, *, inclusive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    if inclusive and number < minimum:
        raise RetryScheduleError(f"{name} must be >= {minimum}, got {value!r}")
    if not inclusive and number <= minimum:
        raise RetryScheduleError(f"{name} must be > {minimum}, got {value!r}")
    return number


@dataclass(frozen=True)
class RetryPolicy:
    """Validated parameters for a capped exponential backoff.

    ``max_attempts`` counts the first try, so the schedule has
    ``max_attempts - 1`` retries.  ``total_budget_s`` is optional; ``None``
    means no wall-clock budget.
    """

    max_attempts: int
    base_delay_s: float
    max_delay_s: float
    multiplier: float = 2.0
    jitter_ratio: float = 0.0
    total_budget_s: float | None = None

    def __post_init__(self) -> None:
        _check_int("max_attempts", self.max_attempts, 1)
        base = _check_float("base_delay_s", self.base_delay_s, 0.0, inclusive=False)
        cap = _check_float("max_delay_s", self.max_delay_s, 0.0, inclusive=False)
        mult = _check_float("multiplier", self.multiplier, 1.0)
        jitter = _check_float("jitter_ratio", self.jitter_ratio, 0.0)
        if jitter > 1.0:
            raise RetryScheduleError(f"jitter_ratio must be <= 1.0, got {self.jitter_ratio!r}")
        if base > cap:
            raise RetryScheduleError(
                f"base_delay_s ({self.base_delay_s!r}) must not exceed max_delay_s ({self.max_delay_s!r})"
            )
        if self.total_budget_s is not None:
            _check_float("total_budget_s", self.total_budget_s, 0.0)
        # Normalise numeric fields to float so equality and repr are stable.
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "max_delay_s", cap)
        object.__setattr__(self, "multiplier", mult)
        object.__setattr__(self, "jitter_ratio", jitter)
        if self.total_budget_s is not None:
            object.__setattr__(self, "total_budget_s", float(self.total_budget_s))


@dataclass(frozen=True)
class RetryAttempt:
    """One retry in a schedule, with its deterministic jitter bounds."""

    attempt: int
    nominal_delay_s: float
    min_delay_s: float
    max_delay_s: float

    def __post_init__(self) -> None:
        _check_int("attempt", self.attempt, 1)
        nominal = _check_float("nominal_delay_s", self.nominal_delay_s, 0.0)
        low = _check_float("min_delay_s", self.min_delay_s, 0.0)
        high = _check_float("max_delay_s", self.max_delay_s, 0.0)
        if not low <= nominal <= high:
            raise RetryScheduleError(
                f"attempt {self.attempt}: expected min_delay_s <= nominal_delay_s <= max_delay_s, "
                f"got {low!r}, {nominal!r}, {high!r}"
            )
        object.__setattr__(self, "nominal_delay_s", nominal)
        object.__setattr__(self, "min_delay_s", low)
        object.__setattr__(self, "max_delay_s", high)


@dataclass(frozen=True)
class BudgetCheck:
    """Outcome of comparing a schedule's total delay against a budget."""

    total_min_s: float
    total_max_s: float
    total_budget_s: float | None
    within_budget: bool
    retries: int = field(default=0)


def policy_from_mapping(record: Any) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a plain mapping.

    Required keys: ``max_attempts``, ``base_delay_s``, ``max_delay_s``.
    Optional keys: ``multiplier`` (default 2.0), ``jitter_ratio`` (default 0.0),
    ``total_budget_s`` (default ``None``).  Missing required keys, unknown
    keys and non-mapping records raise :class:`RetryScheduleError`.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"policy record must be a mapping, got {type(record).__name__}")
    keys = set(record.keys())
    unknown = sorted(str(k) for k in keys - set(_POLICY_FIELDS))
    if unknown:
        raise RetryScheduleError(f"unknown policy field(s): {', '.join(unknown)}")
    missing = [name for name in _REQUIRED_POLICY_FIELDS if name not in record]
    if missing:
        raise RetryScheduleError(f"missing policy field(s): {', '.join(missing)}")
    return RetryPolicy(**{k: record[k] for k in record})


def compute_schedule(policy: RetryPolicy) -> tuple[RetryAttempt, ...]:
    """Return the retries of ``policy`` in ascending attempt order.

    An empty tuple is returned when ``max_attempts == 1`` (no retries).
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    retries: list[RetryAttempt] = []
    raw = policy.base_delay_s
    for n in range(1, policy.max_attempts):
        # Iterative multiplication saturates to inf instead of raising
        # OverflowError the way ``**`` does; the cap then clips it.
        nominal = min(raw, policy.max_delay_s)
        raw *= policy.multiplier
        low = nominal * (1.0 - policy.jitter_ratio)
        high = min(nominal * (1.0 + policy.jitter_ratio), policy.max_delay_s)
        retries.append(RetryAttempt(n, nominal, low, high))
    return tuple(retries)


def resolve_delay(attempt: RetryAttempt, fraction: float) -> float:
    """Map ``fraction`` in ``[0, 1]`` into the attempt's jitter bounds.

    ``0`` yields ``min_delay_s`` and ``1`` yields ``max_delay_s``.  The result
    is deterministic for a given fraction.
    """
    if not isinstance(attempt, RetryAttempt):
        raise RetryScheduleError(f"attempt must be a RetryAttempt, got {type(attempt).__name__}")
    frac = _check_float("fraction", fraction, 0.0)
    if frac > 1.0:
        raise RetryScheduleError(f"fraction must be <= 1.0, got {fraction!r}")
    return attempt.min_delay_s + frac * (attempt.max_delay_s - attempt.min_delay_s)


def _validate_schedule(schedule: Sequence[RetryAttempt]) -> tuple[RetryAttempt, ...]:
    if isinstance(schedule, (str, bytes)) or not isinstance(schedule, Sequence):
        raise RetryScheduleError("schedule must be a sequence of RetryAttempt records")
    items = tuple(schedule)
    for index, item in enumerate(items, start=1):
        if not isinstance(item, RetryAttempt):
            raise RetryScheduleError(
                f"schedule[{index - 1}] must be a RetryAttempt, got {type(item).__name__}"
            )
        if item.attempt != index:
            raise RetryScheduleError(
                f"schedule[{index - 1}] has attempt {item.attempt}, expected {index}"
            )
    return items


def check_budget(schedule: Sequence[RetryAttempt], total_budget_s: float | None) -> BudgetCheck:
    """Compare the schedule's total delay with a wall-clock budget.

    The schedule must be contiguous and ascending (attempts ``1..n``).  The
    schedule is ``within_budget`` only if the worst-case total fits.  With
    ``total_budget_s=None`` the check reports totals and is trivially within
    budget.
    """
    items = _validate_schedule(schedule)
    budget: float | None
    if total_budget_s is None:
        budget = None
    else:
        budget = _check_float("total_budget_s", total_budget_s, 0.0)
    total_min = math.fsum(item.min_delay_s for item in items)
    total_max = math.fsum(item.max_delay_s for item in items)
    within = True if budget is None else total_max <= budget
    return BudgetCheck(
        total_min_s=total_min,
        total_max_s=total_max,
        total_budget_s=budget,
        within_budget=within,
        retries=len(items),
    )


def max_retries_within_budget(policy: RetryPolicy, total_budget_s: float) -> int:
    """Largest number of retries whose worst-case total fits ``total_budget_s``.

    Returns a value in ``0 .. policy.max_attempts - 1``.  The policy's own
    ``max_attempts`` caps the result.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    budget = _check_float("total_budget_s", total_budget_s, 0.0)
    schedule = compute_schedule(policy)
    count = 0
    for k in range(1, len(schedule) + 1):
        if not check_budget(schedule[:k], budget).within_budget:
            break
        count = k
    return count
