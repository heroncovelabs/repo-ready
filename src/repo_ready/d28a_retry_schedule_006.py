"""Deterministic capped exponential backoff schedules (variant d28a-006).

The module is pure: it performs no I/O, reads no clock, draws no random
numbers and depends only on the standard library. Jitter is expressed as
explicit bounds around each nominal delay; the actual delay within those
bounds is chosen by a caller-supplied fraction in ``[0, 1]`` (``0.5`` means
the nominal delay), so the same inputs always produce the same schedule.

Nominal delay for retry ``n`` (1-based) is::

    min(base_delay * multiplier ** (n - 1), max_delay)

Jitter ``j`` in ``[0, 1]`` widens each nominal delay into the interval
``[nominal * (1 - j), nominal * (1 + j)]`` capped at ``max_delay``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

__all__ = [
    "BudgetCheck",
    "RetryPolicy",
    "RetryScheduleError",
    "ScheduledRetry",
    "check_budget",
    "compute_schedule",
    "total_delay",
]

_DEFAULT_FRACTION = 0.5


class RetryScheduleError(ValueError):
    """Raised when a policy, fraction or schedule value is invalid."""


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise RetryScheduleError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite, got {number!r}")
    return number


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _require_fraction(name: str, value: object) -> float:
    number = _require_real(name, value)
    if not 0.0 <= number <= 1.0:
        raise RetryScheduleError(f"{name} must be within [0, 1], got {number!r}")
    return number


@dataclass(frozen=True)
class RetryPolicy:
    """Immutable description of a capped exponential backoff.

    Attributes:
        max_retries: Number of retry delays to produce (``0`` means none).
        base_delay: Nominal delay in seconds before the first retry (``>= 0``).
        multiplier: Growth factor applied per retry (``>= 1``).
        max_delay: Upper cap on any single nominal delay in seconds (``>= base_delay``).
        jitter_ratio: Relative jitter half-width in ``[0, 1]``.
        total_budget: Optional wall-clock budget in seconds (``>= 0``) for the sum
            of all scheduled delays; ``None`` means unbounded.
    """

    max_retries: int
    base_delay: float
    multiplier: float = 2.0
    max_delay: float = math.inf
    jitter_ratio: float = 0.0
    total_budget: float | None = None

    def __post_init__(self) -> None:
        max_retries = _require_int("max_retries", self.max_retries)
        if max_retries < 0:
            raise RetryScheduleError(f"max_retries must be >= 0, got {max_retries}")
        base_delay = _require_real("base_delay", self.base_delay)
        if base_delay < 0:
            raise RetryScheduleError(f"base_delay must be >= 0, got {base_delay!r}")
        multiplier = _require_real("multiplier", self.multiplier)
        if multiplier < 1.0:
            raise RetryScheduleError(f"multiplier must be >= 1, got {multiplier!r}")
        if isinstance(self.max_delay, bool) or not isinstance(self.max_delay, Real):
            raise RetryScheduleError(
                f"max_delay must be a real number, got {type(self.max_delay).__name__}"
            )
        max_delay = float(self.max_delay)
        if math.isnan(max_delay) or max_delay == -math.inf:
            raise RetryScheduleError(f"max_delay must not be NaN or -inf, got {max_delay!r}")
        if max_delay < base_delay:
            raise RetryScheduleError(
                f"max_delay ({max_delay!r}) must be >= base_delay ({base_delay!r})"
            )
        jitter_ratio = _require_fraction("jitter_ratio", self.jitter_ratio)
        total_budget: float | None = None
        if self.total_budget is not None:
            total_budget = _require_real("total_budget", self.total_budget)
            if total_budget < 0:
                raise RetryScheduleError(f"total_budget must be >= 0, got {total_budget!r}")
        # Normalise to plain floats/ints so equality and hashing are predictable.
        object.__setattr__(self, "max_retries", max_retries)
        object.__setattr__(self, "base_delay", base_delay)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "jitter_ratio", jitter_ratio)
        object.__setattr__(self, "total_budget", total_budget)


@dataclass(frozen=True)
class ScheduledRetry:
    """One scheduled retry.

    Attributes:
        index: 1-based retry number; schedules are ordered by this value.
        nominal: Capped exponential delay before jitter, in seconds.
        lower: Smallest permitted delay after jitter, in seconds.
        upper: Largest permitted delay after jitter, in seconds.
        delay: Chosen delay, ``lower <= delay <= upper``, in seconds.
    """

    index: int
    nominal: float
    lower: float
    upper: float
    delay: float


@dataclass(frozen=True)
class BudgetCheck:
    """Result of comparing a schedule's total delay with a budget."""

    total_delay: float
    budget: float | None
    within_budget: bool


def _nominal_delay(policy: RetryPolicy, index: int) -> float:
    try:
        raw = policy.base_delay * policy.multiplier ** (index - 1)
    except OverflowError:
        raw = math.inf
    if math.isinf(raw) and math.isinf(policy.max_delay):
        raise RetryScheduleError(
            f"retry {index} delay overflows a float and max_delay is unbounded"
        )
    return min(raw, policy.max_delay)


def compute_schedule(
    policy: RetryPolicy,
    fractions: Sequence[float] | None = None,
) -> tuple[ScheduledRetry, ...]:
    """Return the deterministic retry schedule described by ``policy``.

    Args:
        policy: The backoff policy.
        fractions: Optional per-retry jitter positions in ``[0, 1]``. Entry ``i``
            selects where retry ``i + 1`` lands inside its jitter bounds (``0``
            is the lower bound, ``1`` the upper). Missing entries default to
            ``0.5``. Supplying more fractions than ``max_retries`` is an error.

    When ``policy.total_budget`` is set, the schedule stops before the first
    retry whose inclusion would push the cumulative chosen delay over budget,
    so the result never exceeds the budget.

    Raises:
        RetryScheduleError: On an invalid policy type or an invalid fraction.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    chosen_fractions: list[float] = []
    if fractions is not None:
        if isinstance(fractions, (str, bytes)) or not isinstance(fractions, Sequence):
            raise RetryScheduleError("fractions must be a sequence of numbers")
        if len(fractions) > policy.max_retries:
            raise RetryScheduleError(
                f"got {len(fractions)} fractions for {policy.max_retries} retries"
            )
        chosen_fractions = [
            _require_fraction(f"fractions[{i}]", value) for i, value in enumerate(fractions)
        ]

    schedule: list[ScheduledRetry] = []
    cumulative = 0.0
    for index in range(1, policy.max_retries + 1):
        nominal = _nominal_delay(policy, index)
        spread = nominal * policy.jitter_ratio
        lower = max(nominal - spread, 0.0)
        upper = min(nominal + spread, policy.max_delay)
        position = chosen_fractions[index - 1] if index - 1 < len(chosen_fractions) else _DEFAULT_FRACTION
        delay = lower + (upper - lower) * position
        if policy.total_budget is not None and cumulative + delay > policy.total_budget:
            break
        cumulative += delay
        schedule.append(ScheduledRetry(index, nominal, lower, upper, delay))
    return tuple(schedule)


def total_delay(schedule: Sequence[ScheduledRetry]) -> float:
    """Return the sum of chosen delays in ``schedule`` (``0.0`` when empty)."""
    total = 0.0
    for position, entry in enumerate(schedule):
        if not isinstance(entry, ScheduledRetry):
            raise RetryScheduleError(f"schedule[{position}] must be a ScheduledRetry")
        total += entry.delay
    return total


def check_budget(schedule: Sequence[ScheduledRetry], budget: float | None) -> BudgetCheck:
    """Compare the total delay of ``schedule`` against ``budget`` seconds.

    ``budget=None`` means unbounded and is always within budget.
    """
    checked_budget: float | None = None
    if budget is not None:
        checked_budget = _require_real("budget", budget)
        if checked_budget < 0:
            raise RetryScheduleError(f"budget must be >= 0, got {checked_budget!r}")
    total = total_delay(schedule)
    within = checked_budget is None or total <= checked_budget
    return BudgetCheck(total_delay=total, budget=checked_budget, within_budget=within)
