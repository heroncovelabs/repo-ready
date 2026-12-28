"""Deterministic capped exponential backoff schedules with jitter bounds.

A :class:`RetryPolicy` describes how long to wait between retries::

    RetryPolicy(base_delay_s=1.0, multiplier=2.0, max_delay_s=10.0,
                max_retries=5, jitter_ratio=0.25)

:func:`compute_schedule` turns a policy into a :class:`RetrySchedule` of
:class:`RetryDelay` entries.  Each entry carries the nominal (capped
exponential) delay plus the lowest and highest delay that jitter may produce.
The module never samples randomness: the jitter *bounds* are reported, not a
random draw, so the same policy always yields the same schedule.

:func:`check_budget` compares a schedule with a total wall-clock budget in
seconds, both for the nominal delays and for the worst case allowed by jitter.

All public functions validate their inputs and raise ``TypeError`` for wrong
types and ``ValueError`` for out-of-range values.  The module is pure: it has
no side effects and depends only on the standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "BudgetCheck",
    "RetryDelay",
    "RetryPolicy",
    "RetrySchedule",
    "check_budget",
    "compute_schedule",
]


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff.

    ``base_delay_s`` and ``max_delay_s`` are positive finite seconds with
    ``base_delay_s <= max_delay_s``.  ``multiplier`` is a finite number >= 1.
    ``max_retries`` is the number of waits (zero means no retries).
    ``jitter_ratio`` is in ``[0, 1)``: each delay may vary by that fraction of
    its nominal value in either direction.
    """

    base_delay_s: float
    multiplier: float
    max_delay_s: float
    max_retries: int
    jitter_ratio: float = 0.0


@dataclass(frozen=True)
class RetryDelay:
    """One wait in a schedule.

    ``index`` is 1-based.  ``nominal_s`` is the capped exponential delay.
    ``min_s`` and ``max_s`` are the jitter bounds; ``max_s`` never exceeds the
    policy's ``max_delay_s``.  ``cumulative_nominal_s`` is the running total of
    nominal delays up to and including this one.
    """

    index: int
    nominal_s: float
    min_s: float
    max_s: float
    cumulative_nominal_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """Ordered delays (by ascending index) produced from a :class:`RetryPolicy`."""

    policy: RetryPolicy
    delays: tuple[RetryDelay, ...]
    total_nominal_s: float
    total_min_s: float
    total_max_s: float


@dataclass(frozen=True)
class BudgetCheck:
    """Outcome of comparing a schedule with a wall-clock budget.

    ``fits_nominal`` is true when the nominal total is within ``budget_s``.
    ``fits_worst_case`` is true when the largest total allowed by jitter is
    within ``budget_s``.  ``fits_worst_case`` implies ``fits_nominal``.
    """

    budget_s: float
    total_nominal_s: float
    total_max_s: float
    fits_nominal: bool
    fits_worst_case: bool


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _validate_policy(policy: object) -> RetryPolicy:
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")

    base = _require_real("base_delay_s", policy.base_delay_s)
    if base <= 0:
        raise ValueError("base_delay_s must be positive")

    multiplier = _require_real("multiplier", policy.multiplier)
    if multiplier < 1:
        raise ValueError("multiplier must be at least 1")

    cap = _require_real("max_delay_s", policy.max_delay_s)
    if cap <= 0:
        raise ValueError("max_delay_s must be positive")
    if base > cap:
        raise ValueError("base_delay_s must not exceed max_delay_s")

    retries = _require_int("max_retries", policy.max_retries)
    if retries < 0:
        raise ValueError("max_retries must be non-negative")

    jitter = _require_real("jitter_ratio", policy.jitter_ratio)
    if not 0 <= jitter < 1:
        raise ValueError("jitter_ratio must be in the range [0, 1)")

    return policy


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Build the backoff schedule for ``policy``.

    The nominal delay for wait ``n`` (1-based) is
    ``min(base_delay_s * multiplier ** (n - 1), max_delay_s)``, computed
    iteratively so large retry counts cannot overflow.  Jitter bounds are
    ``nominal * (1 - jitter_ratio)`` and ``min(nominal * (1 + jitter_ratio),
    max_delay_s)``.

    Raises ``TypeError`` or ``ValueError`` for an invalid policy.
    """
    checked = _validate_policy(policy)
    base = float(checked.base_delay_s)
    multiplier = float(checked.multiplier)
    cap = float(checked.max_delay_s)
    jitter = float(checked.jitter_ratio)

    delays: list[RetryDelay] = []
    nominal = min(base, cap)
    cumulative = 0.0
    for index in range(1, checked.max_retries + 1):
        if index > 1:
            nominal = min(nominal * multiplier, cap)
        cumulative += nominal
        delays.append(
            RetryDelay(
                index=index,
                nominal_s=nominal,
                min_s=nominal * (1 - jitter),
                max_s=min(nominal * (1 + jitter), cap),
                cumulative_nominal_s=cumulative,
            )
        )

    return RetrySchedule(
        policy=checked,
        delays=tuple(delays),
        total_nominal_s=sum(d.nominal_s for d in delays),
        total_min_s=sum(d.min_s for d in delays),
        total_max_s=sum(d.max_s for d in delays),
    )


def check_budget(schedule: RetrySchedule, budget_s: object) -> BudgetCheck:
    """Compare ``schedule`` against a total wall-clock ``budget_s`` in seconds.

    ``budget_s`` must be a finite, non-negative number.  Raises ``TypeError``
    if ``schedule`` is not a :class:`RetrySchedule`.
    """
    if not isinstance(schedule, RetrySchedule):
        raise TypeError(f"schedule must be a RetrySchedule, got {type(schedule).__name__}")
    budget = _require_real("budget_s", budget_s)
    if budget < 0:
        raise ValueError("budget_s must be non-negative")

    return BudgetCheck(
        budget_s=budget,
        total_nominal_s=schedule.total_nominal_s,
        total_max_s=schedule.total_max_s,
        fits_nominal=schedule.total_nominal_s <= budget,
        fits_worst_case=schedule.total_max_s <= budget,
    )
