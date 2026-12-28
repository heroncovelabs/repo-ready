"""Deterministic capped exponential backoff schedules (variant d28a-106).

The module is pure: it performs no I/O, reads no clock, draws no random
numbers and imports only the standard library. Jitter is supplied by the
caller as a fraction ``unit`` in ``[0.0, 1.0]`` so that results are
reproducible.

Public API:

- ``RetryPolicy``: validated, frozen policy (base delay, multiplier, cap,
  retry count, jitter ratio).
- ``RetryAttempt``: one scheduled retry with nominal and jitter-bound delays.
- ``policy_from_mapping``: strict construction from a plain mapping record.
- ``compute_nominal_delay``, ``jitter_bounds``, ``apply_jitter``,
  ``build_schedule``: the schedule computation.
- ``check_budget``, ``truncate_to_budget``: total wall-clock budget checks.
- ``RetryScheduleError``: raised for every invalid input.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RetryScheduleError",
    "RetryPolicy",
    "RetryAttempt",
    "BudgetCheck",
    "policy_from_mapping",
    "compute_nominal_delay",
    "jitter_bounds",
    "apply_jitter",
    "build_schedule",
    "check_budget",
    "truncate_to_budget",
]

_POLICY_KEYS = frozenset(
    {"base_delay_s", "multiplier", "max_delay_s", "max_retries", "jitter_ratio"}
)


class RetryScheduleError(ValueError):
    """Raised when a retry policy, record or budget is invalid."""


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    return result


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an integer, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff parameters.

    - ``base_delay_s``: delay before the first retry, must be > 0.
    - ``multiplier``: growth factor per retry, must be >= 1.
    - ``max_delay_s``: cap on the nominal delay, must be >= ``base_delay_s``.
    - ``max_retries``: number of scheduled retries, must be >= 0.
    - ``jitter_ratio``: symmetric jitter fraction in ``[0, 1]``.
    """

    base_delay_s: float = 1.0
    multiplier: float = 2.0
    max_delay_s: float = 60.0
    max_retries: int = 5
    jitter_ratio: float = 0.0

    def __post_init__(self) -> None:
        base = _require_real("base_delay_s", self.base_delay_s)
        mult = _require_real("multiplier", self.multiplier)
        cap = _require_real("max_delay_s", self.max_delay_s)
        retries = _require_int("max_retries", self.max_retries)
        jitter = _require_real("jitter_ratio", self.jitter_ratio)
        if base <= 0:
            raise RetryScheduleError(f"base_delay_s must be > 0, got {base}")
        if mult < 1:
            raise RetryScheduleError(f"multiplier must be >= 1, got {mult}")
        if cap <= 0:
            raise RetryScheduleError(f"max_delay_s must be > 0, got {cap}")
        if base > cap:
            raise RetryScheduleError(
                f"base_delay_s ({base}) must not exceed max_delay_s ({cap})"
            )
        if retries < 0:
            raise RetryScheduleError(f"max_retries must be >= 0, got {retries}")
        if not 0.0 <= jitter <= 1.0:
            raise RetryScheduleError(f"jitter_ratio must be within [0, 1], got {jitter}")
        # Normalise to float so equal policies compare equal regardless of input type.
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "multiplier", mult)
        object.__setattr__(self, "max_delay_s", cap)
        object.__setattr__(self, "jitter_ratio", jitter)


@dataclass(frozen=True)
class RetryAttempt:
    """One scheduled retry. ``retry_index`` is 1-based."""

    retry_index: int
    nominal_delay_s: float
    min_delay_s: float
    max_delay_s: float


@dataclass(frozen=True)
class BudgetCheck:
    """Result of comparing a schedule with a total wall-clock budget."""

    budget_s: float
    nominal_total_s: float
    worst_case_total_s: float
    fits_nominal: bool
    fits_worst_case: bool


def policy_from_mapping(record: Mapping[str, Any]) -> RetryPolicy:
    """Build a ``RetryPolicy`` from a plain mapping.

    Unknown keys are rejected. Missing keys take the ``RetryPolicy`` defaults.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"policy record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _POLICY_KEYS)
    if unknown:
        raise RetryScheduleError(f"unknown policy keys: {', '.join(unknown)}")
    return RetryPolicy(**dict(record))


def compute_nominal_delay(policy: RetryPolicy, retry_index: int) -> float:
    """Return the capped nominal delay (seconds) before retry ``retry_index``.

    ``retry_index`` is 1-based: the delay is ``base * multiplier**(retry_index-1)``
    capped at ``max_delay_s``. The value is computed iteratively so that large
    indices cannot raise an overflow error.
    """
    _check_policy(policy)
    index = _require_int("retry_index", retry_index)
    if index < 1:
        raise RetryScheduleError(f"retry_index must be >= 1, got {index}")
    delay = policy.base_delay_s
    for _ in range(index - 1):
        if delay >= policy.max_delay_s:
            return policy.max_delay_s
        delay *= policy.multiplier
    return min(delay, policy.max_delay_s)


def jitter_bounds(nominal_delay_s: float, jitter_ratio: float) -> tuple[float, float]:
    """Return ``(low, high)`` jitter bounds around a nominal delay."""
    nominal = _require_real("nominal_delay_s", nominal_delay_s)
    if nominal < 0:
        raise RetryScheduleError(f"nominal_delay_s must be >= 0, got {nominal}")
    ratio = _require_real("jitter_ratio", jitter_ratio)
    if not 0.0 <= ratio <= 1.0:
        raise RetryScheduleError(f"jitter_ratio must be within [0, 1], got {ratio}")
    return nominal * (1.0 - ratio), nominal * (1.0 + ratio)


def apply_jitter(nominal_delay_s: float, jitter_ratio: float, unit: float) -> float:
    """Map ``unit`` in ``[0, 1]`` onto the jitter bounds deterministically.

    ``unit=0`` gives the low bound, ``unit=1`` the high bound and ``unit=0.5``
    the nominal delay.
    """
    low, high = jitter_bounds(nominal_delay_s, jitter_ratio)
    fraction = _require_real("unit", unit)
    if not 0.0 <= fraction <= 1.0:
        raise RetryScheduleError(f"unit must be within [0, 1], got {fraction}")
    return low + (high - low) * fraction


def build_schedule(policy: RetryPolicy) -> tuple[RetryAttempt, ...]:
    """Return the ordered schedule of ``policy.max_retries`` attempts.

    Attempts are ordered by ascending ``retry_index`` starting at 1. An empty
    tuple is returned when ``max_retries`` is 0.
    """
    _check_policy(policy)
    attempts: list[RetryAttempt] = []
    for index in range(1, policy.max_retries + 1):
        nominal = compute_nominal_delay(policy, index)
        low, high = jitter_bounds(nominal, policy.jitter_ratio)
        attempts.append(
            RetryAttempt(
                retry_index=index,
                nominal_delay_s=nominal,
                min_delay_s=low,
                max_delay_s=high,
            )
        )
    return tuple(attempts)


def check_budget(schedule: tuple[RetryAttempt, ...], budget_s: float) -> BudgetCheck:
    """Compare the total delay of ``schedule`` with a wall-clock budget.

    ``fits_nominal`` uses the sum of nominal delays; ``fits_worst_case`` uses
    the sum of upper jitter bounds. A total equal to the budget fits.
    """
    budget = _require_budget(budget_s)
    attempts = _validated_attempts(schedule)
    nominal_total = math.fsum(a.nominal_delay_s for a in attempts)
    worst_total = math.fsum(a.max_delay_s for a in attempts)
    return BudgetCheck(
        budget_s=budget,
        nominal_total_s=nominal_total,
        worst_case_total_s=worst_total,
        fits_nominal=nominal_total <= budget,
        fits_worst_case=worst_total <= budget,
    )


def truncate_to_budget(
    schedule: tuple[RetryAttempt, ...], budget_s: float
) -> tuple[RetryAttempt, ...]:
    """Return the longest prefix whose worst-case cumulative delay fits the budget."""
    budget = _require_budget(budget_s)
    attempts = _validated_attempts(schedule)
    kept: list[RetryAttempt] = []
    cumulative = 0.0
    for attempt in attempts:
        cumulative += attempt.max_delay_s
        if cumulative > budget:
            break
        kept.append(attempt)
    return tuple(kept)


def _check_policy(policy: object) -> None:
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")


def _require_budget(budget_s: object) -> float:
    budget = _require_real("budget_s", budget_s)
    if budget < 0:
        raise RetryScheduleError(f"budget_s must be >= 0, got {budget}")
    return budget


def _validated_attempts(schedule: object) -> tuple[RetryAttempt, ...]:
    if not isinstance(schedule, tuple):
        raise RetryScheduleError(f"schedule must be a tuple, got {type(schedule).__name__}")
    for position, item in enumerate(schedule):
        if not isinstance(item, RetryAttempt):
            raise RetryScheduleError(
                f"schedule item {position} must be a RetryAttempt, got {type(item).__name__}"
            )
        if item.retry_index != position + 1:
            raise RetryScheduleError(
                f"schedule must be ordered 1..n; item {position} has retry_index {item.retry_index}"
            )
    return schedule
